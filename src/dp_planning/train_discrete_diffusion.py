import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import hydra
from omegaconf import DictConfig
from hydra.utils import to_absolute_path
import numpy as np
import gc
import time
import math
from datasets import load_from_disk
from transformers import default_data_collator
from torch.cuda.amp import autocast, GradScaler

from discrete_diffusion_model import DiffusionLM, DiscreteNoiser
from tokenizer import get_tokenizer

# Enable TF32 for faster training on Ampere GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def calculate_loss(model, logits, target_ids, pad_token_id):
    vocab_size = model.vocab_size
    logits_flat = logits.view(-1, vocab_size)
    targets_flat = target_ids.view(-1)
    
    return nn.functional.cross_entropy(
        logits_flat,
        targets_flat,
        ignore_index=pad_token_id,
    )

@hydra.main(config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    # --- 1. SETUP & CONFIGURATION ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Using device: {device}")
    
    tokenizer = get_tokenizer(cfg)
    pad_token_id = tokenizer.pad_token_id
    
    # --- 2. DATA LOADING & PREPROCESSING ---
    print(">>> Loading Data...")
    data_path = to_absolute_path(cfg.dataset.data_dir)
    all_datasets = load_from_disk(data_path)
    
    train_set_raw = all_datasets["train"]
    test_set_raw = all_datasets["test"]

    # --- DEBUGGING SLICE ---
    print("!!! DEBUG MODE: TRIMMING DATASET to 1/4 !!!")
    train_set_raw = train_set_raw.select(range(len(train_set_raw) // 4)) 
    test_set_raw = test_set_raw.select(range(len(test_set_raw) // 4))
    # --------------------------------------
    
    print(f"Train samples: {len(train_set_raw)}")
    print(f"Test samples:  {len(test_set_raw)}")

    def preprocess_batch(batch_examples):
        """Tokenizes text and creates the 'corruptible' mask (marking Answer/CoT)."""
        if cfg.training.train_on_cots:
            full_texts = [f"{q} {c} {a}" for q, c, a in zip(batch_examples["question"], batch_examples["cot"], batch_examples["answer"])]
        else:
            full_texts = [f"{q} {a}" for q, a in zip(batch_examples["question"], batch_examples["answer"])]
        
        encodings = tokenizer(
            full_texts, 
            padding="max_length",
            truncation=True,
            max_length=cfg.training.max_length,
            return_attention_mask=True,
        )
        
        question_encodings = tokenizer(batch_examples["question"].copy(), add_special_tokens=False)
        input_ids = np.asarray(encodings["input_ids"])
        corruptible_mask = np.zeros_like(input_ids, dtype=bool)
        
        for i in range(len(full_texts)):
            q_len = len(question_encodings["input_ids"][i]) + 1
            corruptible_mask[i, q_len:] = True
            
        encodings["is_corruptible"] = corruptible_mask.tolist()
        return encodings

    print(">>> Tokenizing...")
    
    # ONLY CHANGE: Force single-threaded tokenization to avoid hanging
    train_set = train_set_raw.map(
        preprocess_batch,
        batched=True,
        remove_columns=["question", "cot", "answer"],
        batch_size=10000,
        num_proc=None,  # Single thread instead of cfg.training.num_workers
    )
    
    test_set = test_set_raw.map(
        preprocess_batch,
        batched=True,
        remove_columns=["question", "cot", "answer"],
        batch_size=10000,
        num_proc=None,  # Single thread instead of cfg.training.num_workers
    )

    del train_set_raw, test_set_raw, all_datasets
    gc.collect()

    # --- 3. DYNAMIC BATCH SIZING ---
    print(">>> Calculating Batch Size (Fast Estimation)...")
    
    # Same as original - estimate from first 5000 samples
    total_valid_tokens = 0
    sample_count = 0
    check_limit = min(5000, len(train_set))
    
    for i in range(check_limit):
        row = train_set[i] 
        valid_count = sum(1 for t in row["input_ids"] if t != pad_token_id)
        total_valid_tokens += valid_count
        sample_count += 1
        
    avg_len = int(total_valid_tokens / sample_count)
    target_tokens_per_step = cfg.training.tokens_per_step
    
    grad_accum_steps = 8  
    
    micro_batch_size = max(1, target_tokens_per_step // (avg_len * grad_accum_steps))
    effective_batch_size = micro_batch_size * grad_accum_steps
    
    print("-" * 40)
    print(f"Avg Sequence Length:        {avg_len}")
    print(f"Micro-Batch Size (VRAM):    {micro_batch_size}")
    print(f"Gradient Accumulation:      {grad_accum_steps}")
    print(f"Effective Batch Size:       {effective_batch_size}")
    print("-" * 40)

    # --- 4. DATALOADERS ---
    train_loader = DataLoader(
        train_set,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=2,  # Force main thread instead of cfg.training.num_workers
        pin_memory=True,
        collate_fn=default_data_collator,
        persistent_workers=True,
    )
    
    test_loader = DataLoader(
        test_set,
        batch_size=micro_batch_size * 2,
        shuffle=False,
        collate_fn=default_data_collator,
    )

    # --- 5. MODEL & OPTIMIZER ---
    print(">>> Initializing Model...")
    T = cfg.diffusion.T
    
    model = DiffusionLM(cfg, T).to(device)
    
    noiser = DiscreteNoiser(
        T=T,
        vocab_size=model.vocab_size,
        pad_token_id=pad_token_id,
        max_corruption=cfg.diffusion.max_corruption,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    
    scaler = GradScaler() if device.type == "cuda" else None

    # --- CHECKPOINT RESUMPTION ---
    start_epoch = 0
    global_step = 0
    best_test_loss = float('inf')
    
    if cfg.training.resume_from_checkpoint is not None:
        checkpoint_path = to_absolute_path(cfg.training.resume_from_checkpoint)
        if os.path.exists(checkpoint_path):
            print(f">>> Resuming from checkpoint: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            start_epoch = checkpoint['epoch'] + 1  # Start from next epoch
            global_step = checkpoint.get('global_step', 0)  # Resume step count
            best_test_loss = checkpoint.get('loss', float('inf'))
            
            # Load scaler state if it exists
            if scaler and 'scaler_state' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state'])
            
            print(f"Resumed from epoch {checkpoint['epoch']}, step {global_step}")
            print(f"Best test loss so far: {best_test_loss:.4f}")
        else:
            print(f"WARNING: Checkpoint path {checkpoint_path} not found, starting from scratch")

    # Scheduler setup (AFTER loading checkpoint)
    steps_per_epoch = len(train_loader) // grad_accum_steps
    total_steps = steps_per_epoch * cfg.training.num_epochs
    warmup_steps = int(0.1 * total_steps)
    
    scheduler = None
    if not cfg.training.constant_lr:
        from torch.optim.lr_scheduler import LambdaLR
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        scheduler = LambdaLR(optimizer, lr_lambda)
        
        # Fast-forward scheduler to correct step if resuming
        if cfg.training.resume_from_checkpoint and global_step > 0:
            print(f"Fast-forwarding scheduler to step {global_step}")
            for _ in range(global_step):
                scheduler.step()

    # --- 6. TRAINING LOOP ---
    print(">>> Starting Training...")
    
    model.train()
    
    for epoch in range(start_epoch, cfg.training.num_epochs):  # Start from start_epoch
        epoch_start = time.time()
        optimizer.zero_grad(set_to_none=True)
        
        # --- TRAIN EPOCH ---
        for step, batch in enumerate(train_loader):
            # HEARTBEAT
            print(f"\r[Train] Epoch {epoch} | Processing Batch {step}/{len(train_loader)}", end="")

            clean_ids = batch["input_ids"].to(device)           
            attn_mask = batch["attention_mask"].to(device)      
            corruptible_mask = batch["is_corruptible"].to(device)

            B = clean_ids.shape[0]
            t = torch.randint(0, T, (B,), device=device)
            noisy_ids = noiser.q_sample(clean_ids, t, corruptible_mask)

            with autocast(enabled=(scaler is not None)):
                logits = model(noisy_ids, t, attention_mask=attn_mask)
                target_ids = clean_ids.clone()
                target_ids[~corruptible_mask.bool()] = pad_token_id
                loss = calculate_loss(model, logits, target_ids, pad_token_id)
                loss = loss / grad_accum_steps

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                    optimizer.step()
                
                optimizer.zero_grad(set_to_none=True)
                if scheduler: scheduler.step()
                
                if global_step % cfg.training.logging_steps == 0:
                    lr = optimizer.param_groups[0]['lr']
                    print(f"\r", end="")
                    print(f"Ep {epoch} | Step {global_step} | Loss: {loss.item()*grad_accum_steps:.4f} | LR: {lr:.2e}")
                
                global_step += 1

        # --- VALIDATION EPOCH ---
        print("\n>>> Evaluating...")
        model.eval()
        total_val_loss = 0
        val_batches = 0
        
        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i % 10 == 0:
                    print(f"\r[Eval] Batch {i}", end="")
                    
                clean_ids = batch["input_ids"].to(device)
                attn_mask = batch["attention_mask"].to(device)
                corruptible_mask = batch["is_corruptible"].to(device)
                
                B = clean_ids.shape[0]
                t = torch.randint(0, T, (B,), device=device)
                noisy_ids = noiser.q_sample(clean_ids, t, corruptible_mask)
                
                with autocast(enabled=(scaler is not None)):
                    logits = model(noisy_ids, t, attention_mask=attn_mask)
                    target_ids = clean_ids.clone()
                    target_ids[~corruptible_mask.bool()] = pad_token_id
                    loss = calculate_loss(model, logits, target_ids, pad_token_id)

                total_val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = total_val_loss / val_batches
        print(f"\nEnd Epoch {epoch} | Test Loss: {avg_val_loss:.4f} | Time: {time.time()-epoch_start:.1f}s")
        
        if avg_val_loss < best_test_loss:
            print(f"New Best Model! ({best_test_loss:.4f} -> {avg_val_loss:.4f})")
            best_test_loss = avg_val_loss
            
            best_path = os.path.join(cfg.results_dir, cfg.experiment_name, "best_model.pt")
            os.makedirs(os.path.dirname(best_path), exist_ok=True)
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'loss': best_test_loss,
                'global_step': global_step,
                'scaler_state': scaler.state_dict() if scaler else None,
            }, best_path)
            print(f"Saved Best Model: {best_path}")

        model.train()

        save_path = os.path.join(cfg.results_dir, cfg.experiment_name, f"checkpoint_ep{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'loss': avg_val_loss,
            'global_step': global_step,
            'scaler_state': scaler.state_dict() if scaler else None,
        }, save_path)
        print(f"Saved Checkpoint: {save_path}")

if __name__ == "__main__":
    main()
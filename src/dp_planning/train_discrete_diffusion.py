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
from torch.amp import autocast, GradScaler

import wandb

from discrete_diffusion_model import DiffusionLM, MDLMNoiser
from tokenizer import get_tokenizer

# Enable TF32 for faster training on Ampere GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def calculate_loss_absorbing(logits, target_ids, ignore_id, eos_token_id, geometric_decay=0.9):
    """
    Absorbing-mode MDLM loss with geometric weighting for absorbing EoS positions.

    target_ids contains:
      - ignore_id    : positions not predicted (question, unmasked tokens) → ignored
      - real content : actually masked real content positions              → weight 1.0
      - eos_token_id : absorbing EoS positions after the real EoS
                       → weight geometric_decay^k, k=0 for first absorbing EoS

    Normalised by the sum of weights over all active positions so that
    the loss scale is independent of sequence length and decay.
    """
    B, L, V = logits.shape

    loss_per_token = nn.functional.cross_entropy(
        logits.view(-1, V),
        target_ids.view(-1),
        ignore_index=ignore_id,
        reduction='none',
    ).view(B, L)

    weights = torch.ones(B, L, device=logits.device, dtype=torch.float32)

    for b in range(B):
        absorbing_positions = (target_ids[b] == eos_token_id).nonzero(as_tuple=True)[0]
        if len(absorbing_positions) > 0:
            ranks = torch.arange(len(absorbing_positions), device=logits.device, dtype=torch.float32)
            weights[b, absorbing_positions] = geometric_decay ** ranks

    active     = (target_ids != ignore_id)
    weighted   = (loss_per_token * weights * active).sum()
    normaliser = (weights * active).sum().clamp(min=1.0)

    return weighted / normaliser


def calculate_loss_leak(logits, target_ids, pad_token_id):
    """
    Leak-mode loss (deprecated regime): plain cross-entropy on actually-masked
    positions. Everything else (question, unmasked tokens, [PAD]) sits at
    pad_token_id in target_ids and is ignored via ignore_index.
    """
    return nn.functional.cross_entropy(
        logits.view(-1, logits.shape[-1]),
        target_ids.view(-1),
        ignore_index=pad_token_id,
    )


@hydra.main(config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    # --- 1. SETUP ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Using device: {device}")

    wandb.init(
        project="diffusion_shortest_path_v2",
        name=cfg.experiment_name,
        config=dict(cfg),
    )

    tokenizer    = get_tokenizer(cfg, use_mask=True)
    pad_token_id = tokenizer.encode("[PAD]")[0]
    eos_token_id = tokenizer.encode("EoS")[0]

    length_handling = cfg.training.length_handling
    assert length_handling in ("absorbing", "leak"), \
        f"length_handling must be 'absorbing' or 'leak', got {length_handling!r}"
    print(f">>> Length handling: {length_handling}")

    if length_handling == "absorbing":
        geometric_decay = float(cfg.training.absorbing_geometric_decay)
        print(f">>> Absorbing EoS geometric decay: {geometric_decay}")
    else:
        geometric_decay = None

    # --- 2. DATA LOADING & PREPROCESSING ---
    print(">>> Loading Data...")
    data_path = to_absolute_path(cfg.dataset.data_dir)
    all_datasets = load_from_disk(data_path)

    train_set_raw = all_datasets["train"]
    test_set_raw  = all_datasets["test"]

    if cfg.training.limit_num_of_samples == True:
        train_set_raw = train_set_raw.select(range(len(train_set_raw) // 4))

    print(f"Train samples: {len(train_set_raw)}")
    print(f"Test samples:  {len(test_set_raw)}")

    def preprocess_batch(batch_examples):
        """
        Tokenizes text and creates the corruptible mask.

        absorbing: tail padded with EoS (so the model learns to predict EoS as
                   a real token); attention_mask all-ones (no length leakage).
        leak:      tail padded with [PAD]; tokenizer-derived attention_mask
                   masks the tail off after real EoS (length leaks via attn).
        """
        if cfg.training.train_on_cots:
            full_texts = [f"{q} {c} {a}" for q, c, a in zip(
                batch_examples["question"], batch_examples["cot"], batch_examples["answer"])]
        else:
            full_texts = [f"{q} {a}" for q, a in zip(
                batch_examples["question"], batch_examples["answer"])]

        if length_handling == "absorbing":
            # Pad with EoS directly — model has to predict EoS as a real target
            tokenizer.pad_token = tokenizer.eos_token
        else:
            # Pad with [PAD] — distinct from EoS, ignored by attention + loss
            tokenizer.pad_token = "[PAD]"

        encodings = tokenizer(
            full_texts,
            padding="max_length",
            truncation=True,
            max_length=cfg.training.max_length,
            return_attention_mask=True,
        )

        question_encodings = tokenizer(batch_examples["question"].copy(), add_special_tokens=False)
        input_ids        = np.asarray(encodings["input_ids"])
        corruptible_mask = np.zeros_like(input_ids, dtype=bool)

        for i in range(len(full_texts)):
            q_len = len(question_encodings["input_ids"][i])
            corruptible_mask[i, q_len:] = True

        if length_handling == "absorbing":
            # Full attention mask — no length leakage
            attention_mask = np.ones_like(input_ids)
        else:
            # Use the tokenizer's attention mask (1s on real tokens, 0s on [PAD])
            attention_mask = np.asarray(encodings["attention_mask"])

        encodings["input_ids"]      = input_ids.tolist()
        encodings["attention_mask"] = attention_mask.tolist()
        encodings["is_corruptible"] = corruptible_mask.tolist()
        return encodings

    print(">>> Tokenizing...")
    train_set = train_set_raw.map(
        preprocess_batch,
        batched=True,
        remove_columns=["question", "cot", "answer"],
        batch_size=10000,
        num_proc=cfg.training.num_proc or None,
    )
    test_set = test_set_raw.map(
        preprocess_batch,
        batched=True,
        remove_columns=["question", "cot", "answer"],
        batch_size=10000,
        num_proc=cfg.training.num_proc or None,
    )

    # Restore original pad token after preprocessing
    tokenizer.pad_token = "[PAD]"

    del train_set_raw, test_set_raw, all_datasets
    gc.collect()

    # --- 3. BATCH SIZING ---
    # All sequences are padded to max_length, so batch size is simply
    # tokens_per_step / max_length. No avg_len estimation needed.
    grad_accum_steps = 8
    micro_batch_size = max(1, cfg.training.tokens_per_step // (cfg.training.max_length * grad_accum_steps))

    print("-" * 40)
    print(f"Max Length:              {cfg.training.max_length}")
    print(f"Micro-Batch Size:        {micro_batch_size}")
    print(f"Gradient Accumulation:   {grad_accum_steps}")
    print(f"Effective Batch Size:    {micro_batch_size * grad_accum_steps}")
    print("-" * 40)

    # --- 4. DATALOADERS ---
    train_loader = DataLoader(
        train_set,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        pin_memory=True,
        collate_fn=default_data_collator,
        persistent_workers=cfg.training.num_workers > 0,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=micro_batch_size * 2,
        shuffle=False,
        num_workers=cfg.training.num_workers,
        collate_fn=default_data_collator,
        persistent_workers=cfg.training.num_workers > 0,
    )

    # --- 5. MODEL & OPTIMIZER ---
    print(">>> Initializing Model...")
    model  = DiffusionLM(cfg).to(device)
    # Noiser pad-id: real [PAD] in leak mode (guard prevents [PAD] corruption);
    # sentinel -1 in absorbing mode (guard becomes a no-op so EoS-filled tail
    # positions remain corruptible).
    noiser_pad_id = model.pad_token_id if length_handling == "leak" else -1
    noiser = MDLMNoiser(
        mask_token_id=model.mask_token_id,
        pad_token_id=noiser_pad_id,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scaler = GradScaler("cuda") if device.type == "cuda" else None
    print(f">>> Mixed precision: {scaler is not None}")

    # --- CHECKPOINT RESUMPTION ---
    start_epoch   = 0
    global_step   = 0
    best_val_loss = float('inf')

    if cfg.training.resume_from_checkpoint is not None:
        checkpoint_path = to_absolute_path(cfg.training.resume_from_checkpoint)
        if os.path.exists(checkpoint_path):
            print(f">>> Resuming from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state'])
            optimizer.load_state_dict(checkpoint['optimizer_state'])
            for param_group in optimizer.param_groups:
                param_group['lr'] = cfg.training.learning_rate
            start_epoch   = checkpoint['epoch'] + 1
            global_step   = checkpoint.get('global_step', 0)
            best_val_loss = checkpoint.get('loss', float('inf'))
            if scaler and 'scaler_state' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler_state'])
            ckpt_length_handling = checkpoint.get('length_handling')
            if ckpt_length_handling is not None and ckpt_length_handling != length_handling:
                raise ValueError(
                    f"Checkpoint was trained with length_handling={ckpt_length_handling!r}, "
                    f"but current config requests {length_handling!r}. The two regimes learn "
                    f"different distributions and cannot be resumed across modes."
                )
            print(f"Resumed from epoch {checkpoint['epoch']}, step {global_step}")
        else:
            print(f"WARNING: Checkpoint {checkpoint_path} not found, starting from scratch")

    # --- SCHEDULER ---
    steps_per_epoch = len(train_loader) // grad_accum_steps
    total_steps     = steps_per_epoch * cfg.training.num_epochs
    warmup_steps    = int(0.1 * total_steps)

    scheduler = None
    if not cfg.training.constant_lr:
        from torch.optim.lr_scheduler import LambdaLR
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        scheduler = LambdaLR(optimizer, lr_lambda)
        if global_step > 0 and not cfg.training.reset_scheduler:
            print(f"Fast-forwarding scheduler to step {global_step}")
            for _ in range(global_step):
                scheduler.step()
        elif cfg.training.reset_scheduler:
            print("Scheduler reset — starting fresh LR schedule from step 0")

    # --- 6. TRAINING LOOP ---
    print(">>> Starting Training...")
    model.train()

    for epoch in range(start_epoch, cfg.training.num_epochs):
        epoch_start = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(train_loader):
            print(f"\r[Train] Epoch {epoch} | Batch {step}/{len(train_loader)}", end="")

            clean_ids        = batch["input_ids"].to(device)
            attn_mask        = batch["attention_mask"].to(device)
            corruptible_mask = batch["is_corruptible"].to(device)

            B     = clean_ids.shape[0]
            t     = torch.rand(B, device=device).clamp(1e-5, 1 - 1e-5)
            sigma = MDLMNoiser.t_to_sigma(t)

            noisy_ids = noiser.q_sample(clean_ids, t, corruptible_mask)

            with autocast("cuda", enabled=(scaler is not None)):
                logits = model(noisy_ids, sigma, attention_mask=attn_mask)
                actually_masked = (noisy_ids == model.mask_token_id)
                target_ids      = clean_ids.clone()
                target_ids[~actually_masked] = pad_token_id
                if length_handling == "absorbing":
                    loss = calculate_loss_absorbing(
                        logits, target_ids,
                        ignore_id=pad_token_id,
                        eos_token_id=eos_token_id,
                        geometric_decay=geometric_decay,
                    )
                else:
                    loss = calculate_loss_leak(logits, target_ids, pad_token_id)
                loss = loss / grad_accum_steps

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % grad_accum_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.max_grad_norm)
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                if scheduler:
                    scheduler.step()

                if global_step % cfg.training.logging_steps == 0:
                    lr = optimizer.param_groups[0]['lr']
                    print(f"\rEp {epoch} | Step {global_step} | Loss: {loss.item()*grad_accum_steps:.4f} | LR: {lr:.2e}")
                    wandb.log({
                        "train/loss":      loss.item() * grad_accum_steps,
                        "train/lr":        lr,
                        "train/grad_norm": grad_norm.item(),
                    }, step=global_step)

                global_step += 1

        # --- VALIDATION ---
        print("\n>>> Evaluating...")
        model.eval()
        total_val_loss = 0
        val_batches    = 0

        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                if i % 10 == 0:
                    print(f"\r[Eval] Batch {i}", end="")

                clean_ids        = batch["input_ids"].to(device)
                attn_mask        = batch["attention_mask"].to(device)
                corruptible_mask = batch["is_corruptible"].to(device)

                B     = clean_ids.shape[0]
                t     = torch.rand(B, device=device).clamp(1e-5, 1 - 1e-5)
                sigma = MDLMNoiser.t_to_sigma(t)

                noisy_ids = noiser.q_sample(clean_ids, t, corruptible_mask)

                with autocast("cuda", enabled=(scaler is not None)):
                    logits = model(noisy_ids, sigma, attention_mask=attn_mask)
                    actually_masked = (noisy_ids == model.mask_token_id)
                    target_ids      = clean_ids.clone()
                    target_ids[~actually_masked] = pad_token_id
                    if length_handling == "absorbing":
                        loss = calculate_loss_absorbing(
                            logits, target_ids,
                            ignore_id=pad_token_id,
                            eos_token_id=eos_token_id,
                            geometric_decay=geometric_decay,
                        )
                    else:
                        loss = calculate_loss_leak(logits, target_ids, pad_token_id)

                total_val_loss += loss.item()
                val_batches    += 1

        avg_val_loss = total_val_loss / val_batches
        print(f"\nEpoch {epoch} | Val Loss: {avg_val_loss:.4f} | Time: {time.time()-epoch_start:.1f}s")
        wandb.log({"val/loss": avg_val_loss}, step=global_step)

        # --- CHECKPOINTING ---
        # length_handling is stamped into the checkpoint so eval can pick the
        # matching attention/leakage settings — the two regimes learn
        # structurally different distributions and are not interchangeable.
        checkpoint = {
            'epoch':            epoch,
            'model_state':      model.state_dict(),
            'optimizer_state':  optimizer.state_dict(),
            'loss':             avg_val_loss,
            'global_step':      global_step,
            'scaler_state':     scaler.state_dict() if scaler else None,
            'length_handling':  length_handling,
        }

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_path = os.path.join(cfg.results_dir, cfg.experiment_name, "best_model.pt")
            os.makedirs(os.path.dirname(best_path), exist_ok=True)
            torch.save(checkpoint, best_path)
            print(f"New Best Model ({best_val_loss:.4f}) saved to {best_path}")

        save_path = os.path.join(cfg.results_dir, cfg.experiment_name, f"checkpoint_ep{epoch}.pt")
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved: {save_path}")

        model.train()

    wandb.finish()


if __name__ == "__main__":
    main()
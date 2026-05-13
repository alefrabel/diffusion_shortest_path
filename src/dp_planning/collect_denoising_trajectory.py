"""
Collects denoising trajectories for visualization.

Parameters:
    alpha:    0.0 = vanilla MDLM. >0 = confidence-weighted unmasking
              (demeaned: redistributes stay-masked prob without inflating overall rate)
    topk:     False = standard sampling. True = deterministic top-k unmasking
              (MaskGIT-style: at each step unmask exactly k most confident masked positions)

Usage:
    python collect_denoising_trajectory.py \
        +checkpoint=/path/to/checkpoint.pt \
        dataset.data_dir=/path/to/data \
        diffusion.T=50 \
        +num_samples=5 \
        +output_path=/path/to/trajectories.csv \
        +alpha=0.0 \
        +topk=False
"""

import os
import torch
import hydra
import pandas as pd
from omegaconf import DictConfig
from hydra.utils import to_absolute_path
from datasets import load_from_disk

from discrete_diffusion_model import DiffusionLM, MDLMNoiser
from tokenizer import get_tokenizer


@torch.no_grad()
def collect_trajectory(model, question_ids, corruptible_mask, T, device, tokenizer,
                       alpha=0.0, topk=False):
    """
    Run ancestral sampling and record which step each position unmasked.

    alpha: demeaned confidence weighting.
           stay_prob = s_val - alpha * (max_prob - mean(max_prob)) * s_val
           Mean stay probability stays at s_val — no budget inflation.
           alpha=0 reduces to vanilla MDLM.

    topk:  if True, ignore alpha and use deterministic top-k unmasking (MaskGIT-style).
           At each step, exactly k = round((t_val - s_val) * num_still_masked) positions
           unmask, chosen by highest max(p_x0). Tokens sampled from their p_x0 distribution.
    """
    B, L = question_ids.shape
    assert B == 1

    x = question_ids.clone()
    x[corruptible_mask] = model.mask_token_id
    attention_mask = (question_ids != model.pad_token_id).long()

    unmask_step = torch.full((L,), -1, dtype=torch.long)
    confidence  = torch.zeros(L, dtype=torch.float32)

    question_positions = ~corruptible_mask[0] & (question_ids[0] != model.pad_token_id)
    unmask_step[question_positions] = 0

    for i in range(T, 0, -1):
        t_val    = i / T
        s_val    = (i - 1) / T
        step_num = T - i + 1

        sigma = MDLMNoiser.t_to_sigma(
            torch.tensor([t_val], device=device, dtype=torch.float32)
        )
        logits = model(x, sigma, attention_mask=attention_mask)
        p_x0   = logits.softmax(dim=-1)  # (1, L, V)

        if topk:
            # ── MaskGIT-style deterministic top-k unmasking ───────────────────
            is_masked = (x[0] == model.mask_token_id)  # (L,)
            num_masked = is_masked.sum().item()

            if num_masked == 0:
                continue

            # How many to unmask this step, following MDLM schedule
            k = max(1, round((t_val - s_val) * num_masked)) if s_val > 0 else num_masked

            # Confidence score for all masked positions
            max_prob = p_x0[0].max(dim=-1).values  # (L,)
            masked_conf = max_prob.clone()
            masked_conf[~is_masked] = -1.0  # ignore unmasked positions

            # Select top-k masked positions by confidence
            topk_indices = masked_conf.topk(k).indices  # (k,)

            # Sample token for each selected position from its p_x0
            selected_probs = p_x0[0, topk_indices]  # (k, V)
            sampled_tokens = torch.multinomial(selected_probs, num_samples=1).squeeze(1)  # (k,)

            # Commit
            x[0, topk_indices] = sampled_tokens
            x[~corruptible_mask] = question_ids[~corruptible_mask]

            # Record
            just_unmasked_indices = topk_indices
            unmask_step[just_unmasked_indices] = step_num
            conf_vals = selected_probs[torch.arange(k), sampled_tokens]
            confidence[just_unmasked_indices] = conf_vals.cpu()

        else:
            # ── Standard MDLM sampling with optional demeaned alpha weighting ─
            q_xs = p_x0 * (t_val - s_val)  # (1, L, V)

            if alpha == 0.0:
                q_xs[:, :, model.mask_token_id] = s_val
            else:
                max_prob  = p_x0.max(dim=-1).values          # (1, L)
                # demeaned: redistribute without inflating overall unmasking rate
                stay_prob = s_val - alpha * (max_prob - max_prob.mean()) * s_val
                stay_prob = stay_prob.clamp(min=0.0)
                q_xs[0, :, model.mask_token_id] = stay_prob[0]

            x_new = torch.multinomial(
                q_xs.view(B * L, -1), num_samples=1
            ).view(B, L)

            was_masked    = (x[0] == model.mask_token_id)
            still_masked  = (x_new[0] == model.mask_token_id)
            just_unmasked = was_masked & ~still_masked

            if just_unmasked.any():
                unmask_step[just_unmasked] = step_num
                chosen_tokens = x_new[0][just_unmasked]
                conf_vals = p_x0[0][just_unmasked]
                conf_vals = conf_vals[torch.arange(len(chosen_tokens)), chosen_tokens]
                confidence[just_unmasked] = conf_vals.cpu()

            is_masked = (x == model.mask_token_id)
            x = torch.where(is_masked, x_new, x)
            x[~corruptible_mask] = question_ids[~corruptible_mask]

    final_toks = tokenizer.convert_ids_to_tokens(x[0].tolist())
    gt_toks    = tokenizer.convert_ids_to_tokens(question_ids[0].tolist())

    return {
        'token':       final_toks,
        'gt_token':    gt_toks,
        'unmask_step': unmask_step.tolist(),
        'confidence':  confidence.tolist(),
        'is_correct':  [f == g for f, g in zip(final_toks, gt_toks)],
        'is_padding':  [tid == model.pad_token_id for tid in x[0].tolist()],
    }


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = to_absolute_path(cfg.checkpoint)
    data_path       = to_absolute_path(cfg.dataset.data_dir)
    output_path     = to_absolute_path(cfg.get("output_path", "trajectories.csv"))
    num_samples     = cfg.get("num_samples", 5)
    T               = cfg.diffusion.T
    alpha           = float(cfg.get("alpha", 0.0))
    topk            = bool(cfg.get("topk", False))

    print(f"Device: {device}, T={T}, num_samples={num_samples}, alpha={alpha}, topk={topk}")

    tokenizer = get_tokenizer(cfg, use_mask=True)

    model = DiffusionLM(cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint epoch {ckpt['epoch']}, loss {ckpt['loss']:.4f}")

    test_dataset = load_from_disk(data_path)["test"]

    all_rows = []

    for sample_idx in range(min(num_samples, len(test_dataset))):
        sample   = test_dataset[sample_idx]
        question = sample["question"]
        cot      = sample["cot"]
        answer   = sample["answer"]

        full_text = f"{question} {cot} {answer}" if cfg.training.train_on_cots else f"{question} {answer}"

        encoding = tokenizer(
            full_text,
            padding="max_length",
            truncation=True,
            max_length=cfg.training.max_length,
            return_tensors="pt",
        )
        input_ids = encoding["input_ids"].to(device)

        q_enc = tokenizer(question, add_special_tokens=False)
        q_len = len(q_enc["input_ids"])

        corruptible_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        corruptible_mask[0, q_len:] = True

        print(f"Sample {sample_idx+1}/{num_samples}...")
        traj = collect_trajectory(
            model, input_ids, corruptible_mask, T, device, tokenizer,
            alpha=alpha, topk=topk
        )

        for pos in range(len(traj['token'])):
            if traj['is_padding'][pos]:
                continue
            all_rows.append({
                'sample_idx':  sample_idx,
                'position':    pos,
                'token':       traj['token'][pos],
                'gt_token':    traj['gt_token'][pos],
                'unmask_step': traj['unmask_step'][pos],
                'confidence':  traj['confidence'][pos],
                'is_correct':  traj['is_correct'][pos],
                'q_len':       q_len,
                'T':           T,
                'alpha':       alpha,
                'topk':        topk,
                'question':    question,
                'gt_answer':   answer,
            })

    df = pd.DataFrame(all_rows)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
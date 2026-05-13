"""
Evaluation script for the discrete diffusion model.
Supports multi-GPU evaluation via torch.multiprocessing.spawn —
one process per MIG slice, all within a single SBATCH job.

The model receives only the question tokens followed by a full canvas of
[MASK] tokens — no ground truth leakage of any kind (default).

Two optional leakage modes can be enabled independently:

  +leak_attention=True  — attention mask is cut to 0 after the gt EoS position,
                          replicating the old broken training setup where the model
                          knows the sequence length from the attention boundary.

  +leak_eos=True        — the ground truth EoS token is placed at the correct
                          position in the canvas (unmasked and protected from
                          being overwritten during denoising).

Both flags can be combined for a 2x2 ablation:
  leak_attention=False, leak_eos=False  →  correct setting (default)
  leak_attention=True,  leak_eos=False  →  identical to old broken setup
  leak_attention=False, leak_eos=True   →  EoS position known, length unknown from attn
  leak_attention=True,  leak_eos=True   →  both leaks active

An optional shift parameter displaces the EoS/attention position from gt:

  +eos_shift=N  — shifts the EoS position (and attention cutoff if leak_attention=True)
                  by N tokens relative to the ground truth position.
                  N>0 shifts right (longer), N<0 shifts left (shorter).
                  Only meaningful when leak_attention=True or leak_eos=True.
                  Position is clamped to [q_len, L-1].

  +demask_pads=False — only valid when leak_attention=True. Excludes positions past
                       the (possibly shifted) attention cutoff from corruptible_mask,
                       so the sampler never overwrites them. They remain [MASK] for
                       the entire denoising and the model never produces tokens in
                       the pad region. Output dir gets a "_nopads" suffix.
                       Default True preserves prior behaviour.

Trajectory collection covers the full canvas (all L positions), not just up to trim_pos.

Usage (single GPU):
    python evaluate_diffusion.py \
        +checkpoint=/home/3169373/models/diffusion_p5_decay09/best_model.pt \
        dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
        diffusion.T=200 \
        +num_samples=300 \
        +num_gpus=1

Usage with leakage modes:
    +leak_attention=True
    +leak_eos=True

Usage with EoS shift experiment:
    +leak_attention=True +eos_shift=5
    +leak_attention=True +eos_shift=-5

Usage with top-k decoding:
    +topk=True

Usage with trajectory collection:
    +collect_trajectories=True \
    +traj_num_samples=50

Usage with logits collection (top-n argmaxes per position per step):
    +collect_logits=True \
    +logits_top_n=3
    (logits are collected for the first traj_num_samples per shard.
     Output: logits.npz with arrays:
       - token_ids: int16, shape (N, T, L, top_n), sentinel -1 for non-masked
       - probs:     float16, shape (N, T, L, top_n), NaN for non-masked
     plus logits_index.csv mapping sample_idx → row in the tensor.)
"""

import os
import torch
import torch.multiprocessing as mp
import hydra
import numpy as np
import pandas as pd
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
from hydra.utils import to_absolute_path
from datasets import load_from_disk

from discrete_diffusion_model import DiffusionLM, MDLMNoiser
from tokenizer import get_tokenizer
from utils import from_Q_to_graph, evaluate_A, create_eval_dataframe


# ── Sampling ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def ancestral_sample(model, input_ids, corruptible_mask, attention_mask, T, device,
                     topk=False, collect_trajectory=False,
                     logits_buf_ids=None, logits_buf_probs=None):
    """
    MDLM ancestral sampling with optional top-k decoding, trajectory collection,
    and dense top-n logits collection.

    input_ids:       (B, L) — question tokens + [MASK] canvas,
                              with optional EoS pre-placed if leak_eos=True
    corruptible_mask:(B, L) — True for positions the model should denoise
    attention_mask:  (B, L) — all 1s normally, or cut at shifted EoS if leak_attention=True

    logits_buf_ids:   torch.Tensor[int16],   shape (n_log, T, L, top_n) on CPU, or None.
    logits_buf_probs: torch.Tensor[float16], shape (n_log, T, L, top_n) on CPU, or None.
        When provided (both must be), the first n_log samples in the batch get
        their (token_id, prob) for top-n predictions written into the buffer at
        every step. Non-masked positions are sentinel-filled (-1 / NaN).
        n_log is taken from logits_buf_ids.shape[0] and may be < B.

    Returns:
        x            (B, L) generated token ids
        traj or None — dict with 'unmask_step' and 'confidence' (B, L) tensors
    """
    B, L = input_ids.shape
    x    = input_ids.clone()

    total_masked = corruptible_mask.sum(dim=-1)

    if collect_trajectory:
        unmask_step                    = torch.full((B, L), -1, dtype=torch.long)
        confidence                     = torch.zeros(B, L, dtype=torch.float32)
        unmask_step[~corruptible_mask] = 0

    n_log    = logits_buf_ids.shape[0] if logits_buf_ids is not None else 0
    top_n    = logits_buf_ids.shape[-1] if n_log > 0 else 0

    for i in range(T, 0, -1):
        t_val    = i / T
        s_val    = (i - 1) / T
        step_num = T - i + 1

        sigma = MDLMNoiser.t_to_sigma(
            torch.tensor([t_val], device=device, dtype=torch.float32)
        )
        logits = model(x, sigma, attention_mask=attention_mask)
        p_x0   = logits.softmax(dim=-1)

        # ── Logits collection — vectorized, dense buffer ──────────────────────
        # For the first n_log samples in the batch, write (token_id, prob) for
        # the top-n predictions at every position into the preallocated CPU
        # buffer. Non-masked positions are sentinel-filled (-1 / NaN).
        if n_log > 0:
            top_probs_b, top_ids_b = p_x0[:n_log].topk(top_n, dim=-1)  # (n_log, L, top_n)
            mask_3d = (
                ((x[:n_log] == model.mask_token_id) & corruptible_mask[:n_log])
                .unsqueeze(-1)
            )  # (n_log, L, 1)
            top_ids_b   = torch.where(mask_3d, top_ids_b,   torch.full_like(top_ids_b,   -1))
            top_probs_b = torch.where(
                mask_3d, top_probs_b,
                torch.full_like(top_probs_b, float('nan')),
            )
            step_idx = T - i  # 0-based, step_idx ∈ [0, T)
            logits_buf_ids[:,   step_idx] = top_ids_b.to(torch.int16).cpu()
            logits_buf_probs[:, step_idx] = top_probs_b.to(torch.float16).cpu()

        if topk:
            for b in range(B):
                is_masked_b = (x[b] == model.mask_token_id) & corruptible_mask[b]
                num_masked  = is_masked_b.sum().item()
                if num_masked == 0:
                    continue

                k = max(1, round((t_val - s_val) * total_masked[b].item())) if s_val > 0 else num_masked

                max_prob    = p_x0[b].max(dim=-1).values
                masked_conf = max_prob.masked_fill(~is_masked_b, -1.0)
                topk_idx    = masked_conf.topk(k).indices

                selected_probs = p_x0[b, topk_idx]
                sampled_tokens = torch.multinomial(selected_probs, num_samples=1).squeeze(1)
                x[b, topk_idx] = sampled_tokens

                if collect_trajectory:
                    unmask_step[b, topk_idx] = step_num
                    conf_vals = selected_probs[torch.arange(k), sampled_tokens]
                    confidence[b, topk_idx]  = conf_vals.cpu()

        else:
            q_xs = p_x0 * (t_val - s_val)
            q_xs[:, :, model.mask_token_id] = s_val

            x_new = torch.multinomial(
                q_xs.view(B * L, -1), num_samples=1
            ).view(B, L)

            if collect_trajectory:
                was_masked    = (x == model.mask_token_id)
                still_masked  = (x_new == model.mask_token_id)
                just_unmasked = was_masked & ~still_masked

                for b in range(B):
                    ju = just_unmasked[b]
                    if ju.any():
                        chosen_tokens = x_new[b][ju]
                        conf_vals     = p_x0[b][ju]
                        conf_vals     = conf_vals[torch.arange(ju.sum()), chosen_tokens]
                        unmask_step[b, ju] = step_num
                        confidence[b, ju]  = conf_vals.cpu()

            is_masked = (x == model.mask_token_id)
            update    = is_masked & corruptible_mask
            x         = torch.where(update, x_new, x)

        # Non-corruptible positions are always fixed
        x[~corruptible_mask] = input_ids[~corruptible_mask]

    traj = {'unmask_step': unmask_step, 'confidence': confidence} if collect_trajectory else None
    return x, traj


# ── Worker function (one per GPU) ─────────────────────────────────────────────

def worker(rank, cfg, checkpoint_path, data_path, shards, out_dir, T,
           eos_token_id, bos_token_id, batch_size, topk, leak_attention, leak_eos, eos_shift,
           demask_pads,
           collect_trajectories, traj_num_samples, collect_logits, logits_top_n):

    device        = torch.device(f"cuda:{rank}")
    shard_indices = shards[rank]
    print(f"[rank {rank}] Starting on {device}, {len(shard_indices)} samples, batch_size={batch_size}")
    print(f"[rank {rank}] leak_attention={leak_attention}, leak_eos={leak_eos}, eos_shift={eos_shift}, demask_pads={demask_pads}")
    print(f"[rank {rank}] collect_trajectories={collect_trajectories}, collect_logits={collect_logits}, logits_top_n={logits_top_n}")

    tokenizer = get_tokenizer(cfg, use_mask=True)

    model = DiffusionLM(cfg).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"[rank {rank}] Loaded checkpoint — epoch {ckpt['epoch']}, loss {ckpt['loss']:.4f}")

    test_dataset   = load_from_disk(data_path)["test"]
    eval_df        = create_eval_dataframe()
    traj_rows      = []
    skipped_count  = 0
    traj_collected = 0

    # ── Logits buffer (dense, preallocated, sentinel-filled) ──────────────────
    if collect_logits:
        n_logits_max  = min(len(shard_indices), traj_num_samples)
        L_canvas      = cfg.training.max_length
        logits_buf_ids = torch.full(
            (n_logits_max, T, L_canvas, logits_top_n), -1, dtype=torch.int16,
        )
        logits_buf_probs = torch.full(
            (n_logits_max, T, L_canvas, logits_top_n), float('nan'), dtype=torch.float16,
        )
        logits_n_filled   = 0
        logits_index_rows = []
        approx_gb = n_logits_max * T * L_canvas * logits_top_n * 4 / 1e9
        print(f"[rank {rank}] Logits buffer: ({n_logits_max}, {T}, {L_canvas}, "
              f"{logits_top_n}) ≈ {approx_gb:.2f} GB CPU RAM")
    else:
        logits_buf_ids    = None
        logits_buf_probs  = None
        logits_n_filled   = 0
        logits_index_rows = []

    for batch_start in tqdm(range(0, len(shard_indices), batch_size), desc=f"rank {rank}"):
        batch_idx = shard_indices[batch_start : batch_start + batch_size]
        samples   = [test_dataset[i] for i in batch_idx]

        questions = [s["question"] for s in samples]
        cots      = [s["cot"]      for s in samples]
        answers   = [s["answer"]   for s in samples]

        # ── Tokenize questions only → full [MASK] canvas ──────────────────────
        tokenizer.pad_token = tokenizer.eos_token
        q_encodings = tokenizer(
            questions,
            padding="max_length",
            truncation=True,
            max_length=cfg.training.max_length,
            return_tensors="pt",
        )
        tokenizer.pad_token = "[PAD]"

        input_ids = q_encodings["input_ids"].to(device)
        B, L      = input_ids.shape

        corruptible_mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        q_lens = []
        for b, question in enumerate(questions):
            q_enc = tokenizer(question, add_special_tokens=False)
            q_len = len(q_enc["input_ids"])
            q_lens.append(q_len)
            corruptible_mask[b, q_len:] = True
            input_ids[b, q_len:] = model.mask_token_id

        # ── Default: full attention mask ───────────────────────────────────────
        attention_mask = torch.ones(B, L, dtype=torch.long, device=device)

        # ── Leakage modes / gt tokenization ───────────────────────────────────
        want_traj   = collect_trajectories and (traj_collected < traj_num_samples)
        want_logits = collect_logits and (traj_collected < traj_num_samples)
        need_gt     = leak_attention or leak_eos or want_traj or want_logits or eos_shift != 0

        gt_tokens_batch = [None] * B

        if need_gt:
            tokenizer.pad_token = tokenizer.eos_token
            full_texts = [
                f"{q} {c} {a}" if cfg.training.train_on_cots else f"{q} {a}"
                for q, c, a in zip(questions, cots, answers)
            ]
            gt_encodings = tokenizer(
                full_texts,
                padding="max_length",
                truncation=True,
                max_length=cfg.training.max_length,
                return_tensors="pt",
            )
            tokenizer.pad_token = "[PAD]"
            gt_ids = gt_encodings["input_ids"]

            gt_tokens_batch = [
                tokenizer.convert_ids_to_tokens(gt_ids[b].tolist())
                for b in range(B)
            ]

            # Find raw gt EoS / second-BoS positions per sample (no clamp).
            # The second BoS marks the start of the final answer block; its
            # length is gt_eos_pos - gt_bos2_pos + 1.
            gt_eos_pos_list  = []
            gt_bos2_pos_list = []
            for b in range(B):
                gt_ids_b = gt_ids[b].tolist()
                eos_in_corruptible = [
                    i for i in range(q_lens[b], L)
                    if gt_ids_b[i] == eos_token_id
                ]
                gt_eos_pos  = eos_in_corruptible[0] if eos_in_corruptible else L - 1
                bos_positions = [i for i in range(L) if gt_ids_b[i] == bos_token_id]
                gt_bos2_pos = bos_positions[1] if len(bos_positions) >= 2 else None
                gt_eos_pos_list.append(gt_eos_pos)
                gt_bos2_pos_list.append(gt_bos2_pos)

            # ── Feasibility filter ────────────────────────────────────────────
            # When eos_shift != 0, drop samples whose canvas (q_len .. shifted_eos)
            # is too small to fit the final answer block, or whose shifted EoS
            # falls outside [q_len, L-1]. These samples are physically incapable
            # of producing the right answer, so we skip them entirely (no model
            # run, no eval row, no trajectory/logits row).
            if eos_shift != 0:
                feasible_b = []
                for b in range(B):
                    gt_eos_pos  = gt_eos_pos_list[b]
                    gt_bos2_pos = gt_bos2_pos_list[b]
                    if gt_bos2_pos is None:
                        feasible_b.append(False)
                        continue
                    shifted_eos_raw = gt_eos_pos + eos_shift
                    final_ans_len   = gt_eos_pos - gt_bos2_pos + 1
                    room            = shifted_eos_raw - q_lens[b] + 1
                    upper_ok        = shifted_eos_raw <= L - 1
                    feasible_b.append(upper_ok and (room >= final_ans_len))

                keep_idx = [b for b, f in enumerate(feasible_b) if f]
                skipped_in_batch = B - len(keep_idx)
                skipped_count += skipped_in_batch

                if not keep_idx:
                    continue  # entire batch infeasible → next batch

                if skipped_in_batch > 0:
                    keep_t           = torch.tensor(keep_idx, device=device, dtype=torch.long)
                    input_ids        = input_ids.index_select(0, keep_t)
                    attention_mask   = attention_mask.index_select(0, keep_t)
                    corruptible_mask = corruptible_mask.index_select(0, keep_t)
                    q_lens           = [q_lens[b]            for b in keep_idx]
                    questions        = [questions[b]         for b in keep_idx]
                    cots             = [cots[b]              for b in keep_idx]
                    answers          = [answers[b]           for b in keep_idx]
                    batch_idx        = [batch_idx[b]         for b in keep_idx]
                    gt_tokens_batch  = [gt_tokens_batch[b]   for b in keep_idx]
                    gt_eos_pos_list  = [gt_eos_pos_list[b]   for b in keep_idx]
                    B                = input_ids.shape[0]

            # Final shifted EoS positions (no clamp; feasibility already verified
            # for shift != 0, and shift == 0 is trivially within range).
            gt_eos_positions = [gt_eos_pos_list[b] + eos_shift for b in range(B)]

            if leak_eos:
                # Place EoS at the shifted position and protect it
                for b in range(B):
                    eos_pos = gt_eos_positions[b]
                    input_ids[b, eos_pos]        = eos_token_id
                    corruptible_mask[b, eos_pos] = False

            if leak_attention:
                # Cut attention mask at the shifted EoS position (inclusive)
                attention_mask = torch.zeros(B, L, dtype=torch.long, device=device)
                for b in range(B):
                    attention_mask[b, :gt_eos_positions[b] + 1] = 1

                if not demask_pads:
                    # Pad-region positions (attention_mask==0) are excluded from
                    # corruptible_mask, so the sampler never overwrites them and
                    # they remain [MASK] for the whole denoising. Only valid
                    # under leak_attention=True (validated in main).
                    corruptible_mask = corruptible_mask & attention_mask.bool()

        # ── Logits buffer slice for this batch (None if not collecting) ───────
        if collect_logits and want_logits:
            n_log_batch = min(B, n_logits_max - logits_n_filled)
        else:
            n_log_batch = 0

        if n_log_batch > 0:
            logits_view_ids   = logits_buf_ids  [logits_n_filled : logits_n_filled + n_log_batch]
            logits_view_probs = logits_buf_probs[logits_n_filled : logits_n_filled + n_log_batch]
        else:
            logits_view_ids   = None
            logits_view_probs = None

        generated, traj = ancestral_sample(
            model, input_ids, corruptible_mask, attention_mask, T, device,
            topk=topk,
            collect_trajectory=want_traj,
            logits_buf_ids=logits_view_ids,
            logits_buf_probs=logits_view_probs,
        )

        # Index rows for the samples whose logits we just wrote.
        # num_layers is populated below in the eval loop, where graph parsing
        # happens. Track the offset so we can write back into the right rows.
        logits_index_offset = len(logits_index_rows)
        for b in range(n_log_batch):
            logits_index_rows.append({
                'sample_idx': batch_idx[b],
                'row':        logits_n_filled + b,
                'q_len':      q_lens[b],
                'eos_pos':    int(gt_eos_positions[b]) if need_gt else -1,
                'num_layers': -1,  # filled in eval loop
            })
        logits_n_filled += n_log_batch

        gen_tokens_batch = [tokenizer.convert_ids_to_tokens(generated[b].tolist()) for b in range(B)]

        for b in range(B):
            try:
                graph      = from_Q_to_graph(questions[b])
                num_layers = graph.ls
            except Exception as e:
                print(f"[rank {rank}] Graph parsing error sample {batch_idx[b]}: {e}")
                graph      = None
                num_layers = np.nan

            # Backfill num_layers into the logits index for this batch
            if b < n_log_batch:
                logits_index_rows[logits_index_offset + b]['num_layers'] = (
                    int(num_layers) if not (isinstance(num_layers, float) and np.isnan(num_layers)) else -1
                )

            gen_tokens_b = gen_tokens_batch[b]
            gen_ids_b    = generated[b].tolist()

            eos_positions = [
                i for i in range(q_lens[b], L)
                if gen_ids_b[i] == eos_token_id
            ]
            trim_pos = (eos_positions[0] + 1) if eos_positions else L

            gen_tokens_clean = gen_tokens_b[:trim_pos]
            generated_answer = " ".join(gen_tokens_clean[q_lens[b]:])

            # ── Evaluation ────────────────────────────────────────────────────
            try:
                if graph is None:
                    raise ValueError("Graph parsing failed")
                has_cot    = "BoT" in generated_answer
                evaluation = evaluate_A(
                    graph, generated_answer,
                    BoS_tokens=True, BoT_tokens=has_cot,
                )
                evaluation.add_row_df(eval_df)
            except Exception as e:
                print(f"[rank {rank}] Sample {batch_idx[b]} evaluation error: {e}")
                nan_row = {col: np.nan for col in eval_df.columns}
                ind = 0 if eval_df.empty else eval_df.index.max() + 1
                eval_df.loc[ind] = nan_row

            # ── Trajectory collection (logits go through the buffer above) ────
            if want_traj and traj_collected < traj_num_samples:
                gt_tokens_b = gt_tokens_batch[b]

                if traj is not None:
                    unmask_step_b = traj['unmask_step'][b]
                    confidence_b  = traj['confidence'][b]

                    try:
                        eot_pos = gen_tokens_b.index('EoT')
                    except ValueError:
                        eot_pos = trim_pos

                    # Collect full canvas (all L positions)
                    for pos in range(L):
                        is_corruptible = pos >= q_lens[b]

                        if pos < q_lens[b]:
                            region = 'question'
                        elif pos <= eot_pos:
                            region = 'cot'
                        else:
                            region = 'answer'

                        gt_tok = gt_tokens_b[pos] if gt_tokens_b is not None else None

                        traj_rows.append({
                            'sample_idx':     batch_idx[b],
                            'position':       pos,
                            'token':          gen_tokens_b[pos],
                            'gt_token':       gt_tok,
                            'is_correct':     gen_tokens_b[pos] == gt_tok if gt_tok is not None else None,
                            'gt_answer':      answers[b],
                            'unmask_step':    unmask_step_b[pos].item(),
                            'confidence':     confidence_b[pos].item(),
                            'is_corruptible': is_corruptible,
                            'region':         region,
                            'q_len':          q_lens[b],
                            'num_layers':     num_layers,
                            'T':              T,
                            'topk':           topk,
                            'question':       questions[b],
                            'leaked_eos_pos': gt_eos_positions[b] if (leak_eos and need_gt) else None,
                        })

                traj_collected += 1

    # ── Save evaluation results ───────────────────────────────────────────────
    out_path = os.path.join(out_dir, f"results_shard_{rank}.csv")
    eval_df.to_csv(out_path, index=False)
    print(f"[rank {rank}] Saved {len(eval_df)} rows to {out_path}")
    print(f"[rank {rank}] Skipped {skipped_count} samples (infeasible eos_shift={eos_shift})")

    # ── Save per-shard meta (skipped count, etc.) ─────────────────────────────
    meta_path = os.path.join(out_dir, f"meta_shard_{rank}.csv")
    pd.DataFrame([{
        'shard':                     rank,
        'eos_shift':                 eos_shift,
        'num_evaluated':             len(eval_df),
        'num_skipped_invalid_shift': skipped_count,
    }]).to_csv(meta_path, index=False)

    print(f"[rank {rank}] --- Summary ---")
    for col in eval_df.columns:
        if col != "num_layers":
            print(f"  {col}: {eval_df[col].astype(float).mean():.4f}")

    # ── Save trajectories ─────────────────────────────────────────────────────
    if collect_trajectories and traj_rows:
        traj_path = os.path.join(out_dir, f"trajectories_shard_{rank}.csv")
        pd.DataFrame(traj_rows).to_csv(traj_path, index=False)
        print(f"[rank {rank}] Saved {traj_collected} trajectory samples to {traj_path}")

    # ── Save logits (dense npz + small index csv) ─────────────────────────────
    if collect_logits and logits_n_filled > 0:
        logits_path = os.path.join(out_dir, f"logits_shard_{rank}.npz")
        np.savez_compressed(
            logits_path,
            token_ids=logits_buf_ids  [:logits_n_filled].numpy(),
            probs    =logits_buf_probs[:logits_n_filled].numpy(),
        )
        index_path = os.path.join(out_dir, f"logits_index_shard_{rank}.csv")
        pd.DataFrame(logits_index_rows).to_csv(index_path, index=False)
        print(f"[rank {rank}] Saved logits "
              f"({logits_n_filled} samples, top-{logits_top_n}) to {logits_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):

    checkpoint_path      = to_absolute_path(cfg.checkpoint)
    data_path            = to_absolute_path(cfg.dataset.data_dir)

    num_gpus              = cfg.get("num_gpus", 1)
    num_samples_per_layer = int(cfg.get("num_samples_per_layer", 50))  # -1 = all
    batch_size            = cfg.get("eval_batch_size", 8)
    T                    = cfg.diffusion.T
    topk                 = bool(cfg.get("topk", False))
    leak_attention       = bool(cfg.get("leak_attention", False))
    leak_eos             = bool(cfg.get("leak_eos", False))
    eos_shift            = int(cfg.get("eos_shift", 0))
    # demask_pads: when False (only valid with leak_attention=True), positions
    # past the leak attention cutoff are excluded from corruptible_mask, so the
    # sampler never overwrites them — they stay [MASK] for the whole denoising.
    # Default True preserves prior behaviour.
    demask_pads          = bool(cfg.get("demask_pads", True))
    if not demask_pads and not leak_attention:
        raise ValueError(
            "demask_pads=False requires leak_attention=True — without an attention "
            "cutoff there is no defined pad region to skip."
        )
    collect_trajectories = bool(cfg.get("collect_trajectories", False))
    traj_num_samples     = int(cfg.get("traj_num_samples", 20))
    collect_logits       = bool(cfg.get("collect_logits", False))
    logits_top_n         = int(cfg.get("logits_top_n", 1))

    print(f"Starting Diffusion Model evaluation...")
    print(f"Evaluating with {num_gpus} GPU(s), T={T}, batch_size={batch_size}, topk={topk}")
    print(f"Leakage modes: leak_attention={leak_attention}, leak_eos={leak_eos}, eos_shift={eos_shift}, demask_pads={demask_pads}")
    if collect_trajectories:
        print(f"Trajectory collection enabled for {traj_num_samples} samples (full canvas)")
    if collect_logits:
        print(f"Logits collection enabled (top {logits_top_n}) for {traj_num_samples} samples")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Dataset:    {data_path}")

    tokenizer    = get_tokenizer(cfg, use_mask=True)
    eos_token_id = tokenizer.encode("EoS")[0]
    bos_token_id = tokenizer.encode("BoS")[0]

    test_dataset = load_from_disk(data_path)["test"]

    # ── Per-layer balanced sampling ───────────────────────────────────────────
    # Iterate the test set once, parse each question's graph depth, and take the
    # first `num_samples_per_layer` per depth (or all if -1). Order is sequential
    # for reproducibility — no random sampling.
    print(f"Selecting up to {num_samples_per_layer} samples per layer depth "
          f"(test set size: {len(test_dataset)})")
    per_layer_idx: dict = {}
    parse_failures = 0
    for i in range(len(test_dataset)):
        try:
            depth = from_Q_to_graph(test_dataset[i]["question"]).ls
        except Exception:
            parse_failures += 1
            continue
        bucket = per_layer_idx.setdefault(depth, [])
        if num_samples_per_layer < 0 or len(bucket) < num_samples_per_layer:
            bucket.append(i)

    selected_indices: list = []
    for depth in sorted(per_layer_idx.keys()):
        idxs = per_layer_idx[depth]
        selected_indices.extend(idxs)
        print(f"  depth={depth}: {len(idxs)} samples")
    if parse_failures:
        print(f"  (skipped {parse_failures} samples with graph-parse failures)")
    print(f"Total selected: {len(selected_indices)} samples")

    # Round-robin shard assignment so each GPU sees a balanced depth mix
    shards = [selected_indices[rank::num_gpus] for rank in range(num_gpus)]
    for r, s in enumerate(shards):
        print(f"  GPU {r}: {len(s)} samples")

    checkpoint_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
    if eos_shift > 0:
        shift_suffix = f"_shiftp{eos_shift}"
    elif eos_shift < 0:
        shift_suffix = f"_shiftn{abs(eos_shift)}"
    else:
        shift_suffix = ""
    leak_suffix = f"_la{int(leak_attention)}_le{int(leak_eos)}{shift_suffix}"
    # Append a marker only when the new flag is non-default (False), so existing
    # eval directories from prior runs keep their names.
    pads_suffix = "_nopads" if not demask_pads else ""

    # Output root: defaults to next-to-checkpoint (legacy behaviour). Override
    # via +output_root=... to redirect e.g. to $WORK on a different filesystem.
    # Under output_root, results land in <output_root>/<model_name>/eval_*/
    # where model_name = "<checkpoint_dir_name>_<checkpoint_name>".
    output_root = cfg.get("output_root", None)
    if output_root:
        ckpt_dir_name = os.path.basename(os.path.dirname(checkpoint_path))
        model_name    = f"{ckpt_dir_name}_{checkpoint_name}"
        base_dir      = os.path.join(to_absolute_path(output_root), model_name)
    else:
        base_dir = os.path.dirname(checkpoint_path)

    out_dir = os.path.join(
        base_dir,
        f"eval_{checkpoint_name}_topk{topk}{leak_suffix}{pads_suffix}",
    )
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}")

    cfg_plain = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

    worker_args = (
        cfg_plain, checkpoint_path, data_path, shards, out_dir, T,
        eos_token_id, bos_token_id, batch_size, topk, leak_attention, leak_eos, eos_shift,
        demask_pads,
        collect_trajectories, traj_num_samples, collect_logits, logits_top_n,
    )

    if num_gpus == 1:
        worker(0, *worker_args)
    else:
        mp.spawn(worker, args=worker_args, nprocs=num_gpus, join=True)

    # ── Merge evaluation shards ───────────────────────────────────────────────
    print("\nAll workers done. Merging shard results...")
    shard_files = [os.path.join(out_dir, f"results_shard_{r}.csv") for r in range(num_gpus)]
    merged      = pd.concat([pd.read_csv(f) for f in shard_files], ignore_index=True)

    merged_path = os.path.join(out_dir, "results_merged.csv")
    merged.to_csv(merged_path, index=False)
    print(f"Saved merged results ({len(merged)} samples) to {merged_path}")

    print("\n--- Overall metrics ---")
    summary = {"num_samples": len(merged)}
    for col in merged.columns:
        if col != "num_layers":
            val = merged[col].astype(float).mean()
            summary[col] = val
            print(f"  {col}: {val:.4f}")

    for num_l in sorted(merged["num_layers"].dropna().unique()):
        layer_df = merged[merged["num_layers"] == num_l]
        print(f"\n--- num_layers={int(num_l)} ({len(layer_df)} samples) ---")
        for col in merged.columns:
            if col != "num_layers":
                val = layer_df[col].astype(float).mean()
                summary[f"{col}_l{int(num_l)}"] = val
                print(f"  {col}: {val:.4f}")

    # ── Merge per-shard meta (skipped counts) ─────────────────────────────────
    meta_files = [os.path.join(out_dir, f"meta_shard_{r}.csv") for r in range(num_gpus)]
    meta_files = [f for f in meta_files if os.path.exists(f)]
    total_skipped = 0
    if meta_files:
        meta_merged   = pd.concat([pd.read_csv(f) for f in meta_files], ignore_index=True)
        total_skipped = int(meta_merged['num_skipped_invalid_shift'].sum())
        meta_merged.to_csv(os.path.join(out_dir, "meta.csv"), index=False)
        print(f"\n--- Feasibility ---")
        print(f"  num_skipped_invalid_shift: {total_skipped}")
    summary['num_skipped_invalid_shift'] = total_skipped
    summary['eos_shift']                 = eos_shift

    summary_path = os.path.join(out_dir, "summary.csv")
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(f"\nSaved summary to {summary_path}")

    # ── Merge trajectory shards ───────────────────────────────────────────────
    if collect_trajectories:
        traj_files = [os.path.join(out_dir, f"trajectories_shard_{r}.csv") for r in range(num_gpus)]
        traj_files = [f for f in traj_files if os.path.exists(f)]
        if traj_files:
            traj_merged      = pd.concat([pd.read_csv(f) for f in traj_files], ignore_index=True)
            traj_merged_path = os.path.join(out_dir, "trajectories.csv")
            traj_merged.to_csv(traj_merged_path, index=False)
            print(f"Saved merged trajectories ({len(traj_merged)} rows) to {traj_merged_path}")

    # ── Merge logits shards (dense npz + index csv) ───────────────────────────
    if collect_logits:
        logits_files = [os.path.join(out_dir, f"logits_shard_{r}.npz")       for r in range(num_gpus)]
        index_files  = [os.path.join(out_dir, f"logits_index_shard_{r}.csv") for r in range(num_gpus)]
        logits_files = [f for f in logits_files if os.path.exists(f)]
        index_files  = [f for f in index_files  if os.path.exists(f)]
        if logits_files:
            arrays_ids, arrays_probs, offsets = [], [], []
            running = 0
            for f in logits_files:
                z = np.load(f)
                arrays_ids.append  (z['token_ids'])
                arrays_probs.append(z['probs'])
                offsets.append(running)
                running += z['token_ids'].shape[0]
            merged_ids   = np.concatenate(arrays_ids,   axis=0)
            merged_probs = np.concatenate(arrays_probs, axis=0)
            np.savez_compressed(
                os.path.join(out_dir, "logits.npz"),
                token_ids=merged_ids, probs=merged_probs,
            )
            print(f"Saved merged logits ({merged_ids.shape[0]} samples, "
                  f"shape={merged_ids.shape}) to logits.npz")

            idx_dfs = []
            for f, off in zip(index_files, offsets):
                df = pd.read_csv(f)
                df['row'] = df['row'] + off
                idx_dfs.append(df)
            pd.concat(idx_dfs, ignore_index=True).to_csv(
                os.path.join(out_dir, "logits_index.csv"), index=False,
            )
            print(f"Saved logits_index.csv "
                  f"({sum(len(d) for d in idx_dfs)} rows)")


if __name__ == "__main__":
    main()
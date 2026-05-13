"""
Minimal MDLM inference script for sanity checking.
Runs both standard sampling and topk on the same sample and compares results.

Usage:
    python test_diffusion_generation.py \
        +checkpoint=/home/3169373/models/diffusion_p5_decay09/best_model.pt \
        dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
        diffusion.T=200
"""

import torch
import hydra
from collections import defaultdict
from omegaconf import DictConfig
from hydra.utils import to_absolute_path
from datasets import load_from_disk

from discrete_diffusion_model import DiffusionLM, MDLMNoiser
from tokenizer import get_tokenizer
from utils import from_Q_to_graph, evaluate_A


@torch.no_grad()
def run_sampling(model, input_ids, corruptible_mask, T, device, tokenizer,
                 eos_token_id, topk=False):
    """
    Runs MDLM sampling (standard or topk) and returns the generated sequence
    along with per-step EoS and content unmask counts.
    """
    B, L = input_ids.shape
    x    = input_ids.clone()

    attention_mask = torch.ones(B, L, device=device, dtype=torch.long)
    total_masked   = corruptible_mask.sum(dim=-1)

    # step -> {'eos': int, 'content': int}
    step_counts = defaultdict(lambda: {'eos': 0, 'content': 0})

    for i in range(T, 0, -1):
        t_val    = i / T
        s_val    = (i - 1) / T
        step_num = T - i + 1

        sigma = MDLMNoiser.t_to_sigma(
            torch.tensor([t_val], device=device, dtype=torch.float32)
        )
        logits = model(x, sigma, attention_mask=attention_mask)
        p_x0   = logits.softmax(dim=-1)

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

                for pos, tok in zip(topk_idx.tolist(), sampled_tokens.tolist()):
                    if tok == eos_token_id:
                        step_counts[step_num]['eos'] += 1
                    else:
                        step_counts[step_num]['content'] += 1

        else:
            q_xs = p_x0 * (t_val - s_val)
            q_xs[:, :, model.mask_token_id] = s_val

            x_new = torch.multinomial(
                q_xs.view(B * L, -1), num_samples=1
            ).view(B, L)

            was_masked    = (x == model.mask_token_id)
            still_masked  = (x_new == model.mask_token_id)
            just_unmasked = was_masked & ~still_masked

            for pos in just_unmasked[0].nonzero(as_tuple=True)[0].tolist():
                tok = x_new[0, pos].item()
                if tok == eos_token_id:
                    step_counts[step_num]['eos'] += 1
                else:
                    step_counts[step_num]['content'] += 1

            is_masked = (x == model.mask_token_id)
            update    = is_masked & corruptible_mask
            x         = torch.where(update, x_new, x)

        x[~corruptible_mask] = input_ids[~corruptible_mask]

    return x, step_counts


def print_eos_distribution(step_counts, T, label):
    """Print a bar chart of EoS tokens unmasked per step."""
    max_eos = max((v['eos'] for v in step_counts.values()), default=1)
    max_eos = max(max_eos, 1)
    bar_width = 40

    print(f"\n  EoS unmask distribution — {label}")
    print(f"  {'step':>5}  {'EoS':>5}  {'content':>7}  bar")
    print(f"  {'-'*60}")

    # print only steps where something was unmasked
    for step in sorted(step_counts.keys()):
        eos     = step_counts[step]['eos']
        content = step_counts[step]['content']
        bar_len = int(eos / max_eos * bar_width)
        bar     = '█' * bar_len
        print(f"  {step:>5}  {eos:>5}  {content:>7}  {bar}")

    total_eos     = sum(v['eos']     for v in step_counts.values())
    total_content = sum(v['content'] for v in step_counts.values())
    print(f"  {'TOTAL':>5}  {total_eos:>5}  {total_content:>7}")


def decode_and_trim(generated, tokenizer, q_len, eos_token_id):
    gen_ids    = generated[0].tolist()
    gen_tokens = tokenizer.convert_ids_to_tokens(gen_ids)
    eos_positions = [i for i in range(q_len, len(gen_ids)) if gen_ids[i] == eos_token_id]
    trim_pos = (eos_positions[0] + 1) if eos_positions else len(gen_ids)
    return " ".join(gen_tokens[q_len:trim_pos])


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer    = get_tokenizer(cfg, use_mask=True)
    eos_token_id = tokenizer.encode("EoS")[0]

    print(">>> Loading model...")
    model = DiffusionLM(cfg).to(device)
    checkpoint_path = to_absolute_path(cfg.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    print(f"Loaded checkpoint — epoch {checkpoint['epoch']}, loss {checkpoint['loss']:.4f}")

    data_path = to_absolute_path(cfg.dataset.data_dir)
    ds = load_from_disk(data_path)["test"]

    import random
    idx = random.randint(0, len(ds) - 1)
    sample = ds[idx]
    question            = sample["question"]
    ground_truth_cot    = sample["cot"]
    ground_truth_answer = sample["answer"]

    print(f"\n{'='*60}")
    print(f"Sample index: {idx}")
    print(f"Question:\n  {question}")
    print(f"Ground truth answer:\n  {ground_truth_answer}")
    print(f"{'='*60}\n")

    # Build input — question tokens + [MASK] canvas
    question_enc = tokenizer(question, add_special_tokens=False)
    q_len        = len(question_enc["input_ids"])

    tokenizer.pad_token = tokenizer.eos_token
    encoding = tokenizer(
        question,
        padding="max_length",
        truncation=True,
        max_length=cfg.training.max_length,
        return_tensors="pt",
    )
    tokenizer.pad_token = "[PAD]"

    input_ids = encoding["input_ids"].to(device)
    corruptible_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    corruptible_mask[0, q_len:] = True
    input_ids[0, q_len:] = model.mask_token_id

    T = cfg.diffusion.T
    print(f"Running both sampling strategies with T={T}...\n")

    # --- Standard sampling ---
    gen_std, counts_std = run_sampling(
        model, input_ids.clone(), corruptible_mask, T, device,
        tokenizer, eos_token_id, topk=False
    )
    answer_std = decode_and_trim(gen_std, tokenizer, q_len, eos_token_id)

    # --- TopK sampling ---
    gen_topk, counts_topk = run_sampling(
        model, input_ids.clone(), corruptible_mask, T, device,
        tokenizer, eos_token_id, topk=True
    )
    answer_topk = decode_and_trim(gen_topk, tokenizer, q_len, eos_token_id)

    # --- Side by side comparison ---
    print(f"{'='*60}")
    print(f"STANDARD SAMPLING answer:\n  {answer_std}")
    print(f"\nTOPK SAMPLING answer:\n  {answer_topk}")
    print(f"\nGROUND TRUTH answer:\n  {ground_truth_answer}")
    print(f"{'='*60}")

    # --- EoS distribution ---
    print_eos_distribution(counts_std,  T, "Standard Sampling")
    print_eos_distribution(counts_topk, T, "TopK Sampling")

    # --- Evaluation ---
    print(f"\n{'='*60}")
    try:
        graph = from_Q_to_graph(question)

        print("Standard sampling evaluation:")
        has_cot = "BoT" in answer_std
        eval_std = evaluate_A(graph, answer_std, BoS_tokens=True, BoT_tokens=has_cot)
        print(eval_std)

        print("\nTopK sampling evaluation:")
        has_cot = "BoT" in answer_topk
        eval_topk = evaluate_A(graph, answer_topk, BoS_tokens=True, BoT_tokens=has_cot)
        print(eval_topk)
    except Exception as e:
        print(f"Evaluation failed: {e}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
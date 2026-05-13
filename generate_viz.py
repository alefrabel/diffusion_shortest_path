"""
Generate an HTML visualization of the denoising trajectory for a single sample.

Optional logits overlay: pass --logits_npz and --logits_index_csv to render the
model's argmax token in a distinct colour at every still-masked corruptible
position, on every step of the trajectory.

Usage:
    python generate_viz.py \
        --traj_csv ../full_traj_leaky/<model>/eval_best_model_topkFalse_la1_le1/trajectories.csv \
        --logits_npz       ../full_traj_leaky/<model>/eval_best_model_topkFalse_la1_le1/logits.npz \
        --logits_index_csv ../full_traj_leaky/<model>/eval_best_model_topkFalse_la1_le1/logits_index.csv \
        --num_layers 4 \
        --output viz_with_predictions.html
"""

import argparse
import json
import pandas as pd
import random
import numpy as np
import os
import sys

# Allow importing the project's evaluation utilities. generate_viz.py lives at
# DP_comb/, the modules at DP_comb/src/dp_planning/.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src', 'dp_planning'))
from utils import from_Q_to_graph, evaluate_A

# ── Argument parsing ───────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument('--traj_csv',         required=True)
parser.add_argument('--num_layers',       type=int, default=None)
parser.add_argument('--sample_idx',       type=int, default=None)
parser.add_argument('--output',           default='viz.html')
parser.add_argument('--logits_npz',       default=None,
                    help='Optional path to logits.npz from collect_logits=True')
parser.add_argument('--logits_index_csv', default=None,
                    help='Optional path to logits_index.csv (sample_idx -> npz row)')
parser.add_argument('--max_graph_depth',         type=int, default=7,
                    help='Vocab build param (default matches configs/dataset/default.yaml)')
parser.add_argument('--max_num_nodes_per_layer', type=int, default=6)
parser.add_argument('--max_edge_cost',           type=int, default=5)
args = parser.parse_args()

# ── Load data ──────────────────────────────────────────────────────────────────

df = pd.read_csv(args.traj_csv)
T  = int(df['T'].iloc[0])

# Select sample
if args.sample_idx is not None:
    sample_idx = args.sample_idx
else:
    available = df['sample_idx'].unique()
    if args.num_layers is not None:
        layer_samples = df[df['num_layers'] == args.num_layers]['sample_idx'].unique()
        if len(layer_samples) == 0:
            raise ValueError(f"No samples found with num_layers={args.num_layers}. "
                             f"Available depths: {sorted(df['num_layers'].unique())}")
        sample_idx = random.choice(layer_samples)
    else:
        sample_idx = random.choice(available)

sample = df[df['sample_idx'] == sample_idx].sort_values('position').reset_index(drop=True)
print(f"Sample idx: {sample_idx}, num_layers: {sample['num_layers'].iloc[0]}, "
      f"num_tokens: {len(sample)}, T: {T}")

# ── Build token data ───────────────────────────────────────────────────────────

# Visualize the FULL canvas — do not trim at the first generated EoS. We still
# need to know where the gt EoS should be (for the yellow marker) and where the
# first generated EoS landed (for extracting the answer string for comparison).

q_len = int(sample['q_len'].iloc[0])

# GT string + canvas position of the first gt EoS in the corruptible region
gt_tok_series = sample[sample['position'] >= q_len]['gt_token'].tolist()
try:
    gt_eos_idx        = gt_tok_series.index('EoS')
    gt_string         = ' '.join(str(t) for t in gt_tok_series[:gt_eos_idx + 1])
    gt_eos_canvas_pos = q_len + gt_eos_idx
except ValueError:
    gt_string         = ' '.join(str(t) for t in gt_tok_series)
    gt_eos_canvas_pos = None

# First generated EoS in the corruptible region (used only to bound the answer
# string for comparison — the canvas viz keeps all positions).
eos_rows           = sample[(sample['token'] == 'EoS') & (sample['position'] >= q_len)]
gen_eos_canvas_pos = int(eos_rows.iloc[0]['position']) if len(eos_rows) > 0 else None

# Leaked EoS position — None if not present or not leaked
_lep = sample['leaked_eos_pos'].iloc[0] if 'leaked_eos_pos' in sample.columns else None
leaked_eos_pos = int(_lep) if _lep is not None and str(_lep) != 'nan' else None

# Ground truth answer string from gt_answer column (display only — not used for verdict)
gt_answer_str = str(sample['gt_answer'].iloc[0]).strip()

# ── Build the generated string the way the eval pipeline does ────────────────
# evaluate_diffusion.py:464–467 trims at the FIRST gen-EoS in the corruptible
# region, then takes everything from q_len up to and including that EoS.
gen_tokens_all = sample.sort_values('position')['token'].tolist()
trim_pos = (gen_eos_canvas_pos + 1) if gen_eos_canvas_pos is not None else len(gen_tokens_all)
gen_clean = gen_tokens_all[:trim_pos]
gen_answer_str = ' '.join(gen_clean[q_len:]).strip()

# ── Run the real eval (utils.evaluate_A) on the generated answer ─────────────
# This is what produces the metrics in summary.csv. Replaces the misleading
# string-equality check we had before.
question_str = str(sample['question'].iloc[0])
eval_results = {}
try:
    graph     = from_Q_to_graph(question_str)
    has_cot   = 'BoT' in gen_answer_str
    ev        = evaluate_A(graph, gen_answer_str, BoS_tokens=True, BoT_tokens=has_cot)
    eval_results = ev.to_dict() if hasattr(ev, 'to_dict') else {
        k: getattr(ev, k) for k in (
            'syntax_errors', 'is_A_path_possible', 'is_A_cost_consistent',
            'is_A_cost_optimal', 'is_A_path_length_correct',
            'is_A_cost_optimal_and_consistent', 'is_A_path_correct',
        ) if hasattr(ev, k)
    }
    eval_results = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in eval_results.items()}
except Exception as e:
    print(f"[warn] evaluate_A failed: {e}")

# Headline verdict — matches the paper's main reported metric.
answer_correct = bool(eval_results.get('is_A_cost_optimal_and_consistent', False))

print(f"Generated answer: {gen_answer_str}")
print(f"Ground truth:     {gt_answer_str}")
print(f"Eval verdict:     is_A_cost_optimal_and_consistent={answer_correct}")
print(f"Full eval:        {eval_results}")

# ── Optional: per-step argmax predictions for masked positions ───────────────
# If logits are provided, slice (T, L) arrays of (token_id, prob) for our sample
# and attach `preds` to each corruptible token so the JS can render the model's
# current best guess at every still-masked position on every step.
predictions_by_pos = {}     # pos -> {step_idx: {tok, p}}
have_logits        = False

if args.logits_npz and args.logits_index_csv:
    idx_df = pd.read_csv(args.logits_index_csv)
    match  = idx_df[idx_df['sample_idx'] == sample_idx]
    if len(match) == 0:
        print(f"[warn] sample_idx={sample_idx} not in {args.logits_index_csv}; skipping logits overlay")
    else:
        npz_row    = int(match['row'].iloc[0])
        npz        = np.load(args.logits_npz)
        token_ids  = npz['token_ids'][npz_row, :, :, 0]   # (T, L) int16
        probs      = npz['probs'][npz_row, :, :, 0]       # (T, L) float16

        # Reconstruct the model's vocab — must match get_tokenizer(cfg, use_mask=True).
        vocab = (["BoT", "EoT", "BoS", "EoS", "|", "[", "]", "[UNK]", "[PAD]"]
                 + [f"l{i}" for i in range(args.max_graph_depth)]
                 + [f"n{i}" for i in range(args.max_graph_depth * args.max_num_nodes_per_layer)]
                 + [str(c) for c in range(args.max_edge_cost * args.max_graph_depth)]
                 + ["[MASK]"])  # PreTrainedTokenizerFast appends mask_token at the end

        T_logits, L_logits = token_ids.shape
        if T_logits != T:
            print(f"[warn] T mismatch: trajectories.T={T} but logits.T={T_logits}; using min")
        T_use = min(T_logits, T)

        for tok_pos in sample[sample['is_corruptible']]['position'].astype(int):
            pos_preds = {}
            for s in range(T_use):
                tid = int(token_ids[s, tok_pos])
                if tid < 0:
                    continue   # sentinel — position was not masked at this step
                if not (0 <= tid < len(vocab)):
                    tok_str = f"?{tid}"
                else:
                    tok_str = vocab[tid]
                pos_preds[s] = {'tok': tok_str, 'p': round(float(probs[s, tok_pos]), 3)}
            if pos_preds:
                predictions_by_pos[int(tok_pos)] = pos_preds

        have_logits = True
        print(f"Loaded logits for {len(predictions_by_pos)} corruptible positions "
              f"(npz_row={npz_row}, vocab_size={len(vocab)}, T_use={T_use})")

# Build per-token metadata
tokens = []
for _, row in sample.iterrows():
    pos         = int(row['position'])
    gt_token    = str(row['gt_token'])
    gen_token   = str(row['token'])
    unmask_step = int(row['unmask_step'])
    is_corrupt  = bool(row['is_corruptible'])
    region      = str(row['region'])

    tokens.append({
        'pos':            pos,
        'gt':             gt_token,
        'gen':            gen_token,
        'unmask_step':    unmask_step,
        'is_corrupt':     is_corrupt,
        'region':         region,
        'is_leaked_eos':  leaked_eos_pos is not None and pos == leaked_eos_pos,
        'is_gt_eos':      gt_eos_canvas_pos is not None and pos == gt_eos_canvas_pos,
        'preds':          predictions_by_pos.get(pos),  # None if no logits or not corruptible
    })

# ── Serialise to JSON ──────────────────────────────────────────────────────────

tokens_json = json.dumps(tokens)
meta = {
    'sample_idx':     int(sample_idx),
    'num_layers':     int(sample['num_layers'].iloc[0]),
    'T':              T,
    'q_len':          q_len,
    'answer_correct': answer_correct,
}
meta_json       = json.dumps(meta)
gt_json         = json.dumps(gt_string)
gt_answer_json  = json.dumps(gt_answer_str)
gen_answer_json = json.dumps(gen_answer_str)

# ── HTML ───────────────────────────────────────────────────────────────────────

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Denoising Trajectory</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@400;700;800&display=swap');

  :root {{
    --bg:       #0a0a0f;
    --surface:  #13131a;
    --border:   #1e1e2e;
    --text:     #c9d1d9;
    --dim:      #484f58;
    --accent:   #58a6ff;
    --green:    #3fb950;
    --red:      #f85149;
    --mask:     #1e1e2e;
    --tok-h:    1.9rem;
    --tok-pad:  0.25rem 0.45rem;
    --radius:   4px;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    min-height: 100vh;
    padding: 2rem;
  }}

  h1 {{
    font-family: 'Syne', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    color: #fff;
    letter-spacing: -0.02em;
    margin-bottom: 0.3rem;
  }}

  .meta {{
    font-size: 0.75rem;
    color: var(--dim);
    margin-bottom: 2rem;
    letter-spacing: 0.05em;
  }}

  .controls {{
    display: flex;
    align-items: center;
    gap: 1.2rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
  }}

  .btn {{
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    padding: 0.4rem 0.9rem;
    border-radius: var(--radius);
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
  }}
  .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .btn:disabled {{ opacity: 0.3; cursor: default; }}

  .step-label {{
    font-size: 0.8rem;
    color: var(--dim);
    min-width: 7rem;
  }}

  input[type=range] {{
    -webkit-appearance: none;
    width: 260px;
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    outline: none;
  }}
  input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--accent);
    cursor: pointer;
  }}

  .speed-label {{ font-size: 0.75rem; color: var(--dim); }}

  select {{
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    padding: 0.35rem 0.6rem;
    border-radius: var(--radius);
    cursor: pointer;
  }}

  .panel {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1.2rem;
  }}

  .panel-title {{
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    color: var(--dim);
    text-transform: uppercase;
    margin-bottom: 0.8rem;
  }}

  #token-display {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    line-height: 1;
  }}

  .tok {{
    display: inline-flex;
    align-items: center;
    justify-content: center;
    height: var(--tok-h);
    padding: var(--tok-pad);
    border-radius: var(--radius);
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
    transition: background 0.08s, color 0.08s;
    border: 1px solid transparent;
  }}

  .tok-question    {{ background: #1a1f2e; color: #6e7a8a; border-color: #1e2535; }}
  .tok-cot         {{ background: #111827; color: var(--text); border-color: #1e2535; }}
  .tok-masked      {{ background: var(--mask); color: transparent; border-color: #2a2a3e; min-width: 2rem; position: relative; }}
  .tok-masked::after {{ content: ''; position: absolute; inset: 4px; border-radius: 2px; background: #2a2a3e; }}
  .tok-correct     {{ background: #0d2818; color: var(--green); border-color: #1a4a2a; }}
  .tok-wrong       {{ background: #2d0f0f; color: var(--red); border-color: #4a1a1a; }}
  .tok-leaked-eos  {{ background: #2d1f4e; color: #c084fc; border-color: #7c3aed; font-weight: 700; }}
  .tok-gt-eos      {{ background: #4a3a0d; color: #facc15; border-color: #ca8a04; font-weight: 700; }}
  .tok-predicted   {{ background: #1a2438; color: #93c5fd; border-color: #1e3a5f; font-style: italic; opacity: 0.55; }}

  #gt-display {{
    font-size: 0.72rem;
    line-height: 1.9;
    color: #6e7a8a;
    word-break: break-all;
  }}

  .progress-bar-wrap {{
    height: 3px;
    background: var(--border);
    border-radius: 2px;
    margin-bottom: 1.5rem;
    overflow: hidden;
  }}
  #progress-bar {{
    height: 100%;
    width: 0%;
    background: var(--accent);
    border-radius: 2px;
    transition: width 0.1s;
  }}

  .legend {{
    display: flex;
    gap: 1.2rem;
    flex-wrap: wrap;
    margin-bottom: 1.5rem;
  }}
  .legend-item {{
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.7rem;
    color: var(--dim);
  }}
  .legend-swatch {{ width: 12px; height: 12px; border-radius: 2px; }}

  .answer-verdict {{
    font-size: 0.8rem;
    font-weight: 700;
    padding: 0.3rem 0.8rem;
    border-radius: var(--radius);
    margin-left: auto;
  }}
  .verdict-correct {{ background: #0d2818; color: var(--green); border: 1px solid #1a4a2a; }}
  .verdict-wrong   {{ background: #2d0f0f; color: var(--red);   border: 1px solid #4a1a1a; }}
</style>
</head>
<body>

<h1>Denoising Trajectory</h1>
<div class="meta" id="meta-bar"></div>

<div class="legend">
  <div class="legend-item"><div class="legend-swatch" style="background:#1a1f2e;border:1px solid #1e2535"></div> Question</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#111827;border:1px solid #1e2535"></div> CoT / unmasked</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#1e1e2e;border:1px solid #2a2a3e"></div> Masked</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#0d2818;border:1px solid #1a4a2a"></div> Answer correct</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#2d0f0f;border:1px solid #4a1a1a"></div> Answer wrong</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#2d1f4e;border:1px solid #7c3aed"></div> Leaked EoS</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#4a3a0d;border:1px solid #ca8a04"></div> GT EoS position</div>
  <div class="legend-item"><div class="legend-swatch" style="background:#1a2438;border:1px solid #1e3a5f"></div> Model prediction (masked)</div>
</div>

<div class="controls">
  <button class="btn" id="btn-prev">&#8592; Prev</button>
  <button class="btn" id="btn-play">&#9654; Play</button>
  <button class="btn" id="btn-next">Next &#8594;</button>
  <input type="range" id="slider" min="0" max="1" value="0" step="1">
  <span class="step-label" id="step-label">Step 0 / 0</span>
  <span class="speed-label">Speed:</span>
  <select id="speed-select">
    <option value="400">0.5×</option>
    <option value="200" selected>1×</option>
    <option value="100">2×</option>
    <option value="50">4×</option>
    <option value="16">Max</option>
  </select>
  <label style="font-size:0.75rem;color:var(--dim);display:flex;align-items:center;gap:0.4rem">
    <input type="checkbox" id="show-preds" checked> Show predictions
  </label>
  <span class="answer-verdict" id="verdict"></span>
</div>

<div class="progress-bar-wrap"><div id="progress-bar"></div></div>

<div class="panel">
  <div class="panel-title">Generated sequence</div>
  <div id="token-display"></div>
</div>

<div class="panel">
  <div class="panel-title">Ground truth (CoT + answer)</div>
  <div id="gt-display"></div>
</div>

<div class="panel">
  <div class="panel-title">Ground truth answer vs extracted answer</div>
  <div id="answer-compare"></div>
</div>

<script>
const TOKENS     = {tokens_json};
const META       = {meta_json};
const GT         = {gt_json};
const GT_ANSWER  = {gt_answer_json};
const GEN_ANSWER = {gen_answer_json};
const T = META.T;

function getState(step) {{
  const showPreds = document.getElementById('show-preds').checked;
  return TOKENS.map(tok => {{
    const us = tok.unmask_step;
    let cls, text, title = null;
    if (tok.region === 'question') {{
      cls = 'tok-question'; text = tok.gt;
    }} else if (tok.is_leaked_eos) {{
      cls = 'tok-leaked-eos'; text = tok.gen;
    }} else if (us <= step && us >= 1) {{
      // Committed token — uniform "committed" style for both CoT and answer.
      // Per-token red/green coloring removed: it was based on string equality
      // with the GT answer, which is misleading because the real eval allows
      // multiple optimal paths (utils.evaluate_A scores by graph semantics).
      cls = 'tok-cot';
      text = tok.gen;
    }} else {{
      // Position is still masked at this step. If we have a logits prediction
      // for this (pos, step), render it in the predicted style; else leave as
      // plain mask. step ∈ [0, T]; logits are indexed by step ∈ [0, T-1].
      const pred = (showPreds && tok.preds) ? tok.preds[step] : null;
      if (pred) {{
        cls   = 'tok-predicted';
        text  = pred.tok;
        title = `p=${{pred.p}}`;
      }} else {{
        cls = 'tok-masked'; text = '';
      }}
    }}
    // Yellow override at the canonical gt-EoS position so we can see what the
    // model placed there (whether or not it actually committed an EoS).
    if (tok.is_gt_eos) {{
      cls = 'tok-gt-eos';
    }}
    return {{ text, cls, title }};
  }});
}}

const display     = document.getElementById('token-display');
const gtDisplay   = document.getElementById('gt-display');
const slider      = document.getElementById('slider');
const stepLabel   = document.getElementById('step-label');
const progressBar = document.getElementById('progress-bar');
const btnPlay     = document.getElementById('btn-play');
const btnPrev     = document.getElementById('btn-prev');
const btnNext     = document.getElementById('btn-next');
const speedSel    = document.getElementById('speed-select');
const metaBar     = document.getElementById('meta-bar');
const verdict     = document.getElementById('verdict');

metaBar.textContent = `sample ${{META.sample_idx}} · depth ${{META.num_layers}} · ${{TOKENS.length}} tokens · T=${{T}}`;

verdict.textContent = META.answer_correct ? '✓ Correct' : '✗ Wrong';
verdict.className   = 'answer-verdict ' + (META.answer_correct ? 'verdict-correct' : 'verdict-wrong');

slider.max   = T;
slider.value = 0;

gtDisplay.textContent = GT;

document.getElementById('answer-compare').innerHTML =
  `<div style="margin-bottom:0.4rem"><span style="color:var(--dim)">gt &nbsp;:</span> ${{GT_ANSWER}}</div>` +
  `<div><span style="color:var(--dim)">gen:</span> ${{GEN_ANSWER}}</div>`;

const spans = TOKENS.map(() => {{
  const span = document.createElement('span');
  span.className = 'tok';
  display.appendChild(span);
  return span;
}});

function render(step) {{
  const state = getState(step);
  state.forEach((s, i) => {{
    spans[i].className   = `tok ${{s.cls}}`;
    spans[i].textContent = s.text;
    if (s.title) {{ spans[i].title = s.title; }} else {{ spans[i].removeAttribute('title'); }}
  }});
  stepLabel.textContent       = `Step ${{step}} / ${{T}}`;
  slider.value                = step;
  progressBar.style.width     = `${{(step / T) * 100}}%`;
  btnPrev.disabled            = step === 0;
  btnNext.disabled            = step === T;
}}

document.getElementById('show-preds').addEventListener('change', () => render(currentStep));

render(0);

let currentStep = 0;
let playing     = false;
let timer       = null;

function setStep(s) {{
  currentStep = Math.max(0, Math.min(T, s));
  render(currentStep);
}}

function tick() {{
  if (currentStep >= T) {{ stopPlay(); return; }}
  setStep(currentStep + 1);
}}

function startPlay() {{
  playing = true;
  btnPlay.textContent = '⏸ Pause';
  timer = setInterval(tick, parseInt(speedSel.value));
}}

function stopPlay() {{
  playing = false;
  btnPlay.textContent = '▶ Play';
  clearInterval(timer);
  timer = null;
}}

btnPlay.addEventListener('click', () => {{
  if (playing) stopPlay();
  else {{ if (currentStep >= T) setStep(0); startPlay(); }}
}});

btnPrev.addEventListener('click',  () => {{ stopPlay(); setStep(currentStep - 1); }});
btnNext.addEventListener('click',  () => {{ stopPlay(); setStep(currentStep + 1); }});
slider.addEventListener('input',   () => {{ stopPlay(); setStep(parseInt(slider.value)); }});
speedSel.addEventListener('change',() => {{ if (playing) {{ stopPlay(); startPlay(); }} }});

document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight') {{ stopPlay(); setStep(currentStep + 1); }}
  if (e.key === 'ArrowLeft')  {{ stopPlay(); setStep(currentStep - 1); }}
  if (e.key === ' ')          {{ btnPlay.click(); e.preventDefault(); }}
}});
</script>
</body>
</html>
"""

with open(args.output, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"Saved to {args.output}")
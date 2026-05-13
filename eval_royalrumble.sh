#!/bin/bash
#SBATCH --job-name=eval_shift_exp
#SBATCH --output=./logs/eval_shift_exp_%j.out
#SBATCH --error=./logs/eval_shift_exp_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=23:59:59
#SBATCH --partition=boost_usr_prod
#SBATCH --account=IscrC_RwA
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@studbocconi.it

# ── Environment ──────────────────────────────────────────────────────────────
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sguzzenv

# ── Paths (override via env vars if your CINECA layout differs) ─────────────
# Code can stay on $HOME (it's small). Big stuff (data, models, eval outputs)
# goes on $WORK so it doesn't hit the $HOME quota.
DP_ROOT=${DP_ROOT:-$HOME/DP_Diffusion}
MODELS_ROOT=${MODELS_ROOT:-/leonardo_work/IscrC_RwA/abellin1/models}
DATA_ROOT=${DATA_ROOT:-/leonardo_work/IscrC_RwA/abellin1/data}
# All eval outputs (results / trajectories / summary) land under this root in
# subdirs named <ckpt_dir>_<ckpt_file>, e.g. diffusion_efficient_p5_full_v3_best_model/
OUTPUT_ROOT=${OUTPUT_ROOT:-/leonardo_work/IscrC_RwA/abellin1}

cd "$DP_ROOT"
mkdir -p logs

export TOKENIZERS_PARALLELISM=false

CKPT_P5="$MODELS_ROOT/diffusion_efficient_p5_full_v3/best_model.pt"
CKPT_N5="$MODELS_ROOT/diffusion_inefficient_n5_full_v3/best_model.pt"
DATA_P5="$DATA_ROOT/diffusion_efficient_p5_full"
DATA_N5="$DATA_ROOT/diffusion_inefficient_n5_full"

SHIFTS=(-500 -200 -100 -50 -30 -20 -10 -5 -3 -2 -1 0 1 2 3 5 10 20 30 50 100 200 500)

# Per-eval common config
N_PER_LAYER=100      # samples per graph depth (all evaluated, summary metrics computed on all)
N_TRAJECTORIES=10    # how many of those samples get full per-(sample,position) trajectory logged

# ── Launch helper: 4 evals in parallel, one per GPU ──────────────────────────
# A quartet at fixed shift covers {p5,n5} × {topk False, True}.
run_quad() {
    local s=$1

    if   (( s > 0 )); then local s_lbl="p$s"
    elif (( s < 0 )); then local s_lbl="n$((-s))"
    else                   local s_lbl="0"
    fi

    echo ""
    echo "============================================"
    echo "shift=$s   (label suffix: shift${s_lbl})"
    echo "============================================"

    local pids=()
    # Each spec: GPU CKPT DATA TOPK TAG_PREFIX
    for spec in \
        "0 $CKPT_P5 $DATA_P5 False p5_topkFalse" \
        "1 $CKPT_P5 $DATA_P5 True  p5_topkTrue"  \
        "2 $CKPT_N5 $DATA_N5 False n5_topkFalse" \
        "3 $CKPT_N5 $DATA_N5 True  n5_topkTrue"
    do
        read -r gpu ckpt data tk tag <<< "$spec"
        local full_tag="${tag}_shift${s_lbl}"

        CUDA_VISIBLE_DEVICES=$gpu python -u src/dp_planning/evaluate_diffusion.py \
            +checkpoint=$ckpt dataset.data_dir=$data \
            +output_root=$OUTPUT_ROOT \
            diffusion.T=100 +num_gpus=1 \
            +num_samples_per_layer=$N_PER_LAYER +eval_batch_size=128 \
            +leak_attention=True +leak_eos=True +topk=$tk +eos_shift=$s \
            +collect_trajectories=True +traj_num_samples=$N_TRAJECTORIES \
            > "logs/${full_tag}_${SLURM_JOB_ID}.out" \
            2> "logs/${full_tag}_${SLURM_JOB_ID}.err" &
        pids+=($!)
    done

    local fail=0
    for pid in "${pids[@]}"; do
        wait "$pid" || { echo "  WARNING: pid $pid exited non-zero"; fail=1; }
    done
    echo "Done shift=$s (fail=$fail)"
}

# ── Run sweep: 9 quartets × 4 evals = 36 ─────────────────────────────────────
for s in "${SHIFTS[@]}"; do
    run_quad "$s"
done

echo ""
echo "All shift experiments complete."

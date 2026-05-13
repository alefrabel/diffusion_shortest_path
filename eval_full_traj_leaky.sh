#!/bin/bash
#SBATCH --job-name=eval_full_traj_leaky
#SBATCH --output=./logs/eval_full_traj_leaky_%j.out
#SBATCH --error=./logs/eval_full_traj_leaky_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --partition=boost_usr_prod
#SBATCH --account=IscrC_RwA
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@studbocconi.it

# ── Environment ──────────────────────────────────────────────────────────────
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sguzzenv

# ── Paths ────────────────────────────────────────────────────────────────────
DP_ROOT=${DP_ROOT:-$HOME/DP_Diffusion}
MODELS_ROOT=${MODELS_ROOT:-/leonardo_work/IscrC_RwA/abellin1/models}
DATA_ROOT=${DATA_ROOT:-/leonardo_work/IscrC_RwA/abellin1/data}

# Experiment-scoped output root. Eval dirs land at
#   $OUTPUT_ROOT/<model_name>/eval_*_la1_le1/
EXPERIMENT_NAME=full_traj_leaky
OUTPUT_ROOT=${OUTPUT_ROOT:-/leonardo_work/IscrC_RwA/abellin1/$EXPERIMENT_NAME}

cd "$DP_ROOT"
mkdir -p logs

export TOKENIZERS_PARALLELISM=false

# Same leaky checkpoints as royalrumble.
CKPT_P5="$MODELS_ROOT/diffusion_efficient_p5_full_v3/best_model.pt"
CKPT_N5="$MODELS_ROOT/diffusion_inefficient_n5_full_v3/best_model.pt"
DATA_P5="$DATA_ROOT/diffusion_efficient_p5_full"
DATA_N5="$DATA_ROOT/diffusion_inefficient_n5_full"

# 50 samples per depth × ~7 depths = ~350 evaluated samples per cell.
# Trajectory + top-1 logits collected for every evaluated sample (set
# traj_num_samples high so the per-shard cap is the shard size, not the budget).
N_PER_LAYER=50
N_TRAJECTORIES=1000      # > shard size → effectively "log everything"
LOGITS_TOP_N=1           # argmax only

# ── 4 evals in parallel, one per GPU ─────────────────────────────────────────
# {p5, n5} × {topk False, True}, all at shift=0 with the standard leakage
# settings (la=True, le=True), T=100. Trajectory + logits collected.
pids=()
for spec in \
    "0 $CKPT_P5 $DATA_P5 False p5_topkFalse" \
    "1 $CKPT_P5 $DATA_P5 True  p5_topkTrue"  \
    "2 $CKPT_N5 $DATA_N5 False n5_topkFalse" \
    "3 $CKPT_N5 $DATA_N5 True  n5_topkTrue"
do
    read -r gpu ckpt data tk tag <<< "$spec"

    CUDA_VISIBLE_DEVICES=$gpu python -u src/dp_planning/evaluate_diffusion.py \
        +checkpoint=$ckpt dataset.data_dir=$data \
        +output_root=$OUTPUT_ROOT \
        diffusion.T=100 +num_gpus=1 \
        +num_samples_per_layer=$N_PER_LAYER +eval_batch_size=128 \
        +leak_attention=True +leak_eos=True \
        +topk=$tk \
        +collect_trajectories=True +traj_num_samples=$N_TRAJECTORIES \
        +collect_logits=True +logits_top_n=$LOGITS_TOP_N \
        > "logs/${tag}_full_traj_${SLURM_JOB_ID}.out" \
        2> "logs/${tag}_full_traj_${SLURM_JOB_ID}.err" &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || { echo "WARNING: pid $pid exited non-zero"; fail=1; }
done

echo ""
echo "Done (fail=$fail). Outputs under:"
echo "  $OUTPUT_ROOT/diffusion_efficient_p5_full_v3_best_model/eval_best_model_topk{False,True}_la1_le1/"
echo "  $OUTPUT_ROOT/diffusion_inefficient_n5_full_v3_best_model/eval_best_model_topk{False,True}_la1_le1/"

#!/bin/bash
#SBATCH --job-name=eval_topk_sweep
#SBATCH --output=/home/3169373/DP/logs/eval_topk_sweep_%j.out
#SBATCH --error=/home/3169373/DP/logs/eval_topk_sweep_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=2
#SBATCH --time=23:59:59
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --account=3169373
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@studbocconi.it

module load modules/miniconda3
eval "$(conda shell.bash hook)"
conda activate sguzzenv

cd /home/3169373/DP
mkdir -p logs

export TOKENIZERS_PARALLELISM=false

# ── Config ────────────────────────────────────────────────────────────────────
P5_CHECKPOINT=/home/3169373/models/diffusion_efficient_p5_full_v3/best_model.pt
N5_CHECKPOINT=/home/3169373/models/diffusion_inefficient_n5_full_v3/best_model.pt
P5_DATA=/home/3169373/data/diffusion_efficient_p5_full
N5_DATA=/home/3169373/data/diffusion_inefficient_n5_full

T=200
NUM_SAMPLES=300
TRAJ_SAMPLES=50
BATCH_SIZE=64

# Results saved to:
#   /home/3169373/models/diffusion_efficient_p5_full_v3/eval_best_model_topkFalse/
#   /home/3169373/models/diffusion_efficient_p5_full_v3/eval_best_model_topkTrue/
#   /home/3169373/models/diffusion_inefficient_n5_full_v3/eval_best_model_topkFalse/
#   /home/3169373/models/diffusion_inefficient_n5_full_v3/eval_best_model_topkTrue/
# Each contains: results_merged.csv, summary.csv, trajectories.csv

echo "Topk sweep — T=$T, num_samples=$NUM_SAMPLES, traj_samples=$TRAJ_SAMPLES"

run_pair() {
    local TOPK=$1
    local LABEL=$2

    echo ""
    echo "============================================"
    echo "topk=$TOPK  ($LABEL)"
    echo "============================================"

    echo "  [p5 efficient] ..."
    CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/evaluate_diffusion.py \
        +checkpoint=$P5_CHECKPOINT \
        dataset.data_dir=$P5_DATA \
        diffusion.T=$T \
        +num_gpus=1 \
        +num_samples=$NUM_SAMPLES \
        +eval_batch_size=$BATCH_SIZE \
        +topk=$TOPK \
        +collect_trajectories=True \
        +traj_num_samples=$TRAJ_SAMPLES \
        > /home/3169373/DP/logs/eval_p5_${LABEL}_${SLURM_JOB_ID}.out \
        2> /home/3169373/DP/logs/eval_p5_${LABEL}_${SLURM_JOB_ID}.err &
    P5_PID=$!

    echo "  [n5 inefficient] ..."
    CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/evaluate_diffusion.py \
        +checkpoint=$N5_CHECKPOINT \
        dataset.data_dir=$N5_DATA \
        diffusion.T=$T \
        +num_gpus=1 \
        +num_samples=$NUM_SAMPLES \
        +eval_batch_size=$BATCH_SIZE \
        +topk=$TOPK \
        +collect_trajectories=True \
        +traj_num_samples=$TRAJ_SAMPLES \
        > /home/3169373/DP/logs/eval_n5_${LABEL}_${SLURM_JOB_ID}.out \
        2> /home/3169373/DP/logs/eval_n5_${LABEL}_${SLURM_JOB_ID}.err &
    N5_PID=$!

    wait $P5_PID; P5_EXIT=$?
    wait $N5_PID; N5_EXIT=$?

    echo "  p5 exit=$P5_EXIT  n5 exit=$N5_EXIT"
    if [ $P5_EXIT -ne 0 ] || [ $N5_EXIT -ne 0 ]; then
        echo "  WARNING: one or both runs failed for topk=$TOPK"
    fi
}

run_pair False standard
run_pair True  topk

echo ""
echo "All runs done."
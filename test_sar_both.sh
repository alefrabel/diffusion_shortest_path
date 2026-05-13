#!/bin/bash
#SBATCH --job-name=eval_sar_sweep
#SBATCH --output=/home/3169373/DP/logs/eval_sar_sweep_%j.out
#SBATCH --error=/home/3169373/DP/logs/eval_sar_sweep_%j.err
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
N5_CHECKPOINT=/home/3169373/models/diffusion_inefficient_n5_full_v3/checkpoint_ep15.pt
P5_DATA=/home/3169373/data/diffusion_efficient_p5_full
N5_DATA=/home/3169373/data/diffusion_inefficient_n5_full

SAR_RATIOS=(1.0 0.25 0.125 0.08 0.04 0.02)
T=200
NUM_SAMPLES=300
BATCH_SIZE=64
 
echo "SAR sweep — ratios: ${SAR_RATIOS[*]}"
echo "T=$T, num_samples=$NUM_SAMPLES"

# ── Run sweep ─────────────────────────────────────────────────────────────────
for RATIO in "${SAR_RATIOS[@]}"; do
    echo ""
    echo "============================================"
    echo "sar_ratio=$RATIO"
    echo "============================================"

    echo "  [p5 efficient] sar_ratio=$RATIO ..."
    CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/evaluate_diffusion.py \
        +checkpoint=$P5_CHECKPOINT \
        dataset.data_dir=$P5_DATA \
        diffusion.T=$T \
        +num_gpus=1 \
        +num_samples=$NUM_SAMPLES \
        +eval_batch_size=$BATCH_SIZE \
        +sar_ratio=$RATIO \
        > /home/3169373/DP/logs/eval_p5_sar${RATIO}_${SLURM_JOB_ID}.out \
        2> /home/3169373/DP/logs/eval_p5_sar${RATIO}_${SLURM_JOB_ID}.err &
    P5_PID=$!

    echo "  [n5 inefficient] sar_ratio=$RATIO ..."
    CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/evaluate_diffusion.py \
        +checkpoint=$N5_CHECKPOINT \
        dataset.data_dir=$N5_DATA \
        diffusion.T=$T \
        +num_gpus=1 \
        +num_samples=$NUM_SAMPLES \
        +eval_batch_size=$BATCH_SIZE \
        +sar_ratio=$RATIO \
        > /home/3169373/DP/logs/eval_n5_sar${RATIO}_${SLURM_JOB_ID}.out \
        2> /home/3169373/DP/logs/eval_n5_sar${RATIO}_${SLURM_JOB_ID}.err &
    N5_PID=$!

    wait $P5_PID
    P5_EXIT=$?
    wait $N5_PID
    N5_EXIT=$?

    echo "  p5 exit=$P5_EXIT  n5 exit=$N5_EXIT"
    if [ $P5_EXIT -ne 0 ] || [ $N5_EXIT -ne 0 ]; then
        echo "  WARNING: one or both runs failed at sar_ratio=$RATIO"
    fi
done

echo ""
echo "All SAR ratios done."
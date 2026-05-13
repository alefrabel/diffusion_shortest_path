#!/bin/bash
#SBATCH --job-name=eval_both_v3
#SBATCH --output=/home/3169373/DP/logs/eval_both_v3_%j.out
#SBATCH --error=/home/3169373/DP/logs/eval_both_v3_%j.err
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

echo "Starting evaluation of efficient (p5) model on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/evaluate_diffusion.py \
    +checkpoint=/home/3169373/models/diffusion_efficient_p5_full_v3/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    diffusion.T=500 \
    +num_gpus=1 \
    +num_samples=1000 \
    +eval_batch_size=64 \
    > /home/3169373/DP/logs/eval_p5_v3_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/eval_p5_v3_${SLURM_JOB_ID}.err &

P5_PID=$!
echo "efficient (p5) eval PID: $P5_PID"

echo "Starting evaluation of inefficient (n5) model on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/evaluate_diffusion.py \
    +checkpoint=/home/3169373/models/diffusion_inefficient_n5_full_v3/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_inefficient_n5_full \
    diffusion.T=500 \
    +num_gpus=1 \
    +num_samples=1000 \
    +eval_batch_size=64 \
    > /home/3169373/DP/logs/eval_n5_v3_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/eval_n5_v3_${SLURM_JOB_ID}.err &

N5_PID=$!
echo "inefficient (n5) eval PID: $N5_PID"

echo "Waiting for both evaluations to complete..."
wait $P5_PID
P5_EXIT=$?
wait $N5_PID
N5_EXIT=$?

echo "efficient (p5) exit code: $P5_EXIT"
echo "inefficient (n5) exit code: $N5_EXIT"
echo "Done."
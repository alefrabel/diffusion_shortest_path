#!/bin/bash
#SBATCH --job-name=train_decay_ablation
#SBATCH --output=/home/3169373/DP/logs/train_decay_ablation_%j.out
#SBATCH --error=/home/3169373/DP/logs/train_decay_ablation_%j.err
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

echo "Starting efficient (p5) decay=0.9 on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    training.resume_from_checkpoint=/home/3169373/models/diffusion_p5_decay09/best_model.pt \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_p5_decay09 \
    training.num_epochs=45 \
    training.absorbing_geometric_decay=0.9 \
    > /home/3169373/DP/logs/train_p5_decay09_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/train_p5_decay09_${SLURM_JOB_ID}.err &

P1_PID=$!
echo "decay=0.9 PID: $P1_PID"

echo "Starting efficient (p5) decay=1.0 on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    training.resume_from_checkpoint=/home/3169373/models/diffusion_p5_decay10/best_model.pt \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_p5_decay10 \
    training.num_epochs=45 \
    training.absorbing_geometric_decay=1.0 \
    > /home/3169373/DP/logs/train_p5_decay10_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/train_p5_decay10_${SLURM_JOB_ID}.err &

P2_PID=$!
echo "decay=1.0 PID: $P2_PID"

echo "Waiting for both runs to complete..."
wait $P1_PID; P1_EXIT=$?
wait $P2_PID; P2_EXIT=$?

echo "decay=0.9 exit code: $P1_EXIT"
echo "decay=1.0 exit code: $P2_EXIT"
echo "Done."
#!/bin/bash
#SBATCH --job-name=collect_traj
#SBATCH --output=/home/3169373/DP/logs/collect_traj_%j.out
#SBATCH --error=/home/3169373/DP/logs/collect_traj_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=24:00:00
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

echo "Collecting denoising trajectories for efficient (p5) model..."
python -u src/dp_planning/collect_denoising_trajectory.py \
    +checkpoint=/home/3169373/models/diffusion_efficient_p5_full_v3/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    diffusion.T=150 \
    +num_samples=20 \
    +alpha=0.0 \
    +topk=5 \
    +output_path=/home/3169373/DP/trajectories_p5.csv

echo "Collecting denoising trajectories for inefficient (n5) model..."
python -u src/dp_planning/collect_denoising_trajectory.py \
    +checkpoint=/home/3169373/models/diffusion_inefficient_n5_full_v3/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_inefficient_n5_full \
    diffusion.T=150 \
    +num_samples=20 \
    +alpha=0.0 \
    +topk=5 \
    +output_path=/home/3169373/DP/trajectories_n5.csv

echo "Done. Files saved to:"
echo "  /home/3169373/DP/trajectories_p5.csv"
echo "  /home/3169373/DP/trajectories_n5.csv"
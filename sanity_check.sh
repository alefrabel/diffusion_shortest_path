#!/bin/bash
#SBATCH --job-name=train_dpm_p5
#SBATCH --output=/home/3169373/DP/logs/test_dpm_p5_%j.out
#SBATCH --error=/home/3169373/DP/logs/test_dpm_p5_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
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

echo "Starting inference..."

python -u src/dp_planning/test_diffusion_generation.py \
    +checkpoint=/home/3169373/models/diffusion_p5_decay09/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    diffusion.T=150 \

echo "Done."
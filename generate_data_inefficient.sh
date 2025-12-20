#!/bin/bash	
#SBATCH --job-name=data_gen_dpm
#SBATCH --output=logs/data_gen_%j.out
#SBATCH --error=logs/data_gen_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=ai
#SBATCH --account=3169373
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@unibocconi.it

# Go to project root (change this to your actual path)
cd /home/3169373/DP # esempio, metti la tua cartella reale

module load modules/miniconda3
eval "$(conda shell.bash hook)"
conda activate sguzzenv

mkdir -p data
mkdir -p results

echo "Starting 128M token dataset generation (eta=-5)..."

python src/dp_planning/generate_dataset.py \
    dataset.cot_generation.efficiency=-5 \
    dataset.data_dir=data/diffusion_inefficient_n5_full \
    training.tokens_per_epoch=134217728 \
    experiment_name=diffusion_inefficient_n5_full

echo "Data generation job finished."

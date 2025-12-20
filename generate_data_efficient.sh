#!/bin/bash
#SBATCH --job-name=data_gen_dpm_eff
#SBATCH --output=logs/data_gen_eff_%j.out
#SBATCH --error=logs/data_gen_eff_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --partition=ai
#SBATCH --account=3169373
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@unibocconi.it

# Vai alla cartella del progetto
cd /home/3169373/DP

# Setup conda secondo il manuale Bocconi HPC
module load modules/miniconda3
eval "$(conda shell.bash hook)"
conda activate sguzzenv

# Crea cartelle se non esistono
mkdir -p data
mkdir -p results

echo "Starting 128M token dataset generation (EFFICIENT, eta=+5)..."

python -u src/dp_planning/generate_dataset.py dataset.cot_generation.efficiency=5 dataset.data_dir=data/diffusion_efficient_p5_full training.tokens_per_epoch=134217728 experiment_name=diffusion_efficient_p5_full

echo "Efficient data generation finished."


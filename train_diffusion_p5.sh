#!/bin/bash
#SBATCH --job-name=train_dpm_p5
#SBATCH --output=logs/train_dpm_p5_%j.out
#SBATCH --error=logs/train_dpm_p5_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2           # 2 CPU cores for the main thread/dataloading
#SBATCH --mem=32G                   # 32 GB RAM
#SBATCH --gpus=1                    # 1 x RTX 2080 Ti
#SBATCH --time=20:00:00             
#SBATCH --partition=ai
#SBATCH --account=3169373

# --- Email Notification ---
#SBATCH --mail-type=END,FAIL    
#SBATCH --mail-user=3169373@studbocconi.it 

# --- Setup Environment ---
module load modules/miniconda3 
eval "$(conda shell.bash hook)"
conda activate sguzzenv

# Navigate to project folder
cd /home/3169373/DP
mkdir -p logs
mkdir -p results

# --- Run Diffusion Training (EFFICIENT / p5) ---
echo "Starting Diffusion Model training (Efficient p5, Full Dataset)..."

# Note: dataset.data_dir now points to the 'p5' folder created by your data generation script
python src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=data/diffusion_efficient_p5_full \
    experiment_name=diffusion_efficient_p5_full \
    training.num_epochs=30

echo "Training job finished."
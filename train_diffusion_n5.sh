#!/bin/bash
#SBATCH --job-name=train_dpm_n5
#SBATCH --output=logs/train_dpm_n5_%j.out
#SBATCH --error=logs/train_dpm_n5_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2           # 8 CPU cores per DataLoaders
#SBATCH --mem=32G                   # 32 GB RAM disponibile
#SBATCH --gpus=1                    # Richiesta 1 x RTX 2080 Ti
#SBATCH --time=20:00:00             # LIMITE TEMPO CORRETTO: 20 ore
#SBATCH --partition=ai              # Partizione corretta
#SBATCH --account=3169373

# --- Email Notification Configuration ---
#SBATCH --mail-type=END,FAIL    
#SBATCH --mail-user=3169373@studbocconi.it 

# --- Setup Environment (HPC RECOMMENDED METHOD) ---
module load modules/miniconda3 
eval "$(conda shell.bash hook)"
conda activate sguzzenv

# Torna alla cartella del progetto per i percorsi relativi
cd /home/3169373/DP
mkdir -p logs
mkdir -p results

# --- Run Diffusion Training ---
echo "Starting Diffusion Model training (RTX 2080 Ti, eta=-5, max_length=2048)..."

# CORREZIONI APPLICATE:
# 1. Attivazione Conda e CD
# 2. Sintassi Hydra corretta: 'training.num_epochs' al posto di 'cfg.training.'
# 3. max_length 2048 (configurato in default.yaml per evitare OOM su 11GB VRAM)
python src/dp_planning/train_discrete_diffusion.py     dataset.data_dir=data/diffusion_inefficient_n5_full     experiment_name=diffusion_inefficient_n5_full     training.num_epochs=30

echo "Training job finished."

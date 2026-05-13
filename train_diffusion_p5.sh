#!/bin/bash
#SBATCH --job-name=train_dpm_p5
#SBATCH --output=/home/3169373/DP/logs/train_dpm_p5_%j.out
#SBATCH --error=/home/3169373/DP/logs/train_dpm_p5_%j.err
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

echo "Starting Diffusion Model training..."

python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_efficient_p5_full_v3 \
    training.resume_from_checkpoint=/home/3169373/models/diffusion_efficient_p5_full_v3/checkpoint_ep26.pt \
    training.num_epochs=30 \
    training.max_length=1300

echo "Done."
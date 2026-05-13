#!/bin/bash
#SBATCH --job-name=eval_dpm_n5
#SBATCH --output=/home/3169373/DP/logs/eval_%j.out
#SBATCH --error=/home/3169373/DP/logs/eval_%j.err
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

echo "Starting Diffusion Model evaluation..."

python -u src/dp_planning/evaluate_diffusion.py \
    +checkpoint=/home/3169373/models/diffusion_p5_decay10/best_model.pt \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    diffusion.T=200 \
    +num_gpus=1 \
    +num_samples=100 \
    +eval_batch_size=10 \
    +topk=True \
    +collect_trajectories=True \
    +traj_num_samples=10              

echo "Done."
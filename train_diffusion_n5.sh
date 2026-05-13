#!/bin/bash
#SBATCH --job-name=train_dpm_n5_v3
#SBATCH --output=/home/3169373/DP/logs/train_dpm_n5_v3_%j.out
#SBATCH --error=/home/3169373/DP/logs/train_dpm_n5_v3_%j.err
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

# ── GPU diagnostics ───────────────────────────────────────────────────────────
echo "=== GPU DIAGNOSTICS ==="
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
nvidia-smi
python -c "
import torch
print('torch.cuda.is_available():', torch.cuda.is_available())
print('torch.cuda.device_count():', torch.cuda.device_count())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GB')
"
echo "========================"

export TOKENIZERS_PARALLELISM=false

echo "Starting Diffusion Model training"

python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_inefficient_n5_full \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_inefficient_n5_full_v3 \
    training.num_epochs=20 \

echo "Done."
#!/bin/bash
#SBATCH --job-name=train_both_v3
#SBATCH --output=/home/3169373/DP/logs/train_both_v3_%j.out
#SBATCH --error=/home/3169373/DP/logs/train_both_v3_%j.err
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

echo "Starting efficient (p5) training on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_efficient_p5_full \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_efficient_p5_nocot \
    > /home/3169373/DP/logs/train_p5_v3_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/train_p5_v3_${SLURM_JOB_ID}.err &

P5_PID=$!
echo "efficient (p5) PID: $P5_PID"

echo "Starting inefficient (n5) training on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/train_discrete_diffusion.py \
    dataset.data_dir=/home/3169373/data/diffusion_inefficient_n5_full \
    results_dir=/home/3169373/models \
    experiment_name=diffusion_inefficient_n5_nocot \
    > /home/3169373/DP/logs/train_n5_v3_${SLURM_JOB_ID}.out \
    2> /home/3169373/DP/logs/train_n5_v3_${SLURM_JOB_ID}.err &

N5_PID=$!
echo "inefficient (n5) PID: $N5_PID"

echo "Waiting for both training runs to complete..."
wait $P5_PID
P5_EXIT=$?
wait $N5_PID
N5_EXIT=$?

echo "efficient (p5) exit code: $P5_EXIT"
echo "inefficient (n5) exit code: $N5_EXIT"
echo "Done."
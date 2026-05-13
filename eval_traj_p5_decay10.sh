#!/bin/bash
#SBATCH --job-name=eval_traj_p5_decay10
#SBATCH --output=./logs/eval_traj_p5_decay10_%j.out
#SBATCH --error=./logs/eval_traj_p5_decay10_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --time=01:00:00
#SBATCH --partition=boost_usr_prod
#SBATCH --account=IscrC_RwA
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=3169373@studbocconi.it

# ── Environment ──────────────────────────────────────────────────────────────
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate sguzzenv

# ── Paths ────────────────────────────────────────────────────────────────────
DP_ROOT=${DP_ROOT:-$HOME/DP_Diffusion}
MODELS_ROOT=${MODELS_ROOT:-/leonardo_work/IscrC_RwA/abellin1/models}
DATA_ROOT=${DATA_ROOT:-/leonardo_work/IscrC_RwA/abellin1/data}
OUTPUT_ROOT=${OUTPUT_ROOT:-/leonardo_work/IscrC_RwA/abellin1}

cd "$DP_ROOT"
mkdir -p logs

export TOKENIZERS_PARALLELISM=false

# Properly-trained (no canvas leakage at training) model — analysing the
# trajectories on the test set, no leak_attention / leak_eos at eval.
CKPT="$MODELS_ROOT/diffusion_p5_decay10/best_model.pt"
DATA="$DATA_ROOT/diffusion_efficient_p5_full"

# Small budget — this is a diagnostic run. We log full trajectories for
# `traj_num_samples` of `num_samples_per_layer × #depths` evaluated samples.
N_PER_LAYER=1
N_TRAJECTORIES=10

# Canvas size override. The model was trained at 4096; reducing here at eval
# time is safe (Phi3/RoPE extrapolates within trained range). Use this knob
# to study how the EoS-pad tail length affects topk demasking quality.
CANVAS_SIZE=${CANVAS_SIZE:-1024}

# Run topk=False and topk=True in parallel on the two GPUs.
CUDA_VISIBLE_DEVICES=0 python -u src/dp_planning/evaluate_diffusion.py \
    +checkpoint=$CKPT dataset.data_dir=$DATA \
    +output_root=$OUTPUT_ROOT \
    training.max_length=$CANVAS_SIZE \
    diffusion.T=1024 +num_gpus=1 \
    +num_samples_per_layer=$N_PER_LAYER +eval_batch_size=128 \
    +topk=False \
    +collect_trajectories=True +traj_num_samples=$N_TRAJECTORIES \
    > "logs/p5_decay10_topkFalse_${SLURM_JOB_ID}.out" \
    2> "logs/p5_decay10_topkFalse_${SLURM_JOB_ID}.err" &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python -u src/dp_planning/evaluate_diffusion.py \
    +checkpoint=$CKPT dataset.data_dir=$DATA \
    +output_root=$OUTPUT_ROOT \
    training.max_length=$CANVAS_SIZE \
    diffusion.T=1024 +num_gpus=1 \
    +num_samples_per_layer=$N_PER_LAYER +eval_batch_size=128 \
    +topk=True \
    +collect_trajectories=True +traj_num_samples=$N_TRAJECTORIES \
    > "logs/p5_decay10_topkTrue_${SLURM_JOB_ID}.out" \
    2> "logs/p5_decay10_topkTrue_${SLURM_JOB_ID}.err" &
PID1=$!

wait $PID0 || echo "WARNING: topk=False (pid $PID0) exited non-zero"
wait $PID1 || echo "WARNING: topk=True  (pid $PID1) exited non-zero"

echo "Done. Trajectories at:"
echo "  $OUTPUT_ROOT/diffusion_p5_decay10_best_model/eval_best_model_topkFalse_la0_le0/trajectories.csv"
echo "  $OUTPUT_ROOT/diffusion_p5_decay10_best_model/eval_best_model_topkTrue_la0_le0/trajectories.csv"

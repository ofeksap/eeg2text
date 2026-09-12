#!/bin/bash
#SBATCH --job-name=eeg2text-s4-train
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00


set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

# Keep matplotlib / Hugging Face caches off the quota-limited home directory.
export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
# Flush Python prints immediately so the log file updates live.
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$PROJECT_ROOT/checkpoints/stage_4"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

cd "$PROJECT_ROOT/scripts"

python train.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --cache-dir ../datasets/cache_word_locked \
    --eegnet \
    --eegnet-init ../checkpoints/eegnet_probe/best.pt \
    --freeze-eegnet \
    --per-trial-norm \
    --eegnet-subject-zscore \
    --split within_subject \
    --val-fraction 0.15 --test-fraction 0.1 \
    --batch-size 8 \
    --grad-accum-steps 4 \
    --lr 1e-4 --weight-decay 0.05 \
    --epochs 30 \
    --split-seed 42 \
    --checkpoint-dir ../checkpoints/stage_4

echo "Finished: $(date)"

#!/bin/bash
#SBATCH --job-name=eeg2text-eegnet-combined
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/eegnet_probe_combined" \
    "$PROJECT_ROOT/reports/eegnet_probe_combined"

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

# Shared EEGNet on ZuCo 1.0 + 2.0. Writes ONLY:
#   checkpoints/eegnet_probe_combined/
#   reports/eegnet_probe_combined/
#   reports/probe_eegnet_combined.json
# Does not touch eegnet_probe, eegnet_probe_zuco1, or either word-locked cache.

python train_eegnet_probe_combined.py \
    --cache-zuco1 ../datasets/cache_word_locked_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked \
    --checkpoint-dir ../checkpoints/eegnet_probe_combined \
    --plot-dir ../reports/eegnet_probe_combined \
    --output-json ../reports/probe_eegnet_combined.json \
    --epochs 15 \
    --n-sentences 16 \
    --n-views 2 \
    --embed-dim 128 \
    --group-size-zuco1 6 \
    --group-size-zuco2 9

echo "Finished: $(date)"

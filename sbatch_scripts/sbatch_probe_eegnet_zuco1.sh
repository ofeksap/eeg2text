#!/bin/bash
#SBATCH --job-name=eeg2text-eegnet-zuco1-probe
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/eegnet_probe_zuco1" \
    "$PROJECT_ROOT/reports/eegnet_probe_zuco1"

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

# Trains a new EEG–EEG probe and writes checkpoints/eegnet_probe_zuco1/best.pt.
# To probe a CLIP BrainRetrievalModel without training, use sbatch_probe_stage6.sh
# (or pass --checkpoint PATH --skip-train with a throwaway --checkpoint-dir).

python train_eegnet_probe.py \
    --cache-dir ../datasets/cache_word_locked_zuco1 \
    --checkpoint-dir ../checkpoints/eegnet_probe_zuco1 \
    --plot-dir ../reports/eegnet_probe_zuco1 \
    --output-json ../reports/probe_eegnet_zuco1.json \
    --epochs 15 \
    --n-sentences 16 \
    --n-views 2 \
    --embed-dim 128

echo "Finished: $(date)"

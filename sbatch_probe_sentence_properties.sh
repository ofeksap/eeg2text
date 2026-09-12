#!/bin/bash
#SBATCH --job-name=eeg2text-prop-probe
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$PROJECT_ROOT/reports"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "Checkpoint:  $EEGNET_INIT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: EEGNet probe checkpoint not found: $EEGNET_INIT" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

python probe_sentence_properties.py \
    --cache-dir ../datasets/cache_word_locked \
    --mat-dir ../datasets/zuco2/nr_mats \
    --eegnet-init "$EEGNET_INIT" \
    --output-json ../reports/probe_sentence_properties.json \
    --split within_subject \
    --val-fraction 0.15 \
    --test-fraction 0.1 \
    --split-seed 42 \
    --encode-batch-size 8

echo "Finished: $(date)"

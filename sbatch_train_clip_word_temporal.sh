#!/bin/bash
#SBATCH --job-name=eeg2text-clip-word-temporal
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/clip_word_temporal" \
    "$PROJECT_ROOT/reports/clip_word_temporal"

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

CACHE1="$PROJECT_ROOT/datasets/cache_word_locked_firstpass_zuco1"
CACHE2="$PROJECT_ROOT/datasets/cache_word_locked_firstpass"
if [[ ! -d "$CACHE1" || -z "$(ls -A "$CACHE1" 2>/dev/null || true)" ]]; then
  echo "ERROR: first-pass ZuCo 1.0 cache missing: $CACHE1" >&2
  echo "Submit sbatch_preprocess_first_pass_zuco1.sh first." >&2
  exit 1
fi
if [[ ! -d "$CACHE2" || -z "$(ls -A "$CACHE2" 2>/dev/null || true)" ]]; then
  echo "ERROR: first-pass ZuCo 2.0 cache missing: $CACHE2" >&2
  echo "Submit sbatch_preprocess_first_pass_zuco2.sh first." >&2
  exit 1
fi

EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe_combined/best.pt"
if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: combined EEGNet probe not found: $EEGNET_INIT" >&2
  echo "Submit sbatch_probe_eegnet_combined.sh first." >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# Frozen EEGNet from the combined 1.0+2.0 probe. Word-level CLIP vs frozen
# contextual BERT-L12 word embeddings. Writes ONLY:
#   checkpoints/clip_word_temporal/
#   reports/clip_word_temporal/
#   reports/clip_word_temporal.json
# Does not touch first-landing caches or dual-head / mix-KL checkpoints.

python train_clip_word_temporal.py \
    --cache-zuco1 ../datasets/cache_word_locked_firstpass_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked_firstpass \
    --eegnet-init "$EEGNET_INIT" \
    --checkpoint-dir ../checkpoints/clip_word_temporal \
    --plot-dir ../reports/clip_word_temporal \
    --output-json ../reports/clip_word_temporal.json \
    --epochs 15 \
    --n-texts 16 \
    --n-views 2 \
    --lr 1e-4 \
    --weight-decay 0.05 \
    --d-model 256

echo "Finished: $(date)"

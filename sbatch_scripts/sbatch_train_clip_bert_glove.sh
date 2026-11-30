#!/bin/bash
#SBATCH --job-name=eeg2text-clip-bert-glove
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
    "$PROJECT_ROOT/checkpoints/clip_bert_glove_combined" \
    "$PROJECT_ROOT/reports/clip_bert_glove_combined"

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

EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe_combined/best.pt"
if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: combined EEGNet probe not found: $EEGNET_INIT" >&2
  echo "Submit sbatch_probe_eegnet_combined.sh first." >&2
  exit 1
fi

# Frozen EEGNet from the combined 1.0+2.0 probe. Two CLIP heads vs frozen
# BERT-L12 (768) and GloVe (300). Writes ONLY:
#   checkpoints/clip_bert_glove_combined/
#   reports/clip_bert_glove_combined/
#   reports/clip_bert_glove_combined.json
# Does not touch stage_4–8, eegnet_probe*, or either word-locked cache.

python train_clip_bert_glove.py \
    --cache-zuco1 ../datasets/cache_word_locked_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked \
    --eegnet-init "$EEGNET_INIT" \
    --checkpoint-dir ../checkpoints/clip_bert_glove_combined \
    --plot-dir ../reports/clip_bert_glove_combined \
    --output-json ../reports/clip_bert_glove_combined.json \
    --epochs 15 \
    --n-texts 16 \
    --n-views 2 \
    --lambda-glove 0.5 \
    --lr 1e-4 \
    --weight-decay 0.05 \
    --mlp-hidden-dim 256

echo "Finished: $(date)"

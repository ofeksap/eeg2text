#!/bin/bash
#SBATCH --job-name=eeg2text-clip-local-mixkl
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CLIP_INIT="$PROJECT_ROOT/checkpoints/clip_bert_glove_combined/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/clip_bert_local_mixkl" \
    "$PROJECT_ROOT/reports/clip_bert_local_mixkl"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "CLIP init:   $CLIP_INIT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$CLIP_INIT" ]]; then
  echo "ERROR: CLIP init checkpoint not found: $CLIP_INIT" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# Length-matched local mix-KL + global mix-KL on frozen EEGNet CLIP BERT.
# Warm-start BERT head from clip_bert_glove_combined; reset τ_E to 0.07.
# Writes ONLY:
#   checkpoints/clip_bert_local_mixkl/
#   reports/clip_bert_local_mixkl/
#   reports/clip_bert_local_mixkl.json
# Does not touch clip_bert_glove_combined, probe dirs, or either cache.

python train_clip_local_mixkl.py \
    --cache-zuco1 ../datasets/cache_word_locked_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked \
    --clip-init "$CLIP_INIT" \
    --checkpoint-dir ../checkpoints/clip_bert_local_mixkl \
    --plot-dir ../reports/clip_bert_local_mixkl \
    --output-json ../reports/clip_bert_local_mixkl.json \
    --epochs 15 \
    --alpha 0.2 \
    --alpha-global 0.25 \
    --beta 0.25 \
    --tau-t 0.05 \
    --tau-t-global 0.05 \
    --tau-e-init 0.07 \
    --n-h 12 \
    --n-r 4 \
    --n-texts 16 \
    --n-views 2 \
    --n-swap 5 \
    --lr 1e-4 \
    --weight-decay 0.05

echo "Finished: $(date)"

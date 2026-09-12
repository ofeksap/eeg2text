#!/bin/bash
#SBATCH --job-name=eeg2text-s7c-lemma
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=6:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CACHE_DIR="$PROJECT_ROOT/datasets/cache_word_locked"
VOCAB_JSON="$PROJECT_ROOT/reports/lemma_vocab.json"
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/stage_7c"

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

if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: EEGNet probe checkpoint not found: $EEGNET_INIT" >&2
  exit 1
fi
if [[ ! -f "$VOCAB_JSON" ]]; then
  echo "ERROR: missing $VOCAB_JSON — run sbatch_train_lemma_probe.sh first." >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

echo ""
echo "===== Unfrozen EEGNet + lemma CE + occurrence EEG–EEG (held-out subjects) ====="
echo "L = L_lemma-CE + λ L_EEG-EEG"
echo "EEG–EEG positives: same (sentence, word position), different subject"
python train_lemma_probe.py \
    --cache-dir "$CACHE_DIR" \
    --vocab-json "$VOCAB_JSON" \
    --eegnet-init "$EEGNET_INIT" \
    --head linear \
    --unfreeze-eegnet \
    --eeg-eeg-weight 1.0 \
    --n-slots 16 \
    --n-views 4 \
    --eegnet-lr 1e-5 \
    --checkpoint-dir ../checkpoints/stage_7c \
    --output-json ../reports/probe_lemma_stage7c.json \
    --epochs 30 \
    --batch-size 256 \
    --lr 1e-3 \
    --weight-decay 0.01 \
    --split held_out_subjects \
    --val-fraction 0.15 \
    --test-fraction 0.1 \
    --split-seed 42

echo "Finished: $(date)"

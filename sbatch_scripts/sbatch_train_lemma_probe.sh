#!/bin/bash
#SBATCH --job-name=eeg2text-s7b-lemma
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
    "$PROJECT_ROOT/checkpoints/stage_7_subjects"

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

cd "$PROJECT_ROOT/scripts"

echo ""
echo "===== 1/3: Attach ZuCo word_texts (skip files that already have them) ====="
python attach_word_texts.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --cache-dir "$CACHE_DIR"

echo ""
echo "===== 2/3: Train-only V=50 lemma vocab (unique sentences, then subjects) ====="
python lemma_vocab.py \
    --cache-dir "$CACHE_DIR" \
    --output-json "$VOCAB_JSON" \
    --target-v 50 \
    --min-sentence-floor 2 \
    --split held_out_subjects \
    --val-fraction 0.15 \
    --test-fraction 0.1 \
    --split-seed 42

echo ""
echo "===== 3/3: Frozen EEGNet + Linear(128, V) CE (held-out subjects) ====="
python train_lemma_probe.py \
    --cache-dir "$CACHE_DIR" \
    --vocab-json "$VOCAB_JSON" \
    --eegnet-init "$EEGNET_INIT" \
    --head linear \
    --checkpoint-dir ../checkpoints/stage_7b \
    --output-json ../reports/probe_lemma_stage7b.json \
    --epochs 30 \
    --batch-size 256 \
    --lr 1e-3 \
    --weight-decay 0.01 \
    --split held_out_subjects \
    --val-fraction 0.15 \
    --test-fraction 0.1 \
    --split-seed 42

echo "Finished: $(date)"

#!/bin/bash
#SBATCH --job-name=eeg2text-wt-mrrsa
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT/best.pt"
ZERO_CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT_posonly/best.pt"
FASTTEXT_MODEL="$PROJECT_ROOT/models/fasttext/cc.en.300.bin"
REPORT_DIR="$PROJECT_ROOT/reports/clip_word_temporal_cond_tT/mrrsa_fasttext"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$REPORT_DIR"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

if [[ ! -f "$FASTTEXT_MODEL" ]]; then
  bash "$PROJECT_ROOT/scripts/download_fasttext_cc_en.sh"
fi

for path in "$CHECKPOINT" "$ZERO_CHECKPOINT" "$FASTTEXT_MODEL"; do
  if [[ ! -f "$path" ]]; then
    echo "ERROR: checkpoint not found: $path" >&2
    exit 1
  fi
done

cd "$PROJECT_ROOT/scripts"

# Eval-only held-out word-level mrRSA. Does not modify model checkpoints.
python evaluate_word_temporal_mrrsa.py \
    --cache-zuco1 ../datasets/cache_word_locked_firstpass_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked_firstpass \
    --checkpoint "$CHECKPOINT" \
    --zero-checkpoint "$ZERO_CHECKPOINT" \
    --semantic-space fasttext \
    --fasttext-model "$FASTTEXT_MODEL" \
    --report-dir "$REPORT_DIR" \
    --n-swap 5 \
    --n-bootstrap 1000 \
    --n-permutations 1000 \
    --n-folds 5

echo "Finished: $(date)"

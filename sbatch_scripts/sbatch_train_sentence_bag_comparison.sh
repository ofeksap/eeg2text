#!/bin/bash
#SBATCH --job-name=eeg2text-sentence-bag
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
TOKEN_CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT/best.pt"
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/sentence_bag_comparison"
REPORT_DIR="$PROJECT_ROOT/reports/sentence_bag_comparison"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$CHECKPOINT_DIR" "$REPORT_DIR"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

if [[ ! -f "$TOKEN_CHECKPOINT" ]]; then
    echo "ERROR: EEG-token checkpoint not found: $TOKEN_CHECKPOINT" >&2
    exit 1
fi

cd "$PROJECT_ROOT/scripts"

python train_sentence_bag_comparison.py \
    --cache-zuco1 ../datasets/cache_word_locked_firstpass_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked_firstpass \
    --eeg-token-checkpoint "$TOKEN_CHECKPOINT" \
    --checkpoint-dir "$CHECKPOINT_DIR" \
    --report-dir "$REPORT_DIR" \
    --epochs 50 \
    --patience 10 \
    --bootstrap-n 2000

echo "Finished: $(date)"

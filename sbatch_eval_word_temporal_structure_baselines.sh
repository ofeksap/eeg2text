#!/bin/bash
#SBATCH --job-name=eeg2text-wt-structure-baselines
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT_posonly/best.pt"
OUTPUT="$PROJECT_ROOT/reports/clip_word_temporal_cond_tT_posonly/structure_baselines.json"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/reports/clip_word_temporal_cond_tT_posonly"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: zero-EEG checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# Eval-only: pre-MLP within-(t,T) spread, train-only BERT prototypes,
# and recording-weighted versus unique-text-macro same-(t,T) retrieval.
python evaluate_word_temporal_structure_baselines.py \
    --cache-zuco1 ../datasets/cache_word_locked_firstpass_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked_firstpass \
    --checkpoint "$CHECKPOINT" \
    --output-json "$OUTPUT" \
    --bootstrap-n 2000

echo "Finished: $(date)"

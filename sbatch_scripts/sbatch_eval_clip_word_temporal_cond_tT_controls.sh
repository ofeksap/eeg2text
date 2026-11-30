#!/bin/bash
#SBATCH --job-name=eeg2text-clip-wt-cond-tT-controls
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/reports/clip_word_temporal_cond_tT"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "Checkpoint:  $CHECKPOINT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi

CACHE1="$PROJECT_ROOT/datasets/cache_word_locked_firstpass_zuco1"
CACHE2="$PROJECT_ROOT/datasets/cache_word_locked_firstpass"
if [[ ! -d "$CACHE1" || -z "$(ls -A "$CACHE1" 2>/dev/null || true)" ]]; then
  echo "ERROR: first-pass ZuCo 1.0 cache missing: $CACHE1" >&2
  exit 1
fi
if [[ ! -d "$CACHE2" || -z "$(ls -A "$CACHE2" 2>/dev/null || true)" ]]; then
  echo "ERROR: first-pass ZuCo 2.0 cache missing: $CACHE2" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# Eval-only controls on cond_tT 858384. Writes ONLY:
#   reports/clip_word_temporal_cond_tT/eval_controls.json
# Does not touch best.pt or clip_word_temporal_cond_tT.json.
# Swap donors match textual T (same-(t,T) retrieval).

python evaluate_clip_word_temporal_controls.py \
    --cache-zuco1 ../datasets/cache_word_locked_firstpass_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked_firstpass \
    --checkpoint "$CHECKPOINT" \
    --output-json ../reports/clip_word_temporal_cond_tT/eval_controls.json \
    --swap-length sentence \
    --primary-metric same_tt \
    --baseline-same-tt 0.4172 \
    --n-swap 5

echo "Finished: $(date)"

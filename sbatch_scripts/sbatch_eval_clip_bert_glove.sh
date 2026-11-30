#!/bin/bash
#SBATCH --job-name=eeg2text-clip-bert-glove-eval
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/clip_bert_glove_combined/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/reports/clip_bert_glove_combined"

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

cd "$PROJECT_ROOT/scripts"

# Stage-6-style controls on clip_bert_glove_combined. Writes ONLY
# reports/clip_bert_glove_combined/eval_controls.json.
# Does not touch best.pt, probe dirs, or either word-locked cache.

python evaluate_clip_bert_glove.py \
    --cache-zuco1 ../datasets/cache_word_locked_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked \
    --checkpoint "$CHECKPOINT" \
    --output-json ../reports/clip_bert_glove_combined/eval_controls.json \
    --gaussian-noise 0.1 \
    --n-permutations 5000 \
    --pool-sizes 10,50,100

echo "Finished: $(date)"

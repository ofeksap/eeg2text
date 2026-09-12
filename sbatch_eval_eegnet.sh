#!/bin/bash
#SBATCH --job-name=eeg2text-s4-eval
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/stage_4/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs"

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
nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint not found: $CHECKPOINT" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

COMMON_ARGS=(
  --mat-dir ../datasets/zuco2/nr_mats
  --cache-dir ../datasets/cache_word_locked
  --raw
  --no-subject-zscore
  --checkpoint "$CHECKPOINT"
  --split within_subject
  --val-fraction 0.15
  --test-fraction 0.1
  --split-seed 42
  --candidate-scope all_subjects
  --eval-all
  --pool-sizes 10,50,100,full
)

echo ""
echo "===== 1/6: Normal evaluation (all test recordings, no dedupe) ====="
python evaluate.py "${COMMON_ARGS[@]}"

echo ""
echo "===== 2/6: Temporal-shuffle control (no dedupe) ====="
python evaluate.py "${COMMON_ARGS[@]}" --temporal-shuffle

echo ""
echo "===== 3/6: Mean-pool subjects per sentence ====="
python evaluate.py "${COMMON_ARGS[@]}" --pool-subjects mean

echo ""
echo "===== 4/6: Mean-pool + temporal-shuffle ====="
python evaluate.py "${COMMON_ARGS[@]}" --pool-subjects mean --temporal-shuffle

echo ""
echo "===== 5/6: Unique-text gallery (all EEG queries, unique sentence texts) ====="
python evaluate.py "${COMMON_ARGS[@]}" --unique-text-gallery

echo ""
echo "===== 6/6: Unique-text gallery + temporal-shuffle ====="
python evaluate.py "${COMMON_ARGS[@]}" --unique-text-gallery --temporal-shuffle

echo "Finished: $(date)"

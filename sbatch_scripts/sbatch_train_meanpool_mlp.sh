#!/bin/bash
#SBATCH --job-name=eeg2text-s8-mlp
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT_DIR="$PROJECT_ROOT/checkpoints/stage_8"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$CHECKPOINT_DIR"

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

# Frozen EEGNet mean-pool → MLP 128→256→768, unique-text CLIP vs SBERT.
# Gate: val R@1 clearly above Stage 6's 0.67% (~6/894). If still ~6 hits, the sentence head is ruled out.
python train.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --cache-dir ../datasets/cache_word_locked \
    --eegnet \
    --mean-pool-mlp \
    --mlp-hidden-dim 256 \
    --eegnet-init ../checkpoints/eegnet_probe/best.pt \
    --freeze-eegnet \
    --per-trial-norm \
    --eegnet-subject-zscore \
    --unique-text-clip \
    --clip-n-texts 16 \
    --clip-n-views 2 \
    --split within_subject \
    --val-fraction 0.15 --test-fraction 0.1 \
    --batch-size 8 \
    --lr 1e-4 --weight-decay 0.05 \
    --epochs 15 \
    --split-seed 42 \
    --checkpoint-dir "$CHECKPOINT_DIR"

CHECKPOINT="$CHECKPOINT_DIR/best.pt"
if [[ ! -f "$CHECKPOINT" ]]; then
  echo "ERROR: checkpoint not found after training: $CHECKPOINT" >&2
  exit 1
fi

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
echo "===== Honest test (all recordings, no dedupe) ====="
python evaluate.py "${COMMON_ARGS[@]}"

echo ""
echo "===== Unique-text gallery (all EEG queries, one SBERT per sentence) ====="
python evaluate.py "${COMMON_ARGS[@]}" --unique-text-gallery

echo "Finished: $(date)"

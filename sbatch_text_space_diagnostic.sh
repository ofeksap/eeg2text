#!/bin/bash
#SBATCH --job-name=eeg2text-text-spaces
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=6:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_semantic_global/best.pt"
REPORT_DIR="$PROJECT_ROOT/reports/text_space_diagnostic"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$REPORT_DIR"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "Checkpoint:  $EEGNET_INIT"
echo "Report dir:  $REPORT_DIR"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: EEGNet checkpoint not found: $EEGNET_INIT" >&2
  echo "Submit sbatch_train_eegnet_semantic_global.sh first." >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

python text_space_diagnostic.py \
    --cache-dir ../datasets/cache_word_locked \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$REPORT_DIR" \
    --spaces all \
    --pca-dims 16,32,64 \
    --n-permutations 5000 \
    --n-splits 50 \
    --perm-seed 0 \
    --split-seed 42 \
    --seed 42 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo "Finished: $(date)"

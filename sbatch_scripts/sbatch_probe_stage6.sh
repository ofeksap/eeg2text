#!/bin/bash
#SBATCH --job-name=eeg2text-s6-probe
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CHECKPOINT="$PROJECT_ROOT/checkpoints/stage_6/best.pt"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/reports/eegnet_probe_stage6"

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

# Forward-only EEG–EEG probe of CLIP EEGNet weights. Does not train and does
# not write into checkpoints/stage_6 or checkpoints/eegnet_probe.
python train_eegnet_probe.py \
    --cache-dir ../datasets/cache_word_locked \
    --checkpoint "$CHECKPOINT" \
    --skip-train \
    --checkpoint-dir ../reports/eegnet_probe_stage6 \
    --plot-dir ../reports/eegnet_probe_stage6 \
    --output-json ../reports/probe_eegnet_stage6.json \
    --embed-dim 128

echo "Finished: $(date)"

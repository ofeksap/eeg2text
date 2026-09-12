#!/bin/bash
#SBATCH --job-name=eeg2text-eegnet-sem-alpha0_5_2
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/eegnet_semantic_alpha0_5_2" \
    "$PROJECT_ROOT/reports/eegnet_semantic_alpha0_5_2"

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

# Mixture-KL finetune from the mean-pool probe. Writes checkpoints/eegnet_semantic/best.pt.
# Does not overwrite checkpoints/eegnet_probe/best.pt.
# If this OOMs, rerun with --n-sentences 16 --n-views 2.

python train_eegnet_probe.py \
    --cache-dir ../datasets/cache_word_locked \
    --checkpoint-dir ../checkpoints/eegnet_semantic_alpha0_5_2 \
    --plot-dir ../reports/eegnet_semantic_alpha0_5_2 \
    --output-json ../reports/probe_eegnet_semantic_alpha0_5_2.json \
    --eegnet-init ../checkpoints/eegnet_probe/best.pt \
    --semantic-kl \
    --alpha 0.5 \
    --n-sentences 12 \
    --n-views 3 \
    --tau-e 0.07 \
    --lr 1e-4 \
    --epochs 15 \
    --embed-dim 128

echo "Finished: $(date)"

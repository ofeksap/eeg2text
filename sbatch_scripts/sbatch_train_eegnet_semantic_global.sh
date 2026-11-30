#!/bin/bash
#SBATCH --job-name=eeg2text-eegnet-sem-global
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
    "$PROJECT_ROOT/checkpoints/eegnet_semantic_global" \
    "$PROJECT_ROOT/reports/eegnet_semantic_global"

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

# Global mixture-KL with EMA EEG bank. Does not overwrite
# checkpoints/eegnet_semantic/ or eegnet_probe/.

python train_eegnet_probe.py \
    --cache-dir ../datasets/cache_word_locked \
    --checkpoint-dir ../checkpoints/eegnet_semantic_global \
    --plot-dir ../reports/eegnet_semantic_global \
    --output-json ../reports/probe_eegnet_semantic_global.json \
    --eegnet-init ../checkpoints/eegnet_probe/best.pt \
    --semantic-kl \
    --alpha 0.25 \
    --ema-momentum 0.99 \
    --n-sentences 12 \
    --n-views 3 \
    --tau-e 0.07 \
    --lr 1e-4 \
    --epochs 15 \
    --embed-dim 128

echo "Finished: $(date)"

#!/bin/bash
#SBATCH --job-name=eeg2text-eegnet-sem-bert12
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
    "$PROJECT_ROOT/checkpoints/eegnet_semantic_bert_l12" \
    "$PROJECT_ROOT/reports/eegnet_semantic_bert_l12"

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

if [[ ! -f "$PROJECT_ROOT/checkpoints/eegnet_probe/best.pt" ]]; then
  echo "ERROR: probe checkpoint not found: $PROJECT_ROOT/checkpoints/eegnet_probe/best.pt" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# Global mixture-KL vs BERT-L12. Does not overwrite
# checkpoints/eegnet_semantic_global/ or eegnet_probe/.
# --tau-t is unset: entropy scan picks τ^T on BERT-L12 (do not reuse 0.05).

python train_eegnet_probe.py \
    --cache-dir ../datasets/cache_word_locked \
    --checkpoint-dir ../checkpoints/eegnet_semantic_bert_l12 \
    --plot-dir ../reports/eegnet_semantic_bert_l12 \
    --output-json ../reports/probe_eegnet_semantic_bert_l12.json \
    --eegnet-init ../checkpoints/eegnet_probe/best.pt \
    --semantic-kl \
    --teacher bert_l12 \
    --alpha 0.25 \
    --ema-momentum 0.99 \
    --n-sentences 12 \
    --n-views 3 \
    --tau-e 0.07 \
    --lr 1e-4 \
    --epochs 15 \
    --embed-dim 128

echo "Finished: $(date)"

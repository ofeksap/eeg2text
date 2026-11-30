#!/bin/bash
#SBATCH --job-name=eeg2text-local-tau-scan
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/reports/clip_local_teacher_entropy"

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

# Local-teacher entropy scan over H_i. Not the global N-way scan.
# Writes ONLY reports/clip_local_teacher_entropy/ and
# reports/clip_local_teacher_entropy.json.

python scan_local_teacher_entropy.py \
    --cache-zuco1 ../datasets/cache_word_locked_zuco1 \
    --cache-zuco2 ../datasets/cache_word_locked \
    --plot-dir ../reports/clip_local_teacher_entropy \
    --output-json ../reports/clip_local_teacher_entropy.json \
    --n-h 12 \
    --n-samples 1 \
    --tau-t-candidates 0.01,0.02,0.03,0.05,0.07,0.1,0.15,0.2,0.3,0.5,1.0

echo "Finished: $(date)"

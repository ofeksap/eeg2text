#!/bin/bash
#SBATCH --job-name=eeg2text-fp-zuco1-pre
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/datasets/cache_word_locked_firstpass_zuco1"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "========================================"

if ! compgen -G "$PROJECT_ROOT/datasets/zuco1/nr_mats/results*_NR.mat" > /dev/null; then
  echo "ERROR: no results*_NR.mat files in $PROJECT_ROOT/datasets/zuco1/nr_mats" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

# New cache. Does not touch datasets/cache_word_locked_zuco1 (first-landing).
python preprocess_first_pass_cache.py \
    --mat-dir ../datasets/zuco1/nr_mats \
    --cache-dir ../datasets/cache_word_locked_firstpass_zuco1 \
    --min-words 2

echo "Finished: $(date)"

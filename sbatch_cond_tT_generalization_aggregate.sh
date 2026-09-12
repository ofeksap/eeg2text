#!/bin/bash
#SBATCH --job-name=cond-tT-gen-aggregate
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.err
#SBATCH --partition=studentkillable
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-1

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
if (( SLURM_ARRAY_TASK_ID == 0 )); then
  NORMALIZATION=strict
else
  NORMALIZATION=adapted
fi

export PYTHONUNBUFFERED=1
mkdir -p "$PROJECT_ROOT/logs" \
  "$PROJECT_ROOT/reports/clip_word_temporal_cond_tT/generalization/aggregate"
source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"
cd "$PROJECT_ROOT/scripts"

python word_temporal_generalization.py aggregate \
  --normalization "$NORMALIZATION" \
  --bootstrap-n 10000

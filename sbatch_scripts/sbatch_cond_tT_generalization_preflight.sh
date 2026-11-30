#!/bin/bash
#SBATCH --job-name=cond-tT-gen-preflight
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
export PYTHONUNBUFFERED=1
mkdir -p "$PROJECT_ROOT/logs" \
  "$PROJECT_ROOT/reports/clip_word_temporal_cond_tT/generalization"
source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"
cd "$PROJECT_ROOT/scripts"

python word_temporal_generalization.py preflight

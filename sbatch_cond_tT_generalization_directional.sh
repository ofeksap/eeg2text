#!/bin/bash
#SBATCH --job-name=cond-tT-gen-directional
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --array=0-5%3

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
PROTOCOLS=(
  heldout_combined
  cross_zuco1_to_zuco2
  cross_zuco2_to_zuco1
)
NORMALIZATIONS=(strict adapted)
PROTOCOL="${PROTOCOLS[$((SLURM_ARRAY_TASK_ID / 2))]}"
NORMALIZATION="${NORMALIZATIONS[$((SLURM_ARRAY_TASK_ID % 2))]}"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
  "$PROJECT_ROOT/checkpoints/clip_word_temporal_cond_tT_generalization" \
  "$PROJECT_ROOT/reports/clip_word_temporal_cond_tT/generalization"
source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"
cd "$PROJECT_ROOT/scripts"

python word_temporal_generalization.py run \
  --protocol "$PROTOCOL" \
  --normalization "$NORMALIZATION" \
  --epochs 15 \
  --lr 1e-4 \
  --weight-decay 0.05 \
  --bootstrap-n 2000 \
  --control-maps 5 \
  --raw-control-maps 3

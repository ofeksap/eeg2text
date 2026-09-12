#!/bin/bash
#SBATCH --job-name=cond-tT-gen-loso
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%A_%a.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --array=0-59%4

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
MANIFEST_ROOT="$PROJECT_ROOT/reports/clip_word_temporal_cond_tT/generalization/manifests"
shopt -s nullglob
MANIFESTS=("$MANIFEST_ROOT"/loso_*.json)
if [[ "${#MANIFESTS[@]}" -ne 30 ]]; then
  echo "ERROR: expected 30 LOSO manifests, found ${#MANIFESTS[@]}; run preflight" >&2
  exit 1
fi
FOLD_INDEX=$((SLURM_ARRAY_TASK_ID / 2))
PROTOCOL="$(basename "${MANIFESTS[$FOLD_INDEX]}" .json)"
if (( SLURM_ARRAY_TASK_ID % 2 == 0 )); then
  NORMALIZATION=strict
else
  NORMALIZATION=adapted
fi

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

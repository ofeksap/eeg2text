#!/bin/bash
#SBATCH --job-name=eeg2text-rsa-zuco1-heldsub
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=4:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe_zuco1/best.pt"
CACHE_DIR="$PROJECT_ROOT/datasets/cache_word_locked_zuco1"
REPORT_DIR="$PROJECT_ROOT/reports/stimulus_subset_rsa_eegnet_probe_zuco1_heldout"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" "$REPORT_DIR"

source "$PROJECT_ROOT/software/miniconda3/etc/profile.d/conda.sh"
conda activate "$PROJECT_ROOT/.conda/envs/eegtotext"

echo "========================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Started:     $(date)"
echo "Python:      $(which python)"
echo "Conda env:   $CONDA_PREFIX"
echo "Checkpoint:  $EEGNET_INIT"
echo "Cache:       $CACHE_DIR"
echo "Report:      $REPORT_DIR"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
echo "RSA part 4 only: 1000 random 30-text subsets from the 45 held-out"
echo "unique texts (not the full 189-text gallery). Frozen eegnet_probe_zuco1."
echo "Does not overwrite part-3 reports/stimulus_subset_rsa_eegnet_probe_zuco1"
echo "or 2.0 files."
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: EEGNet 1.0 probe checkpoint not found: $EEGNET_INIT" >&2
  exit 1
fi
if [[ ! -d "$CACHE_DIR" ]] || ! compgen -G "$CACHE_DIR/*.npz" > /dev/null; then
  echo "ERROR: ZuCo 1.0 word-locked cache missing: $CACHE_DIR" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

python stimulus_subset_rsa.py \
    --cache-dir "$CACHE_DIR" \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$REPORT_DIR" \
    --spaces mpnet,bert_l4,bert_l12,glove,pos \
    --pool held_out \
    --n-subsets 1000 \
    --subset-size 30 \
    --subset-seed 0 \
    --split-seed 42 \
    --group-size 6 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo "Finished: $(date)"

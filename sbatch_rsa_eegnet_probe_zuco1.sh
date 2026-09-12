#!/bin/bash
#SBATCH --job-name=eeg2text-rsa-eegnet-zuco1
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=18:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe_zuco1/best.pt"
CACHE_DIR="$PROJECT_ROOT/datasets/cache_word_locked_zuco1"
TEXT_DIR="$PROJECT_ROOT/reports/text_space_diagnostic_eegnet_probe_zuco1"
PARTIAL_DIR="$PROJECT_ROOT/reports/partial_rsa_eegnet_probe_zuco1_native"
SUBSET_DIR="$PROJECT_ROOT/reports/stimulus_subset_rsa_eegnet_probe_zuco1"
HELD_SUBSET_DIR="$PROJECT_ROOT/reports/stimulus_subset_rsa_eegnet_probe_zuco1_heldout"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$TEXT_DIR" "$PARTIAL_DIR" "$SUBSET_DIR" "$HELD_SUBSET_DIR"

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
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "========================================"
echo "ZuCo 1.0 Task-2 NR RSA from frozen eegnet_probe_zuco1 (trained on 1.0)."
echo "12 subjects → split-half 6/6. Same unique-text / partial / subset stack"
echo "as sbatch_rsa_zuco1_probe.sh (2.0-encoder transfer)."
echo "within_subject split of 1.0 sentence_index (0.15/0.10, seed 42):"
echo "train texts were contrastive labels; val+test were not."
echo "Does not write reports/text_space_diagnostic, text_space_diagnostic_zuco1,"
echo "partial_rsa_eegnet_probe, partial_rsa_eegnet_probe_zuco1,"
echo "stimulus_subset_rsa, checkpoints/eegnet_probe/, or cache_word_locked."
echo "========================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [[ ! -f "$EEGNET_INIT" ]]; then
  echo "ERROR: EEGNet 1.0 probe checkpoint not found: $EEGNET_INIT" >&2
  echo "Submit sbatch_probe_eegnet_zuco1.sh first." >&2
  exit 1
fi
if [[ ! -d "$CACHE_DIR" ]] || ! compgen -G "$CACHE_DIR/*.npz" > /dev/null; then
  echo "ERROR: ZuCo 1.0 word-locked cache missing: $CACHE_DIR" >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

SPACES=mpnet,bert_l4,bert_l12,glove,pos

echo
echo "===== 1/4 text_space_diagnostic: unique-text + split-half ====="
python text_space_diagnostic.py \
    --cache-dir "$CACHE_DIR" \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$TEXT_DIR" \
    --spaces "$SPACES" \
    --pca-dims 16,32,64 \
    --n-permutations 5000 \
    --n-splits 50 \
    --group-size 6 \
    --perm-seed 0 \
    --split-seed 42 \
    --split-half-seed 0 \
    --seed 42 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo
echo "===== 2/4 partial_rsa: n_words, n_chars, n_content_words ====="
python partial_rsa_diagnostic.py \
    --cache-dir "$CACHE_DIR" \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$PARTIAL_DIR" \
    --spaces "$SPACES" \
    --n-permutations 5000 \
    --n-splits 50 \
    --group-size 6 \
    --perm-seed 0 \
    --split-seed 42 \
    --split-half-seed 0 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo
echo "===== 3/4 stimulus_subset: 1000 random 30-text draws from gallery ====="
python stimulus_subset_rsa.py \
    --cache-dir "$CACHE_DIR" \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$SUBSET_DIR" \
    --spaces "$SPACES" \
    --n-subsets 1000 \
    --subset-size 30 \
    --subset-seed 0 \
    --split-seed 42 \
    --group-size 6 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo
echo "===== 4/4 stimulus_subset: 1000 random 30-text draws from 45 held-out ====="
python stimulus_subset_rsa.py \
    --cache-dir "$CACHE_DIR" \
    --eegnet-init "$EEGNET_INIT" \
    --report-dir "$HELD_SUBSET_DIR" \
    --spaces "$SPACES" \
    --pool held_out \
    --n-subsets 1000 \
    --subset-size 30 \
    --subset-seed 0 \
    --split-seed 42 \
    --group-size 6 \
    --encode-batch-size 8 \
    --text-batch-size 16

echo "Finished: $(date)"

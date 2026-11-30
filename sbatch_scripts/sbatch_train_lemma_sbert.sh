#!/bin/bash
#SBATCH --job-name=eeg2text-s7-sbert
#SBATCH --output=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.out
#SBATCH --error=/home/yandex/MLWG2026/ofeksapir/logs/%x-%j.err
#SBATCH --partition=studentkillable
#SBATCH --gres=gpu:geforce_rtx_2080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=6:00:00

set -euo pipefail

PROJECT_ROOT=/home/yandex/MLWG2026/ofeksapir
CACHE_DIR="$PROJECT_ROOT/datasets/cache_word_locked"
VOCAB_JSON="$PROJECT_ROOT/reports/lemma_vocab.json"
EEGNET_INIT="$PROJECT_ROOT/checkpoints/eegnet_probe/best.pt"
LINEAR_REPORT="$PROJECT_ROOT/reports/probe_lemma_stage7_subjects.json"

export MPLCONFIGDIR="$PROJECT_ROOT/.mplcache"
export HF_HOME="$PROJECT_ROOT/.hf_cache"
export PYTHONUNBUFFERED=1
mkdir -p "$MPLCONFIGDIR" "$HF_HOME" "$PROJECT_ROOT/logs" \
    "$PROJECT_ROOT/checkpoints/stage_7_sbert"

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

if [[ ! -f "$VOCAB_JSON" ]]; then
  echo "ERROR: missing $VOCAB_JSON — run sbatch_train_lemma_probe.sh first." >&2
  exit 1
fi
if [[ ! -f "$LINEAR_REPORT" ]]; then
  echo "ERROR: missing linear probe report $LINEAR_REPORT" >&2
  exit 1
fi
if ! python - "$LINEAR_REPORT" <<'PY'
import json, sys
report = json.loads(open(sys.argv[1], encoding="utf-8").read())
verdict = str(report.get("gate_verdict", ""))
if not verdict.startswith("PASS"):
    raise SystemExit(f"Linear lemma probe did not PASS: {verdict}")
print(verdict)
PY
then
  echo "ERROR: Stage 7 linear probe must PASS before SBERT lemma retrieval." >&2
  exit 1
fi

cd "$PROJECT_ROOT/scripts"

python train_lemma_probe.py \
    --cache-dir "$CACHE_DIR" \
    --vocab-json "$VOCAB_JSON" \
    --eegnet-init "$EEGNET_INIT" \
    --head sbert \
    --checkpoint-dir ../checkpoints/stage_7_sbert \
    --output-json ../reports/probe_lemma_sbert_stage7.json \
    --epochs 30 \
    --batch-size 256 \
    --lr 1e-3 \
    --weight-decay 0.01 \
    --split held_out_subjects \
    --val-fraction 0.15 \
    --test-fraction 0.1 \
    --split-seed 42

echo "Finished: $(date)"

# EEG-to-Text Retrieval

CLIP-style contrastive retrieval that matches EEG recorded while a person reads a sentence to the
text of the sentence they read. The dataset is [ZuCo 2.0](https://osf.io/2urht/) Normal Reading (NR).
The EEG side is a trainable graph/transformer encoder; the text side is a frozen Sentence-BERT
(`all-mpnet-base-v2`). Both are projected into a shared 768-dimensional space and aligned with a
symmetric CLIP contrastive loss, so that a brain embedding can rank candidate sentences by similarity.

## Architecture

Each sentence is turned into a sequence of *fixation graphs* (one graph per word fixation, in reading
order). Every graph has 105 nodes (EEG electrodes); node features combine handcrafted spectral
bandpowers with a learned 1D-CNN embedding, and edges encode electrode-to-electrode correlation during
that fixation. The sequence of graphs is encoded, contextualized in time, pooled to a single vector,
and matched against the text embedding.

```mermaid
flowchart TD
    subgraph brain [Brain / EEG branch trainable]
        raw["Raw EEG per word fixation"] --> feats["Node features: 4 log bandpowers + 32-d 1D-CNN = 36 dims"]
        raw --> adj["Correlation adjacency, sparsified (threshold 0.3 + top-k 10)"]
        feats --> gat["FixationGATEncoder (GATConv + attention readout) -> 128-d per fixation"]
        adj --> gat
        gat --> temporal["Temporal Transformer (bidirectional) over fixation sequence"]
        temporal --> qformer["BrainQFormer: pool sequence -> 768-d brain embedding"]
    end
    subgraph text [Text branch frozen]
        sentence["Sentence text"] --> sbert["Sentence-BERT all-mpnet-base-v2 -> 768-d"]
    end
    qformer --> clip["Symmetric CLIP contrastive loss / cosine retrieval"]
    sbert --> clip
```

Stage-by-stage source map:

- Fixation graph construction and node features: [scripts/node_features.py](scripts/node_features.py), [scripts/import_dataset.py](scripts/import_dataset.py)
- Per-fixation graph encoder: [scripts/graph_encoder.py](scripts/graph_encoder.py)
- Temporal contextualization: [scripts/temporal_transformer.py](scripts/temporal_transformer.py)
- Sequence pooling (Q-Former) and frozen text encoder: [scripts/brain_qformer.py](scripts/brain_qformer.py)
- End-to-end brain encoder: [scripts/brain_encoder.py](scripts/brain_encoder.py)
- Loss and retrieval metrics: [scripts/clip_loss.py](scripts/clip_loss.py)
- Dataset, batching, and train/val/test splits: [scripts/dataset.py](scripts/dataset.py)

## Repository layout

```
.
├── scripts/                # all Python source
├── datasets/
│   ├── zuco2/nr_mats/      # 18 ZuCo 2.0 NR subjects (resultsY*_NR.mat)
│   └── test/               # a single subject file for quick tests
├── checkpoints/
│   ├── best.pt             # trained brain encoder weights
│   └── last_run.json       # summary of the last training run
├── figures/                # figures saved by import_dataset.py --visualize
├── others/                 # notebooks / helper scripts (dataset inspection, PyG wheel check)
├── reports/                # project proposal PDF
├── zuco_files.txt           # OSF file listing for the ZuCo 2.0 dataset
└── eegtotext.yml           # conda env used to DOWNLOAD the dataset (not to train)
```

### `scripts/` modules

| File | Role |
| --- | --- |
| [import_dataset.py](scripts/import_dataset.py) | Read a ZuCo `.mat` file, reconstruct fixation reading order, build per-fixation graphs; also inspects/visualizes sentences. |
| [node_features.py](scripts/node_features.py) | Per-electrode node features: 4 log bandpowers (theta/alpha/beta/gamma via Welch) + 32-d 1D-CNN embedding. |
| [graph_encoder.py](scripts/graph_encoder.py) | `FixationGATEncoder`: GAT over one fixation graph with attention readout; correlation sparsifier; optional electrode masking. |
| [temporal_transformer.py](scripts/temporal_transformer.py) | Bidirectional Transformer that contextualizes the fixation-embedding sequence. |
| [brain_qformer.py](scripts/brain_qformer.py) | `BrainQFormer` (learnable-query pooling to a fixed embedding) and `FrozenSentenceEncoder` (Sentence-BERT). |
| [brain_encoder.py](scripts/brain_encoder.py) | `BrainRetrievalModel`: GAT -> Temporal Transformer -> Q-Former, plus the learnable CLIP temperature. |
| [clip_loss.py](scripts/clip_loss.py) | Symmetric CLIP loss, batch top-1, and full/pooled retrieval metrics (top-k, MRR). |
| [dataset.py](scripts/dataset.py) | `MultiSubjectZuCoDataset`, batching/padding, and `within_subject` / `mixed_subject` / `loso` splits with `.npz` caching. |
| [preprocess_cache.py](scripts/preprocess_cache.py) | One-time precompute of `(node_features, adjacency)` `.npz` caches per (subject, sentence). |
| [train.py](scripts/train.py) | Train the brain encoder against frozen text embeddings; saves `checkpoints/best.pt`. |
| [evaluate.py](scripts/evaluate.py) | Load a checkpoint and run retrieval (single query and/or full metrics table). |

## Requirements and installation

This project needs Python 3.11 and two separate sets of dependencies.

**1. Dataset download tools (already captured in `eegtotext.yml`).** This conda environment only
contains the OSF download client and its dependencies (`osfclient`, `requests`, `tqdm`); it is used to
fetch the ZuCo 2.0 dataset, not to train:

```bash
conda env create -f eegtotext.yml
conda activate eegtotext
```

**2. ML runtime (install separately).** The training/evaluation code depends on packages that are
**not** in `eegtotext.yml`. Install them into an environment with Python 3.11:

```bash
pip install torch torch_geometric sentence-transformers h5py scipy matplotlib numpy
```

Notes:

- `torch` and `torch_geometric` must match your CUDA (or CPU-only) build. If you install PyG's
  companion wheels (`torch_scatter` / `torch_sparse`), pick versions matching your torch build — see
  [others/_check_pyg_wheels.py](others/_check_pyg_wheels.py) for how wheel availability was checked.
- The first run of the text encoder downloads the `all-mpnet-base-v2` Sentence-BERT weights, so an
  internet connection is required once.

## Data setup

The 18 NR subject files are already present under `datasets/zuco2/nr_mats/`, named
`resultsY<SUBJECT>_NR.mat` (for example `resultsYAC_NR.mat`). `datasets/test/` holds a single file for
quick smoke tests.

If you need to (re)download the data, the ZuCo 2.0 MATLAB files live on OSF and can be fetched with
`osfclient` (installed by `eegtotext.yml`). `zuco_files.txt` is the full OSF file listing for the
project; the NR MATLAB files are under `osfstorage/task1 - NR/Matlab files/`.

## Usage

All commands below are run from inside the `scripts/` directory (the modules import each other by
module name):

```bash
cd scripts
```

### (Optional) Precompute the feature cache

Building fixation graphs from raw `.mat` files is the slow part. Precompute and cache them once so
later runs are fast:

```bash
python preprocess_cache.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --cache-dir ../datasets/cache
```

### Train

Train across all subjects (recommended):

```bash
python train.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --split within_subject \
    --epochs 20 \
    --batch-size 8
```

Or train on a single subject:

```bash
python train.py \
    --mat-path ../datasets/zuco2/nr_mats/resultsYAC_NR.mat \
    --epochs 20 \
    --batch-size 8
```

Useful flags (see `python train.py --help`):

- `--mat-dir` / `--mat-path` select the data; provide either or both.
- `--split {within_subject,mixed_subject,loso}` (default `within_subject`) chooses how (subject, sentence)
  pairs are divided; `loso` (leave-one-subject-out) requires `--held-out-subject`.
- `--val-fraction` (default `0.2`), `--test-fraction` (default `0.0`), and `--split-seed` (default `42`)
  control the split.
- `--max-subjects` caps how many subject files are loaded; `--cache-dir` reuses precomputed `.npz` features.
- `--min-fixations` (default `2`) drops sentences with too few fixation graphs.
- `--max-sentences` limits how many sentences per subject are loaded (handy for quick runs).
- `--lr`, `--weight-decay`, `--num-workers`, `--device` control optimization/hardware.
- `--electrode-mask` enables random electrode dropout during training, tuned by
  `--electrode-mask-ratio` (default `0.15`) and `--electrode-mask-prob` (default `1.0`).
- `--checkpoint-dir` (default `scripts/checkpoints`) is where `best.pt` and `last_run.json` are written.

Training reports train/val loss, batch top-1, full-set retrieval@1, and the CLIP temperature per
epoch, and saves the best checkpoint by validation retrieval@1.

### Evaluate / retrieve

Run the full retrieval metrics table over a candidate pool:

```bash
python evaluate.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --checkpoint ../checkpoints/best.pt \
    --eval-all
```

Retrieve the top-k sentences for a single query (requires a subject and a sentence index):

```bash
python evaluate.py \
    --mat-dir ../datasets/zuco2/nr_mats \
    --checkpoint ../checkpoints/best.pt \
    --subject-id YAC \
    --sentence-index 283 \
    --top-k 5
```

Useful flags (see `python evaluate.py --help`):

- `--candidate-scope {same_subject,all_subjects,held_out_only}` chooses the gallery of candidate texts
  (`--dedupe-texts` keeps one entry per sentence when using `all_subjects`).
- `--split {within_subject,mixed_subject,loso}` (with `--held-out-subject` for `loso`,
  `--test-fraction` for the others) evaluates on the matching test split.
- `--pool-sizes` (default `10,50,100,full`) sets the candidate pool sizes reported in the metrics table.
- `--temporal-shuffle` is a control that shuffles fixation order before encoding.

### Inspect and visualize data

```bash
python import_dataset.py \
    --mat-path ../datasets/zuco2/nr_mats/resultsYAC_NR.mat \
    --sentence-index 0 \
    --visualize
```

This prints a fixation-by-fixation summary and (with `--visualize`) saves a figure to
`scripts/figures/`. Each model module also has a `main()` sanity check you can run directly, e.g.
`python graph_encoder.py --mat-path ...`, `python temporal_transformer.py --mat-path ...`,
`python brain_qformer.py --mat-path ...`, and `python node_features.py --mat-path ...`.

## Notes and caveats

- **Always pass a data path.** `import_dataset.DEFAULT_MAT_PATH` points at a non-existent
  `scripts/data/` location, so always provide `--mat-path` or `--mat-dir` explicitly.
- **Caches off the home quota.** On a quota-limited cluster, redirect the matplotlib and Hugging Face
  caches before running so they don't fail with `Disk quota exceeded`:
  `export MPLCONFIGDIR=$PWD/.mplcache` and `export HF_HOME=$PWD/.hf_cache` (Sentence-BERT downloads its
  weights to `HF_HOME` on first use).
- **`last_run.json` provenance.** The checkpoint path in `checkpoints/last_run.json` is a Windows path
  from an earlier run on another machine; a local training run overwrites this file.
- **Performance.** The brain encoder runs a per-sample Python loop over the GAT for variable-length
  fixation sequences, so epoch time scales roughly with `batch_size x mean_sequence_length`. Use
  `--max-sentences` and/or the feature cache to keep experiments fast.

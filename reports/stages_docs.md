# Research Stages Documentation

## Stage 1 — End-to-end pipeline + within-subject baseline

### Goal

Prove the full train → checkpoint → evaluate pipeline runs on ZuCo 2.0 NR (multi-subject), and establish a within-subject CLIP retrieval baseline.

### Setup

- SLURM job: `742082` on `s-004` (NVIDIA GeForce RTX 2080 Ti, 11 GB)
- Wall time: ~12 h (started 2026-08-10 11:23, finished 23:28 IDT)
- Checkpoint: `checkpoints/stage_1/best.pt` (best val retrieval@1 at **epoch 9**)
- Data: 18 subjects (`resultsY*_NR.mat`), features from `datasets/cache/`
- Split sizes: train **4512**, val **895**, test reserved (**~602**, not used during training)
- Text encoder: frozen Sentence-BERT `all-mpnet-base-v2`
- Torch: `2.13.0+cu126`

### Hyperparameters


| Setting        | Value            |
| -------------- | ---------------- |
| split          | `within_subject` |
| val fraction   | 0.15             |
| test fraction  | 0.1              |
| batch size     | 32               |
| lr             | 1e-4             |
| weight decay   | 0.01             |
| epochs         | 30               |
| split seed     | 42               |
| electrode mask | off              |


### Metrics

**Chance baselines**

- In-batch top-1 (batch 32): (1/32 ≈ 3.1%)
- Full-pool retrieval@1 (val N=895: 1/895 ≈ 0.11%)

**Training summary (from `logs/eeg2text-train-742082.out`)**


| Checkpoint         | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | \tau |
| ------------------ | ---------- | ----------------- | -------- | --------------- | --------------- | ---- |
| Epoch 1            | 3.34       | 6.4%              | 3.45     | 4.1%            | 0.2%            | 14.3 |
| **Best (epoch 9)** | 2.95       | 15.5%             | 3.45     | 5.3%            | **0.56%**       | 16.1 |
| Epoch 30 (final)   | 1.57       | 57.2%             | 3.99     | 4.2%            | 0.2%            | 23.2 |


Best val retrieval@1: **0.56%** (~5× chance). After epoch 9, train loss/top-1 keep improving while val retrieval never beats that peak.

### Test evaluation (pending)

- Eval job: `745953` (`sbatch_eval.sh`)
- Protocol: same split flags as training; pools `10,50,100,full`; then `--temporal-shuffle` control
- Placeholders (fill when job finishes):


| Condition        | Pool                 | top-1                             | top-5                             | MRR                               |
| ---------------- | -------------------- | --------------------------------- | --------------------------------- | --------------------------------- |
| Normal (test)    | 10 / 50 / 100 / full | 0.2000 / 0.0571 / 0.0571 / 0.0571 | 0.6286 / 0.1714 / 0.1714 / 0.1714 | 0.3798 / 0.1605 / 0.1605 / 0.1605 |
| Temporal shuffle | 10 / 50 / 100 / full | 0.1429 / 0.0286 / 0.0286 / 0.0286 | 0.5714 / 0.1714 / 0.1714 / 0.1714 | 0.3521 / 0.1486 / 0.1486 / 0.1486 |


### Conclusions

- Pipeline works end-to-end (data cache → train on GPU → `best.pt` → eval script).
- Model does **not** retrieve well yet: best full-pool val retrieval@1 is 0.56%.
- Clear overfitting: train batch top-1 rises to ~57% while val loss worsens and val retrieval stays near chance after epoch 9.
- Stage 1 succeeded as an engineering baseline; it did not produce usable retrieval performance.

### Next steps

1. ~~Retrain with anti-overfitting + bandpowers-only probe~~ → see **Stage 2**.
2. After that, improve node representations (trainable CNN / richer fixed features), not only regularization.

---

## Stage 2 — Bandpowers-only features + light regularization

### Goal

Ablate the cached random CNN dims: train with **only the 4 bandpower features** (sliced from Stage 1 cache), same within-subject split, plus higher weight decay and a 15-epoch cap. Test whether Stage 1 failure was largely due to noisy 32-d CNN features.

### Setup

- Train SLURM job: `747224` on `s-004` (RTX 2080 Ti)
- Wall time: ~6.3 h (started 2026-08-11 12:31, finished 18:52 IDT)
- Eval SLURM job: `750314` (started 20:35, finished 20:43 IDT)
- Checkpoint: `checkpoints/stage_2/best.pt` (best val retrieval@1 at **epoch 6**)
- Data: same 18 subjects; features from `datasets/cache_bandpowers/` (node feature dim **4**)
- Split sizes: train **4512**, val **895**, test **602** samples before gallery dedupe
- Text encoder: frozen Sentence-BERT `all-mpnet-base-v2`
- Init: random brain encoder (Stage 1 `best.pt` not loaded; `in_features` 36 → 4)

### Hyperparameters


| Setting             | Value              | vs Stage 1       |
| ------------------- | ------------------ | ---------------- |
| split               | `within_subject`   | same             |
| val / test fraction | 0.15 / 0.1         | same             |
| batch size          | 32                 | same             |
| lr                  | 1e-4               | same             |
| weight decay        | **0.05**           | was 0.01         |
| epochs              | **15**             | was 30           |
| split seed          | 42                 | same             |
| electrode mask      | off                | same             |
| cache               | `cache_bandpowers` | was 36-d `cache` |


### Metrics

**Chance baselines**

- In-batch top-1 (batch 32): 1/32 \approx 3.1
- Full-pool retrieval@1 (val N=895): 1/895 \approx 0.11
- Test gallery after `--dedupe-texts` (N=35 unique sentence texts): 1/35 \approx 2.86

**Training summary (from `logs/eeg2text-s2-train-747224.out`)**


| Checkpoint         | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | \tau |
| ------------------ | ---------- | ----------------- | -------- | --------------- | --------------- | ---- |
| Epoch 1            | 3.35       | 6.0%              | 3.46     | 4.4%            | 0.1%            | 14.3 |
| **Best (epoch 6)** | 3.04       | 12.3%             | 3.45     | 4.7%            | **0.45%**       | 15.3 |
| Epoch 15 (final)   | 2.61       | 26.5%             | 3.57     | 4.6%            | 0.1%            | 17.6 |


Best val retrieval@1: **0.45%** (~4× chance on the val pool). Weaker than Stage 1’s best (**0.56%**). Overfitting pattern remains: train batch top-1 rises; val retrieval never beats epoch 6.

**Test evaluation (from `logs/eeg2text-s2-eval-750314.out`)**

- Protocol: `--split within_subject`, same fractions/seed; `--candidate-scope all_subjects --dedupe-texts`; pools `10,50,100,full`; then `--temporal-shuffle`
- Note: after dedupe, candidate/query pool is **35** samples (subjects shown as `YAC`, `YAG` = first keepers per sentence index), not the full 602 rows


| Condition        | Pool                 | top-1                                 | top-5                             | MRR                               |
| ---------------- | -------------------- | ------------------------------------- | --------------------------------- | --------------------------------- |
| Normal (test)    | 10 / 50 / 100 / full | 0.1714 / 0.0286 / 0.0286 / **0.0286** | 0.5714 / 0.2286 / 0.2286 / 0.2286 | 0.3512 / 0.1494 / 0.1494 / 0.1494 |
| Temporal shuffle | 10 / 50 / 100 / full | 0.1714 / 0.0571 / 0.0571 / **0.0571** | 0.6286 / 0.2000 / 0.2000 / 0.2000 | 0.3762 / 0.1782 / 0.1782 / 0.1782 |


Full-pool normal top-1 (**2.86%**) equals chance on N=35. Shuffle is slightly *higher* (5.71%) — noise, not evidence that order helps.

### Conclusions

- Bandpowers-only + wd 0.05 + 15 epochs **did not improve** retrieval over Stage 1; val best dropped 0.56% → 0.45%, test full-pool top-1 at chance.
- Removing the random CNN dims was not enough: **4 bandpowers alone do not carry usable sentence identity** for this CLIP setup (or the rest of the stack cannot exploit them).
- Regularization/epoch cap reduced train-side memorization vs Stage 1 (final train batch top-1 27% vs 57%) but did not create generalization.
- Temporal shuffle ≳ normal ⇒ model is not relying on fixation order in a useful way.

### Next steps

1. ~~Do **not** keep dropping features; move to a **trainable** temporal/CNN front-end~~ → see **Stage 3**.
2. Optionally re-eval without `--dedupe-texts` (or with same-subject galleries) for a different scorecard — but don’t expect Stage 2 to suddenly look strong; val retrieval already shows the same failure mode.
3. Consider electrode masking / architecture tweaks only after the representation bottleneck is addressed.

---

## Stage 3 — Trainable CNN + subject normalization

### Goal

Give CLIP gradients a **trainable** temporal front-end (per-electrode CNN on raw fixation windows) and remove subject-scale drowning via **train-only per-subject bandpower z-score**, without changing the loss yet (clean ablation vs Stages 1–2).

Node features: `concat(subject_z(bandpowers_4), CNN(raw_eeg)_32)` → **36-d** into GAT. Objective remains symmetric CLIP. Windows stay **fixation-locked**: each token is EEG during an eye pause, padded/truncated to **L=256 ≈ 512 ms @ 500 Hz**.

### Setup

- Preprocess SLURM job: `752433` on `s-004` (`sbatch_preprocess_raw.sh` → `datasets/cache_raw/`)
- Wall time (preprocess): ~10.6 h (started 2026-08-12 14:24, finished 2026-08-13 00:59 IDT); **6009** files, 18 subjects, `eeg_len=256`
- Train SLURM job: `756696` on `s-004` (RTX 2080 Ti, 11 GB). Earlier attempt `756583` did not finish (OOM / restart before GradCache microbatching).
- Wall time (train): ~8.6 h (started 2026-08-13 12:15, finished 20:51 IDT)
- Eval SLURM jobs: `757825` (test, `--dedupe-texts`, N=35); `757841` (test, no dedupe, N=602)
- Probe SLURM job: `757882` (~12 min; trained CNN forward pass, **not** a recache)
- Checkpoint: `checkpoints/stage_3/best.pt` (best val retrieval@1 at **epoch 8**)
- Data: raw cache `datasets/cache_raw/` — `eeg (T,105,L=256)`, `bandpowers (T,105,4)`, `adjacency`
- Split sizes: train **4512**, val **895**, test **602** recordings (not unique texts; ~349 unique sentence texts, test unique texts ≈ **35**)
- Text encoder: frozen Sentence-BERT `all-mpnet-base-v2`

### Hyperparameters


| Setting             | Value                                              | vs Stage 2            |
| ------------------- | -------------------------------------------------- | --------------------- |
| split               | `within_subject`                                   | same                  |
| val / test fraction | 0.15 / 0.1                                         | same                  |
| batch size          | **8 microbatch × accum 4** (CLIP batch 32)         | was 32; 2080 Ti OOM at 32 with raw EEG |
| lr                  | 1e-4                                               | same                  |
| weight decay        | 0.05                                               | same                  |
| epochs              | 15                                                 | same                  |
| split seed          | 42                                                 | same                  |
| CNN frontend        | trainable `CNNNodeEncoder` (12,640 params)         | was frozen/sliced 4-d |
| subject z-score     | bandpowers only (train-set stats)                  | new                   |
| cache               | `cache_raw`                                        | was `cache_bandpowers` |


### Success / falsify criteria


| Result  | Criteria |
| ------- | -------- |
| Success | Val full-pool retrieval@1 clearly above Stage 1 (~0.56%), target ≥ ~2%; temporal-shuffle clearly worse; z-scored same-sentence AUROC on learned node/CNN pooled vectors ≥ ~0.65 |
| Partial | Probe AUROC lifts but R@1 flat → next: multi-positive CLIP on this encoder |
| Falsify | Val R@1 ≤ ~0.8% and probe still ~0.5 after a stable run → trainable CNN on short fixations insufficient; change task/windows/edges, not more epochs |

**Verdict: Falsify.** Best val R@1 = 0.56% (same peak as Stage 1). Probe z-scored AUROC = **0.534** (bar was ~0.65).

### Metrics

**Chance baselines**

- In-batch top-1 (CLIP batch 32): 1/32 ≈ 3.1%
- Full-pool retrieval@1 (val N=895): 1/895 ≈ 0.11%
- Test gallery after `--dedupe-texts` (N=35 unique texts): 1/35 ≈ 2.86%
- Test gallery without dedupe (N=602 recordings): 1/602 ≈ 0.17%

**Training summary (from `logs/eeg2text-s3-train-756696.out`)**


| Checkpoint         | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | τ    |
| ------------------ | ---------- | ----------------- | -------- | --------------- | --------------- | ---- |
| Epoch 1            | 3.37       | 6.5%              | 3.51     | 4.5%            | 0.2%            | 14.3 |
| **Best (epoch 8)** | 2.97       | 14.5%             | 3.42     | 5.7%            | **0.56%**       | 15.6 |
| Epoch 15 (final)   | 2.70       | 22.5%             | 3.51     | 5.4%            | 0.3%            | 17.3 |


Best val retrieval@1: **0.0056 (0.56%)** — identical peak to Stage 1, on the same 895-row val pool. After epoch 8, train batch top-1 keeps rising (to 22.5%) while val retrieval never beats that peak.

**Test evaluation — deduped unique texts (job `757825`, N=35)**

- Protocol: `--split within_subject`, `--candidate-scope all_subjects --dedupe-texts`; pools `10,50,100,full`; then `--temporal-shuffle`
- Keep-first per unique text: 602 → **35**. Chance top-1 = 1/35 ≈ 2.86%. Do **not** treat this as the honest scorecard.


| Condition        | Pool                 | top-1                                 | top-5                             | MRR                               |
| ---------------- | -------------------- | ------------------------------------- | --------------------------------- | --------------------------------- |
| Normal (test)    | 10 / 50 / 100 / full | 0.1429 / 0.0571 / 0.0571 / **0.0571** | 0.6286 / 0.2571 / 0.2571 / 0.2571 | 0.3513 / 0.1808 / 0.1808 / 0.1808 |
| Temporal shuffle | 10 / 50 / 100 / full | 0.1714 / 0.0286 / 0.0286 / **0.0286** | 0.6571 / 0.3143 / 0.3143 / 0.3143 | 0.3683 / 0.1746 / 0.1746 / 0.1746 |


Full-pool normal top-1 (**5.71%** = 2/35) is the same count as Stage 1’s deduped test. Slight ranking lift vs Stage 1 (top-5 25.7% vs 17.1%, MRR 0.181 vs 0.161). Shuffle full-pool top-1 is chance (2.86%).

**Test evaluation — all recordings, no dedupe (job `757841`, N=602)**

- Honest gallery: 602 EEG queries vs 602 text rows. Correctness is row *i* → gallery *i*, not “any copy of the same sentence.” Chance top-1 = 1/602 ≈ 0.17%.


| Condition        | Pool                 | top-1                                 | top-5                             | MRR                               |
| ---------------- | -------------------- | ------------------------------------- | --------------------------------- | --------------------------------- |
| Normal (test)    | 10 / 50 / 100 / full | 0.2043 / 0.0698 / 0.0432 / **0.0017** | 0.6495 / 0.2143 / 0.1196 / 0.0100 | 0.4001 / 0.1636 / 0.1035 / 0.0179 |
| Temporal shuffle | 10 / 50 / 100 / full | 0.2060 / 0.0664 / 0.0449 / **0.0033** | 0.6512 / 0.2126 / 0.1213 / 0.0183 | 0.3990 / 0.1618 / 0.1040 / 0.0204 |


Full-pool normal top-1 (**0.17%**) equals chance. Shuffle is slightly *higher* (0.33%) — noise, not evidence that fixation order helps. Pool-10 (~20%) is about 2× chance on a 10-way draw; that is not full-pool retrieval.

**Post-hoc probe (job `757882`, `reports/probe_stage_3_trained.json`)**

Forward pass of `best.pt`’s CNN on `cache_raw` (concat train-only z(bandpowers) + CNN(raw), mean-pool electrodes then fixations). **No new cache folder.** Target AUROC ≥ ~0.65.


| Block                         | AUROC  | Same-sentence cos (cross-subj) | Diff-sentence cos (cross-subj) | Δ     | Cross-subj NN@1 vs chance |
| ----------------------------- | ------ | ------------------------------ | ------------------------------ | ----- | ------------------------- |
| Raw pooled 36-d               | 0.5295 | 0.757                          | 0.738                          | 0.019 | 0.57% vs 0.29%            |
| Subject z-scored pooled 36-d  | **0.5342** | 0.085                      | 0.018                          | 0.067 | 0.45% vs 0.29%            |


Gate: **FAIL**. Z-score improves relative contrast (Δ 0.019 → 0.067) without making same- vs different-sentence rankable. Do not keep CLIP on this representation.

### Conclusions

- Trainable per-electrode CNN + train-only bandpower z-score **did not beat Stage 1**. Best val retrieval@1 stayed **0.56%**. Honest test full-pool top-1 is **chance** (0.17% on N=602).
- The plan success bar (≥ ~2% val R@1, probe AUROC ≥ 0.65) was **not met**. This is **Falsify**, not Partial: the probe never left ~0.53, so multi-positive CLIP on these nodes is not justified.
- Overfitting pattern is the same as Stages 1–2 (train batch top-1 up, val retrieval stuck). Regularization and a live CNN did not create sentence identity in the EEG object.
- Fixation-locked 512 ms snippets are a poor match to SBERT’s **whole-sentence** target. They are dominated by oculomotor / early visual transients; language ERPs (N400 ~300–500 ms after **word onset**) are often truncated when the eyes leave (~200–300 ms).
- Z-scoring CNN features (or raw EEG into the CNN) is hygiene only. The probe already z-scored the pooled 36-d vector; AUROC stayed ~0.53.
- EEGNet is the right *later* encoder for ERP-shaped `(channels, time)` epochs, **not** a drop-in for the 32-d per-electrode CNN, and **not** this stage (would confound window vs encoder).
- Do not celebrate N=35-only numbers; they can look like 5.71% while the 602-row gallery is chance.

### Next steps

1. Change the **EEG object** (time alignment), not more Stage 3 epochs, deeper GAT, or multi-positive InfoNCE.
2. **Word-locked** recache: one epoch per first landing, **−100 to +600 ms** (L=350 @ 500 Hz), keep 300–500 ms even if the eyes have moved; concatenate ZuCo fixation snippets (saccades are missing). Keep the same CNN for a clean window-only ablation; EEGNet later if the new probe still fails.
3. Probe the new epochs **before** another CLIP run (mean 300–500 ms and/or pooled `(105, 350)` AUROC). If still ~0.53, neither CNN nor EEGNet on this task is likely to save CLIP.
4. Out of scope until the window probe moves: multi-positive CLIP, anatomical edges, EEG foundation models.

Those steps were executed next: word-locked recache, mean-pool probe (fail), EEGNet EEG–EEG probe (pass), then CLIP Stages 4–6.

---

## Word-locked recache + mean-pool probe (pre–Stage 4)

### Goal

Replace fixation-locked L=256 windows with **word-locked** epochs (−100 to +600 ms, L=350 @ 500 Hz) and test whether sentence identity is already in a poolable ERP vector **before** another CLIP run.

### Setup

- Preprocess: `sbatch_preprocess_word_locked.sh`, job `758133` → `datasets/cache_word_locked/` (**5986** `.npz`; 296 fewer than Stage 3’s 6009)
- Mean-pool probe: `sbatch_probe_word_locked.sh`, job `758338` → `reports/probe_word_locked.json`
- Token = concatenated fixation EEG in reading order, one epoch per **first landing**. N400 at samples 200:300. No EEGNet, no GAT, no SBERT.

### Probe (EEG vs EEG, label = `sentence_index`)

| View (subject-z) | z-AUROC | Gate (≥ 0.65) |
| ---------------- | ------- | ------------- |
| N400 mean (105-d) | 0.508 | FAIL |
| Full-epoch ERP (350-d) | 0.541 | FAIL |
| Bandpowers (4-d) | 0.531 | FAIL |

Window alignment alone did **not** put sentence identity in a mean-pooled vector. Do not train CLIP on pooled word-locked EEG.

---

## EEGNet EEG–EEG probe (pre–Stage 4)

### Goal

Train EEGNet on `(105, 350)` word epochs with **EEG–EEG** supervised contrastive (same `sentence_index`, 16 texts × 2 subjects). **No CLIP / SBERT.** Gate: held-out z-AUROC ≥ 0.65 and NN@1 ≥ 2× chance.

AUROC is **not** “does EEG match SBERT.” It is P(cosine same-sentence, different-subject > cosine different-sentence). Chance = 0.5.

### Setup

- Job `758600` (~30 min), `sbatch_probe_eegnet.sh`
- Checkpoint: `checkpoints/eegnet_probe/best.pt` (key `encoder`)
- Report: `reports/probe_eegnet.json`

### Result — **PASS**

Held-out val+test (n=1493, 87 unseen texts):

| Metric | Value |
| ------ | ----- |
| raw AUROC | 0.645 |
| **z-AUROC** | **0.688** |
| NN@1 vs chance | 2.48% vs 1.15% |
| Train z-AUROC | 0.689 (not memorization) |

Spatial mixing is EEGNet’s depthwise conv, **not** GAT. After this, CLIP is justified; stuffing EEGNet into 105 GAT nodes is the wrong slot.

---

## Stage 4 — Frozen EEGNet + standard CLIP

### Goal

Map word-locked EEGNet tokens to frozen SBERT with **standard diagonal CLIP**. EEGNet initialized from the probe, **frozen**. Subject z-score on 128-d (train-only) + per-trial electrode z-score. GAT not constructed.

```
word EEG (105, 350) → per-trial z-score → EEGNet 128-d (frozen)
  → subject z-score → Temporal Transformer → Q-Former 768-d → CLIP vs SBERT
```

### Setup

- Train: `sbatch_train.sh`, job `758651` on `s-004` (~1 h; 18:59–19:58 IDT 2026-08-15)
- Eval: `sbatch_eval_eegnet.sh`, job `759821` (10:33–10:58 IDT 2026-08-16)
- Checkpoint: `checkpoints/stage_4/best.pt` (best val retrieval@1 at **epoch 5**)
- Data: `datasets/cache_word_locked/`; train **4493**, val **894**, test **599**
- Text encoder: frozen `all-mpnet-base-v2`

### Hyperparameters

| Setting | Value | vs Stage 3 |
| ------- | ----- | ---------- |
| split | `within_subject` | same |
| val / test fraction | 0.15 / 0.1 | same |
| CLIP batch | 8 × accum 4 = 32 | same GradCache |
| lr / wd | 1e-4 / 0.05 | same |
| epochs | **30** (redundant after 5) | was 15 |
| front-end | frozen EEGNet (25,440) from probe | was CNN+GAT |
| subject z-score | 128-d word tokens | was bandpowers |
| per-trial norm | on | new |

### Metrics

**Chance:** val R@1 1/894 ≈ 0.11%; test full-pool 1/599 ≈ 0.17%; in-batch 1/32 ≈ 3.1%.

**Training (`logs/eeg2text-s4-train-758651.out`)**

| Checkpoint | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | τ |
| ---------- | ---------- | ----------------- | -------- | --------------- | --------------- | -- |
| Epoch 1 | 3.27 | 7.9% | 3.42 | 4.9% | 0.3% | 14.3 |
| **Best (epoch 5)** | 2.56 | 29.7% | 3.46 | 5.4% | **0.67%** | 15.4 |
| Epoch 30 (final) | 0.41 | 88.8% | 4.74 | 4.7% | 0.0% | 21.2 |

Best val R@1 **0.67%** (~6× chance, 6/894). Epochs 6–30 overfit (train batch top-1 → 89%).

**Test — no dedupe, N=599 (`logs/eeg2text-s4-eval-759821.out`)**

| Condition | Pool 10 / 50 / 100 / full top-1 | full top-5 | full MRR |
| --------- | -------------------------------- | ---------- | -------- |
| Normal | 0.232 / 0.090 / 0.055 / **0.0050** | 0.0351 | 0.0277 |
| Word-order shuffle | 0.229 / 0.094 / 0.055 / **0.0033** | 0.0250 | 0.0251 |
| Mean-pool subjects (N=35) | — / — / — / **0.0857** | 0.4286 | 0.236 |
| Mean-pool + shuffle | — / — / — / **0.1143** | 0.4286 | 0.265 |

First CLIP run **above chance** on the honest gallery (0.50% vs 0.17%; Stage 3 was 0.17%). Still not usable retrieval. Shuffle barely moves; mean-pool 8.6% on 35 texts is a diagnostic (chance 2.9%), not the scorecard. Shuffle “winning” mean-pool is 4/35 vs 3/35 — noise.

### Conclusions

- EEGNet identity (z-AUROC 0.69) does **not** automatically become SBERT geometry.
- Frozen 128-d + 1.06M TT/Q-Former overfits the train CLIP batch.
- **Partial** vs Stage 3 (test ranking moved); **not success** vs a ~2% val R@1 bar.

### Next steps

1. Unique-text many-to-one CLIP + multi-positive text→EEG with grouped 16×2 sampling (false negatives from duplicate SBERT rows). → **Stage 5**
2. Do not add electrode GAT on this path.

---

## Stage 5 — Unique-text CLIP (frozen EEGNet)

### Goal

Same stack as Stage 4, but CLIP gallery is **unique `sentence_index` texts**: EEG→text many-to-one CE; text→EEG Khosla multi-positive InfoNCE. Sampler: 16 texts × 2 views. Without grouped sampling the new loss barely differs from Stage 4.

### Setup

- Train: `sbatch_train_unique_text.sh`, job `760090` (~36 min; 11:50–12:27 IDT)
- Eval: `sbatch_eval_unique_text.sh`, job `760136`
- Checkpoint: `checkpoints/stage_5/best.pt` (best val R@1 at **epoch 7**)

### Hyperparameters

| Setting | Value | vs Stage 4 |
| ------- | ----- | ---------- |
| unique-text CLIP | on (16 × 2) | was diagonal B×B |
| EEGNet | frozen | same |
| epochs | 15 | was 30 |
| everything else | same | |

In-batch chance is now 1/16 ≈ 6.25% (unique texts), not 1/32.

### Metrics

**Training (`logs/eeg2text-s5-train-760090.out`)**

| Checkpoint | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | τ |
| ---------- | ---------- | ----------------- | -------- | --------------- | --------------- | -- |
| Epoch 1 | 2.89 | 17.8% | 3.17 | 10.0% | 0.1% | 14.4 |
| **Best (epoch 7)** | 2.00 | 60.2% | 3.21 | 11.5% | **0.67%** | 15.9 |
| Epoch 15 | 1.24 | 84.4% | 3.54 | 11.3% | 0.4% | 17.8 |

Val R@1 peak **0.67% again** (6/894). Val in-batch ~12% ≈ 2× chance on 16-way.

**Test N=599 (`logs/eeg2text-s5-eval-760136.out`)**

| Condition | full top-1 | full top-5 | full MRR |
| --------- | ---------- | ---------- | -------- |
| Normal | **0.33%** | 1.50% | 0.020 |
| Shuffle | 0.17% | 2.00% | 0.021 |
| Mean-pool (N=35) | 11.4% | 28.6% | 0.222 |

Test **regressed** vs Stage 4 (0.50% / 3.51% / 0.028). Mean-pool top-5 dropped 42.9% → 28.6%.

### Conclusions

- The InfoNCE diagonal was **not** the bottleneck. Same val ceiling; worse test ranking.
- **Falsify** this lever as the path to SBERT retrieval. Keep the loss for later runs (it is the correct CLIP form) but do not expect it to create an EEG→SBERT map.

### Next steps

1. Unfreeze EEGNet (low LR, BN frozen) holding TT+Q-Former + unique-text CLIP fixed. → **Stage 6**
2. If still ~6 val hits: shrink the head (mean-pool + MLP), not more CLIP variants.

---

## Stage 6 — Unfrozen EEGNet + unique-text CLIP

### Goal

Test whether probe 128-d is in the wrong orientation for SBERT: finetune EEGNet conv/proj while keeping TT+Q-Former. One variable vs Stage 5 (`--no-freeze-eegnet`).

### Setup

- Train: `sbatch_train_unfreeze_eegnet.sh`, job `760186` (~35 min; 13:10–13:45 IDT)
- Eval: `sbatch_eval_unfreeze_eegnet.sh`, job `760303`
- Checkpoint: `checkpoints/stage_6/best.pt` (best val R@1 at **epoch 13**)
- EEG–EEG post-hoc probe of these weights: `sbatch_probe_stage6.sh` (loads `model.eegnet_encoder.*`; does **not** overwrite `eegnet_probe/best.pt`)

### Hyperparameters

| Setting | Value | vs Stage 5 |
| ------- | ----- | ---------- |
| EEGNet | **unfrozen** conv/proj | was frozen |
| EEGNet lr | **1e-5** | n/a |
| TT/Q-Former lr | 1e-4 | same |
| BatchNorm | frozen at probe stats | n/a |
| unique-text CLIP | 16 × 2 | same |
| epochs | 15 | same |

Trainable: EEGNet 25,360 @ 1e-5 + TT/Q-Former 1,058,561 @ 1e-4.

### Metrics

**Training (`logs/eeg2text-s6-train-760186.out`)**

| Checkpoint | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | τ |
| ---------- | ---------- | ----------------- | -------- | --------------- | --------------- | -- |
| Epoch 1 | 2.98 | 13.9% | 3.13 | 10.1% | 0.1% | 14.2 |
| Val-loss best (epoch 5) | 2.47 | 33.4% | **3.03** | 14.5% | 0.1% | 15.1 |
| Epoch 6 | 2.42 | 35.9% | 3.04 | 13.9% | 0.6% | 15.3 |
| **Best R@1 (epoch 13)** | 2.14 | 46.1% | 3.11 | 13.0% | **0.67%** | 16.8 |
| Epoch 15 | 2.07 | 49.9% | 3.25 | 11.7% | 0.2% | 17.2 |

Val R@1 **0.67% again** (6/894). Memorization is slower than Stage 5 (train batch top-1 46% vs 60% at the R@1 peak). After epoch 13 val loss rises 3.11 → 3.25. Val loss / in-batch / R@1 disagree (best at epochs 5 / 12 / 13); R@1 is a 0–6 count — epoch 13 is not a clear climb. More epochs of this run are a weak bet.

**Test N=599 (`logs/eeg2text-s6-eval-760303.out`)**

| Condition | full top-1 | full top-5 | full MRR |
| --------- | ---------- | ---------- | -------- |
| Normal | **0.83%** | 2.50% | 0.0279 |
| Shuffle | 0.50% | 1.67% | 0.0247 |
| Mean-pool (N=35) | 11.4% | 42.9% | 0.266 |

Best honest full-pool top-1 so far (5/599 vs chance ~1; Stage 4 was 3/599). Top-5 and MRR do **not** beat Stage 4 (3.51% / 0.0277). Shuffle still similar.

### CLIP stages at a glance (honest test, no dedupe)

| Stage | Val R@1 best | Test full top-1 | Test full top-5 | Test MRR |
| ----- | ------------ | --------------- | --------------- | -------- |
| 3 CNN+GAT | 0.56% | 0.17% (chance) | 1.00% | 0.018 |
| 4 frozen EEGNet, diagonal CLIP | 0.67% | 0.50% | **3.51%** | 0.028 |
| 5 unique-text CLIP, frozen | 0.67% | 0.33% | 1.50% | 0.020 |
| 6 unique-text CLIP, unfrozen | 0.67% | **0.83%** | 2.50% | 0.028 |

### Conclusions

- Unfreezing **slowed overfit** and nudged test top-1; it did **not** break the ~6 val-hit ceiling.
- TT+Q-Former (~1.06M) vs EEGNet (~25k) is still the capacity mismatch. Word-order shuffle still barely matters.
- Probe identity ≠ SBERT retrieval. CLIP-head / freeze / InfoNCE levers are exhausted at this scale.

### Next steps

1. **Mean-pool EEGNet words + small MLP 128→768**, unique-text CLIP. → **Stage 8** (frozen EEGNet; FAIL, val R@1 0.45%).
2. Linear probes of 128-d onto length / lexical / SBERT-PC1. → **Sentence-properties probe**.
3. Confirm whether Stage 6 CLIP wiped EEG–EEG identity: `sbatch sbatch_probe_stage6.sh` (compare held-out z-AUROC to 0.688).

Item 3 was run (job `760335`): held-out z-AUROC **0.6875** vs probe **0.688** — CLIP did not collapse sentence identity. Lemma CE was **Stage 7 / 7b / 7c**. Occurrence tokens, token GAT, Stage 8, and the property probe follow 7c.

---

## Stage 7 — V-way lemma classification (frozen EEGNet)

### Goal

Test whether frozen EEGNet 128-d word tokens contain **content-word identity**. No CLIP, no Temporal Transformer, no Q-Former, no SBERT in the classifier. Unit of learning: one first-landing word epoch. OOV lemmas are dropped, not mapped to an “other” class.

```
word EEG (105, 350) → per-trial z-score → EEGNet 128-d (frozen)
  → subject z-score → Linear(128, V) → cross-entropy
```

### Setup

- Job `760534` on `s-004` (~13 min; 17:05–17:18 IDT 2026-08-16), `sbatch_train_lemma_probe.sh`
- EEGNet init: `checkpoints/eegnet_probe/best.pt` (**frozen**, BN frozen)
- Vocab: `reports/lemma_vocab.json` (train recordings only)
- Checkpoint: `checkpoints/stage_7/best.pt` (best val balanced acc at **epoch 3**)
- Report: `reports/probe_lemma_stage7.json`
- Split: `within_subject`, val 0.15, test 0.1, seed 42 (same as CLIP)

**Vocabulary.** spaCy `en_core_web_sm` on ZuCo tokenization (no retokenize). Keep `NOUN` / `VERB` / `ADJ`; class = lowercase lemma. Top **V=100** by train word-epoch count; actual floor **43**. Majority class `become` (p=0.041).

| Split | Recordings | In-vocab epochs | Content N/V/ADJ | All word epochs |
| ----- | ---------- | --------------- | --------------- | --------------- |
| train | 4493 | **7615** | 22382 | 58630 |
| val | 894 | **978** | 4458 | 11724 |
| test | 599 | **681** | 2529 | 6512 |

Val/test in-vocab counts are smaller because the split holds out **sentence indices**, so many val words never enter the train top-100. That is the cross-sentence test.

### Hyperparameters

| Setting | Value |
| ------- | ----- |
| head | `Linear(128, 100)` only (12,900 params) |
| loss | CE, inverse-sqrt class weights |
| batch | 256 word epochs |
| lr / wd | 1e-3 / 0.01 |
| epochs | 30 (redundant after 3) |
| EEGNet | frozen; per-trial norm on; 128-d subject z-score on |

**Chance** top-1 = 1/V = **1%**. PASS bar: val balanced acc ≥ 5% **and** beat majority accuracy **and** beat a character-length logistic.

### Metrics

**Training (`logs/eeg2text-s7-lemma-760534.out`)**

| Checkpoint | Train CE | Val CE | Val acc | Val bal-acc | Val top-5 |
| ---------- | -------- | ------ | ------- | ----------- | --------- |
| Epoch 1 | 4.73 | 4.71 | 1.33% | 1.41% | 6.85% |
| **Best (epoch 3)** | 4.55 | **4.69** | **1.43%** | **1.66%** | 6.85% |
| Epoch 30 (final) | 4.22 | 4.78 | 0.61% | 0.66% | 6.03% |

Best val balanced acc **1.66%** at epoch 3. Epochs 4–30: train CE falls while val CE rises and val balanced acc drops to 0.66%. Not underfitting.

**Held-out (best checkpoint)**

| Split | Acc | Bal-acc | Macro-F1 | Top-5 | Majority acc | Length bal-acc |
| ----- | --- | ------- | -------- | ----- | ------------ | -------------- |
| train | 2.84% | 2.82% | 0.024 | 11.1% | **4.08%** | 2.74% |
| val | 1.43% | **1.66%** | 0.019 | 6.85% | 1.43% | **4.55%** |
| test | 1.03% | 1.16% | 0.014 | 4.99% | 2.06% | 2.86% |

Val acc equals the majority baseline (always `become`). Length-only logistic **beats** EEG on val balanced acc (4.55% vs 1.66%). Train acc at the saved checkpoint (2.84%) is **below** the 4.08% majority baseline.

### Conclusions

- **FAIL.** Frozen EEGNet 128-d does not carry V-way lemma identity. Gate (val bal-acc ≥ 5%, beat majority and length) was not met.
- More epochs would not have helped: the curve already ran 27 epochs past the peak and val got worse. The 12.9k linear head overfit noise.
- Sentence-level EEG–EEG identity (Stage 6 z-AUROC 0.688) is **not** lexical identity. Do not treat CLIP’s SBERT failure as “just the wrong pooling head” until a word probe moves.
- Do **not** run `sbatch_train_lemma_sbert.sh` (EEG vs SBERT of the V lemmas). That follow-up assumed this probe PASSed.

### Next steps

1. Park closed-vocab lemma CE and SBERT-lemma retrieval.
2. Remaining CLIP-head ablation: mean-pool 128-d + small MLP 128→768. → **Stage 8** (FAIL).
3. Not justified from this FAIL: word-level late-interaction retrieval, unfreezing EEGNet for lemma CE, or more linear-probe epochs.

Those lemma follow-ups were run anyway as **Stage 7b** (held-out subjects, V=50) and **Stage 7c** (unfrozen EEGNet + occurrence EEG–EEG). Both FAIL. Closed-vocab lemma CE is parked.

---

## Stage 7b — V=50 lemma probe, held-out subjects

### Goal

Easier linguistic test than Stage 7: same sentences and word positions in train and eval, **held-out people**. Vocab ranked by unique train **sentences**, then unique subjects (not EEG epoch count). Still frozen EEGNet + `Linear(128, V)`.

If 128-d had lemma identity that only failed Stage 7 because val sentences were unseen, this split should move. It tests subject transfer of lexical identity, not sentence generalization.

### Setup

- Job `760589` on `s-004` (~12 min; 18:31–18:43 IDT 2026-08-16), `sbatch_train_lemma_probe.sh`
- EEGNet: `checkpoints/eegnet_probe/best.pt` (**frozen**)
- Vocab: `reports/lemma_vocab.json` (V=50). Stage 7’s V=100 file kept as `reports/lemma_vocab_v100_stage7.json`
- Checkpoint: `checkpoints/stage_7b/best.pt` (best val balanced acc at **epoch 4**)
- Report: `reports/probe_lemma_stage7b.json`
- Split: `held_out_subjects`, val 0.15, test 0.1, seed 42

**Subjects.** train 13 / val 3 / test 2.

| Split | Subjects | Recordings | In-vocab epochs |
| ----- | -------- | ---------- | --------------- |
| train | YAC, YAG, YAK, YDG, YDR, YFR, YHS, YIS, YLS, YMS, YRK, YRP, YSD | 4300 | **4475** |
| val | YFS, YMD, YRH | 992 | **997** |
| test | YSL, YTL | 694 | **822** |

Top lemma `year` (29 unique train sentences / 13 subjects). 50th `game` (6 sentences / 12 subjects). Majority `become` (p=0.053). Chance top-1 = **2%**. PASS bar: val bal-acc ≥ 10% (5× chance) and beat majority and length.

Held-out subjects have no train 128-d stats; val/test subject z-score is fit on that subject’s own unlabeled embeddings.

### Metrics

**Training (`logs/eeg2text-s7b-lemma-760589.out`)**

| Checkpoint | Train CE | Val CE | Val acc | Val bal-acc | Val top-5 |
| ---------- | -------- | ------ | ------- | ----------- | --------- |
| Epoch 1 | 4.06 | 4.00 | 2.21% | 2.00% | 11.1% |
| **Best (epoch 4)** | 3.86 | **3.96** | **3.41%** | **3.23%** | 12.7% |
| Epoch 30 (final) | 3.60 | 4.03 | 3.21% | 2.69% | 11.3% |

**Held-out (best checkpoint)**

| Split | Acc | Bal-acc | Macro-F1 | Top-5 | Majority acc | Length bal-acc |
| ----- | --- | ------- | -------- | ----- | ------------ | -------------- |
| train | 4.56% | 4.64% | 0.041 | 17.9% | 5.30% | 3.85% |
| val | 3.41% | **3.23%** | 0.031 | 12.7% | **5.92%** | **4.01%** |
| test | 2.19% | 2.03% | 0.018 | 12.5% | 5.23% | 3.66% |

Val acc is **below** majority. Length still beats EEG on val balanced acc.

### Conclusions

- **FAIL.** Same-sentence, new-subject lemma classification is still near chance. Stage 7 did not fail only because val sentences were held out.
- Frozen 128-d does not carry V-way lemma identity that transfers across people.

---

## Stage 7c — Unfrozen EEGNet + lemma CE + occurrence EEG–EEG

### Goal

Train EEGNet (BN frozen) with

```
L = L_lemma-CE + λ L_EEG-EEG
```

EEG–EEG positives are the **same word occurrence** across subjects: `(sentence_index, word_index)` equal, `subject` different. Different sentences that share a lemma (every `become`) are **not** EEG–EEG positives. λ = 1. Batches: 16 occurrences × 4 subjects.

### Setup

- Job `760608` on `s-004` (~11 min; 18:54–19:05 IDT 2026-08-16), `sbatch_train_lemma_eegnet.sh`
- Init: `checkpoints/eegnet_probe/best.pt`; EEGNet lr **1e-5**, head lr 1e-3
- Same V=50 vocab and `held_out_subjects` split as Stage 7b
- Checkpoint: `checkpoints/stage_7c/best.pt` (best val bal-acc at **epoch 13**)
- Report: `reports/probe_lemma_stage7c.json`
- Usable EEG–EEG slots: **414 / 1679** occurrences had ≥4 train subjects

### Metrics

**Training (`logs/eeg2text-s7c-lemma-760608.out`)**

| Checkpoint | Train CE | Train EEG–EEG | Val CE | Val acc | Val bal-acc |
| ---------- | -------- | ------------- | ------ | ------- | ----------- |
| Epoch 1 | 3.92 | 4.36 | 3.91 | 4.01% | 1.99% |
| **Best (epoch 13)** | 3.82 | 4.20 | 3.93 | **4.61%** | **2.20%** |
| Epoch 30 | 3.80 | 4.17 | 3.92 | 4.31% | 1.87% |

Chance CE ≈ log(50) = 3.91. Chance 64-way SupCon ≈ log(63) = 4.14. Both losses **stayed at chance**. τ fell 13.9 → 9.3 (temperature up). Not a successful unfreeze.

**Held-out (best checkpoint)**

| Split | Acc | Bal-acc | Macro-F1 | Top-5 | Majority acc | Length bal-acc |
| ----- | --- | ------- | -------- | ----- | ------------ | -------------- |
| train | 4.20% | 2.13% | 0.0035 | 20.0% | 5.30% | 1.71% |
| val | 4.61% | **2.20%** | 0.0034 | 19.3% | **5.92%** | 1.70% |
| test | 3.65% | 2.16% | 0.0030 | 19.8% | 5.23% | 1.72% |

Macro-F1 ≈ 0: the head collapsed to one/two classes. Val acc is still below majority.

### Conclusions

- **FAIL**, and a weak falsifier of “unfrozen EEGNet can learn words”: lr 1e-5 did not move either loss. Do not read 7c as a thorough unfreeze.
- The clean lexical FAILs remain **7 and 7b**. Sentence-level EEG–EEG identity (z-AUROC 0.69) is still not lemma identity.
- Park closed-vocab lemma CE, SBERT-lemma retrieval, and word-level late-interaction CLIP.

### Next steps

1. Frozen occurrence z-AUROC (no training) → **Occurrence probe** (FAIL, z-AUROC 0.536).
2. Do **not** keep lemma CE (MLP head, V=20, more epochs at 1e-5). Still parked.
3. Optional CLIP-head ablation → **Stage 8** (FAIL, val R@1 0.45%).
4. Occurrence EEG–EEG **alone** at lr 1e-4 is not justified after the frozen occurrence FAIL: tokens are not aligned to start with.

---

## Occurrence probe — frozen EEGNet word tokens (after Stage 7c)

### Goal

Forward-only. No training, no CLIP, no lemma CE. Test whether frozen EEGNet **word tokens** align across subjects at the same `(sentence_index, word_index)`.

```
AUROC = P( cos(z_{s,t}^{subj A}, z_{s,t}^{subj B})
         > cos(z_{s,t}^{A}, z_{s',t'}^{B}) )
```

Harder negative: same sentence, **different** word. Chance = 0.5. Gate: held-out-subject z-AUROC ≥ 0.65 (same bar as the sentence mean-pool probe).

If ~0.5, pooling is what creates the 0.69 sentence tag (`z_{s,t} ≈ c_s + n_{s,t}`, and `n` drowns word identity). If ~0.69, instances align and still failed as lemmas.

### Setup

- Job `760650` on `s-004` (~12 min; 19:24–19:36 IDT 2026-08-16), `sbatch_probe_occurrence.sh`
- Script: `scripts/probe_occurrence_signal.py`
- EEGNet: `checkpoints/eegnet_probe/best.pt` (**frozen**; per-trial z-score on tokens)
- Report: `reports/probe_occurrence.json`
- 76,866 word tokens from 5,986 recordings
- Primary split: `held_out_subjects` val+test people `YFS, YMD, YRH, YSL, YTL` (same sentences, new people)

### Result — **FAIL**

| Split | n tokens | z-AUROC vs other slots | z-AUROC vs same-sentence other word | NN@1 vs chance |
| ----- | -------- | ---------------------- | ----------------------------------- | -------------- |
| all | 76866 | 0.531 | 0.502 | 0 / 0.017% |
| **held-out subjects (primary)** | 22934 | **0.536** | **0.501** | 0 / 0.017% |
| held-out sentences (`within_subject` val+test) | 18236 | 0.532 | 0.501 | 0.075% / 0.071% |

Same-occurrence cosine after subject z-score is **0.034** vs **−0.000** for different slots — a tiny gap, not 0.69. vs same-sentence other-word is **chance**. NN@1 is ~0.

### Conclusions

- Word tokens do **not** align across subjects. Sentence mean-pool (z-AUROC 0.688) is the SNR trick of averaging `T` noisy tokens, not evidence of word identity.
- `z_{s,t} ≈ c_s + n_{s,t}`. EEGNet was trained on **means**, not `(s,t)`. Stages 7 / 7b failed because the token is not a lemma vector.
- Do not train occurrence EEG–EEG at higher lr to “create” word identity from this encoder. The frozen tokens are already near chance.

---

## Token-graph GAT probe (reading-order, frozen EEGNet)

### Goal

Keep frozen EEGNet tokens. Put a **bidirectional reading-order chain** on `word_index` order, mix with GAT, attention-pool, train **sentence** EEG–EEG SupCon (same `sentence_index`, 16×2). No CLIP / SBERT. No new edge types.

This is not electrode GAT (EEGNet already mixes channels). `--mixer transformer` exists in `scripts/train_token_graph_probe.py` and was **not** run: CLIP already used a Temporal Transformer on these tokens.

Bar: held-out sentence z-AUROC ≥ 0.65 **and** beat frozen mean-pool (**0.688**) by ≥ **0.01**. Passing 0.65 without beating mean-pool only restates the EEGNet probe.

### Setup

- Job `760726` on `s-004` (~17 min; 20:43–21:00 IDT 2026-08-16), `sbatch_probe_token_graph.sh`
- Script: `scripts/train_token_graph_probe.py`
- EEGNet: `checkpoints/eegnet_probe/best.pt` (**frozen**)
- Checkpoint: `checkpoints/token_graph_probe/best.pt` (best held-out z-AUROC at **epoch 14**)
- Report: `reports/probe_token_graph.json`
- Split: `within_subject` (same as the 0.688 probe): train 4493 / val 894 / test 599
- Mixer: GAT, 2 layers, 4 heads, attention pool; **83,585** trainable params
- Edges: bidirectional left-to-right word-order chain (not scanpath)

### Metrics

**Training (`logs/eeg2text-tokengat-760726.out`)**

| Checkpoint | Train SupCon | Held-out z-AUROC | vs mean-pool 0.6875 |
| ---------- | ------------ | ---------------- | ------------------- |
| Epoch 1 | 3.25 | 0.691 | +0.004 |
| Epoch 11 | 3.21 | 0.693 | +0.005 |
| **Best (epoch 14)** | 3.20 | **0.693** | **+0.005** |
| Epoch 15 | 3.19 | 0.692 | +0.004 |

Curve is 0.688–0.693 from epoch 1. Mean-pool baseline on the same held-out split: z-AUROC **0.6875**, NN@1 2.48% vs chance 1.15%.

**Held-out token-graph (best checkpoint)**

| View | z-AUROC | NN@1 vs chance |
| ---- | ------- | -------------- |
| mean-pool baseline | 0.6875 | 2.48% / 1.15% |
| GAT + attention pool | **0.6929** | 2.61% / 1.15% |
| Δ | **+0.0054** | — |

`beats_mean_pool_baseline`: **false**.

### Conclusions

- **FAIL as a mixer.** GAT does not add sentence identity beyond mean-pool. Epoch 1 already at 0.691; 15 epochs of mixing do not climb.
- Do **not** CLIP on token GAT. Do **not** run `--mixer transformer` as a probe (that is Stage 4–6’s Temporal Transformer).
- Do not add new edges or edge features to chase +0.005.

---

## Stage 8 — Mean-pool MLP projector + unique-text CLIP

### Goal

Last unused **sentence CLIP head** ablation from Stage 6: skip Temporal Transformer + Q-Former. Frozen EEGNet word tokens → length-masked mean → small MLP `128→256→768` → unique-text CLIP vs SBERT.

Gate: val R@1 clearly above Stage 6’s **0.67%** (~6/894). If still ~6 hits (or fewer), the sentence head is ruled out. EEGNet stayed **frozen** so this tests the head, not another unfreeze (Stage 6 already unfroze EEGNet under TT+Q-Former and stayed at 6 hits).

```
word EEG → per-trial z-score → EEGNet 128-d (frozen) → subject z-score
  → mean-pool over T words → MLP 128→256→768 → CLIP vs frozen SBERT
```

### Setup

- Train+eval: `sbatch_train_meanpool_mlp.sh`, job `760756` on `s-004` (~27 min; 22:04–22:31 IDT 2026-08-16)
- Checkpoint: `checkpoints/stage_8/best.pt` (best val R@1 at **epoch 6**)
- Summary: `checkpoints/stage_8/last_run.json`
- Log: `logs/eeg2text-s8-mlp-760756.out`
- Flags: `--eegnet --mean-pool-mlp --freeze-eegnet --unique-text-clip` (16×2), `within_subject`, seed 42
- Trainable: **230,401** (MLP + `logit_scale`); EEGNet 25,440 frozen; GAT/TT/Q-Former **not constructed**
- Split: train 4493 / val 894 / test 599 (same as Stages 4–6)

### Metrics

**Training**

In-batch chance is 1/16 ≈ 6.25% (unique texts). Full-pool val chance is 1/894 ≈ 0.11%.

| Checkpoint | Train loss | Train batch top-1 | Val loss | Val batch top-1 | Val retrieval@1 | τ |
| ---------- | ---------- | ----------------- | -------- | --------------- | --------------- | -- |
| Epoch 1 | 3.03 | 11.5% | 3.09 | 10.8% | 0.3% | 14.2 |
| **Best (epoch 6)** | 2.66 | 27.5% | 3.11 | 9.8% | **0.45%** | 15.2 |
| Epoch 15 | 2.37 | 39.4% | 3.16 | 10.9% | 0.2% | 17.4 |

Best val R@1 **0.45% (4/894)**. Worse than Stages 4–6 (**0.67%**, 6/894). Train batch top-1 rises; val R@1 never does. Less train memorization than Stage 5 (39% vs 84%) because the head is smaller.

**Test N=599 (`evaluate.py` at end of the same job)**

Honest gallery: 599 EEG vs 599 text rows. Chance top-1 = 1/599 ≈ 0.17%. Unique-text gallery: 599 queries vs **35** sentences; chance = 1/35 ≈ 2.86%. Do **not** scorecard `--dedupe-texts`.

| Condition | full top-1 | full top-5 | full MRR |
| --------- | ---------- | ---------- | -------- |
| Honest (no dedupe) | **0.67% (4/599)** | 1.50% | 0.020 |
| Unique-text gallery (N=35) | 5.18% (31/599) | 22.4% | 0.164 |

Unique-text 5.18% is above 2.86% chance and is still not retrieval. Pool-10 honest top-1 was 16.5% (~1.7× chance on a 10-way draw).

### CLIP stages at a glance (honest test, no dedupe)

| Stage | Head | Val R@1 best | Test full top-1 | Test full top-5 | Test MRR |
| ----- | ---- | ------------ | --------------- | --------------- | -------- |
| 3 CNN+GAT | TT+Q-Former | 0.56% | 0.17% (chance) | 1.00% | 0.018 |
| 4 frozen EEGNet | TT+Q-Former, diagonal CLIP | 0.67% | 0.50% | **3.51%** | 0.028 |
| 5 unique-text, frozen | TT+Q-Former | 0.67% | 0.33% | 1.50% | 0.020 |
| 6 unique-text, unfrozen | TT+Q-Former | 0.67% | **0.83%** | 2.50% | 0.028 |
| **8 unique-text, frozen** | **mean-pool MLP** | **0.45%** | **0.67%** | 1.50% | 0.020 |

### Conclusions

- **FAIL.** Mean-pool + MLP did not beat TT+Q-Former. The sentence CLIP head is **ruled out**.
- `c_s` still does not point at SBERT. Four test hits is noise on a 0–5 count (Stage 6 had five).
- Unfreezing EEGNet under this MLP is not a new hypothesis: Stage 6 already unfroze under the stronger head and stayed at 6 val hits.
- Stop sentence-level CLIP variants (more epochs, more InfoNCE tricks, `--dedupe-texts` as the scorecard).

---

## Sentence-properties probe of the 0.69 tag

### Goal

What is `c_s`? Linear-map frozen EEGNet **mean-pool 128-d** (same object as the 0.688 EEG–EEG probe: `encode_word_locked_batch`, no extra per-trial z on the sentence vector, `within_subject` held-out sentences) onto cheap sentence properties.

If length/time/count explain sentence identity, `c_s` is a bag statistic. If those fail **and** residualizing them leaves AUROC ~0.69, it is leftover instance ID, not meaning. SBERT-PC1 tests a coarse semantic axis (PCA fit on **train** unique texts only).

Properties: `n_words`, `n_chars`, content-word count (NOUN/VERB/ADJ), mean log frequency (train-corpus unigram; `wordfreq` not installed), total TRT / mean FFD from ZuCo mats, SBERT PCA-1.

Scalar identity AUROC uses `sim = −|v_i − v_j|`. Unique-per-sentence scalars (`n_chars`, SBERT-PC1) get AUROC near 1 **without EEG** — that is a property of the label, not of the 128-d. The EEG→property map is the ridge R² / Pearson. The test of “is `c_s` length?” is **residual** EEG–EEG AUROC after regressing the 128-d onto those properties.

### Setup

- Job `760764` on `s-004` (~19 min; 22:20–22:38 IDT 2026-08-16), `sbatch_probe_sentence_properties.sh`
- First submit `760755` crashed on empty ZuCo word structs (padded sentence slots are HDF5 datasets, not groups); loader now skips those (199 empty slots / 6083 structs).
- Script: `scripts/probe_sentence_properties.py`
- EEGNet: `checkpoints/eegnet_probe/best.pt` (**frozen**)
- Report: `reports/probe_sentence_properties.json`
- Split: `within_subject` train 4493 / val 894 / test 599 (held-out n=1493, 87 texts)
- RidgeCV on subject-z-scored 128-d; dummy = train mean

### Metrics

Held-out EEG–EEG z-AUROC **0.6875**, NN@1 3.42% vs chance 1.15% (matches the original probe). SBERT-PC1 explains **4.6%** of train unique-text SBERT variance.

**Ridge: subject-z-scored 128-d → property**

| Property | Held-out Pearson | Held-out R² | Test R² | Scalar ID AUROC (no EEG) |
| -------- | ---------------- | ----------- | ------- | ------------------------ |
| n_words | 0.30 | 0.07 | **−0.06** | **0.723** |
| n_chars | 0.24 | 0.01 | −0.13 | 0.996 |
| n_content_words | 0.23 | 0.04 | −0.00 | 0.749 |
| mean_log_freq | 0.03 | −0.43 | −0.24 | 0.645 |
| total_trt | 0.30 | 0.09 | −0.02 | 0.614 |
| mean_ffd | 0.10 | 0.00 | 0.01 | 0.505 |
| sbert_pc1 | 0.25 | 0.04 | −0.08 | 1.000 |

`n_words` **without EEG** already beats EEG–EEG (0.72 vs 0.69). `n_chars` / SBERT-PC1 scalar AUROCs are uniqueness artifacts.

**Residual EEG–EEG** (held-out z-AUROC after removing properties from 128-d)

| Residualize | z-AUROC | Δ vs 0.6875 |
| ----------- | ------- | ----------- |
| n_words | **0.6856** | **−0.002** |
| cheap props (no SBERT) | 0.661 | −0.027 |
| those + SBERT-PC1 | 0.654 | −0.033 |

### Conclusions

- Length is a **better independent sentence ID than EEG**. EEG has only a weak bag-size / total-time axis (r ≈ 0.3, test R² negative). Frequency and mean FFD are not linearly there. SBERT-PC1 is not linearly readable (held-out R² 0.04; test R² negative).
- `c_s` is **not** “mostly n_words.” Residualizing length leaves z-AUROC **0.686**. Residualizing all cheap props + PC1 leaves **0.654**. Most of the 0.69 tag survives.
- That leftover is still not SBERT / lemma / word identity (Stages 4–8 and 7 / occurrence). It is a person-invariant sentence instance tag plus a weak length/time correlation.
- Warranted: EEG→text from this `c_s` will not work; the 0.69 number was never a semantics number. Not warranted: “raw EEG has no N400 / no semantics.” This encoder was trained on sentence means; tokens are `c_s + noise`.

### Next steps

1. Stop sentence CLIP, token GAT, lemma CE, and more cheap-property axes on this 128-d.
2. Do not treat residual 0.65 as a reason to CLIP again — it failed to map to SBERT when the AUROC was 0.69.
3. If anything else is trained, it needs a **different object** than mean-pooled EEGNet sentence identity (not another head on `c_s`). Word-level late-interaction, SBERT-lemma retrieval, and electrode GAT remain parked.

Those CLIP/lemma/GAT paths stayed parked. What ran next was **split-half RSA of `c_s` vs SBERT**, then **EEGNet finetunes** that try to push the 128-d toward SBERT geometry without another CLIP head.

---

## Split-half RSA of the 0.69 tag vs SBERT

### Goal

Ask whether mean-pool EEGNet 128-d (`c_s`) has **SBERT sentence geometry**, not just cross-subject identity. Identity AUROC (0.69) only says same-sentence pairs outrank different-sentence pairs. RSA asks whether the *pattern* of which sentences are close matches SBERT.

Protocol (frozen EEGNet, no CLIP):

1. Encode all word-locked recordings; **subject-z-score** the 128-d (same object as the 0.688 probe).
2. Gallery = sentence indices present for **all 18 subjects**.
3. Random **9/9 subject splits** × 50. Group prototype = mean z in that group, L2-normalized.
4. Cosine RDMs `R^A`, `R^B` (EEG) and `R^t` (frozen `all-mpnet-base-v2`). Spearman of upper triangles:
   - **ρ_reliability** = `vec(R^A)` vs `vec(R^B)`
   - **ρ_semantic** = EEG vs SBERT (groups A and B separately)
5. Later runs also report **train-only** vs **held-out-only** submatrices of those RDMs (EEGNet `within_subject` seed 42), plus 5,000 sentence-label permutations.

### Setup

- Job `761687` (`sbatch_rsa_split_half.sh`), ~11 min (11:30–11:41 IDT 2026-08-17)
- EEGNet: `checkpoints/eegnet_probe/best.pt` (**frozen**)
- Report: `reports/rsa_split_half.json`
- Gallery (this first run): **128** all-18 **indices** (125 unique strings; duplicates **not** merged). 8,128 pairs.
- Later RSA jobs merge duplicate strings into one EEG item (125 texts, 7,750 pairs). Numbers below are the unmerged first run unless noted.

### Result

| Gallery | n | ρ_reliability | ρ_semantic A / B |
| ------- | - | ------------- | ---------------- |
| all (128 indices) | 50 splits | **0.753 ± 0.042** [0.741, 0.765] | **0.078 / 0.076** [0.075–0.082 / 0.073–0.080] |
| train indices | 98 | 0.736 ± 0.043 | 0.077 / 0.075 |
| held-out indices | 30 | 0.788 ± 0.069 | **0.061 / 0.064** |

Reliability is high: two independent 9-subject groups reconstruct the same EEG similarity structure. Semantic RSA is a **small but positive** Spearman (~0.08). Held-out sentences are **weaker** (~0.06), so some of the all-gallery 0.08 is train-set geometry.

Cheap training-time RSA gates later (~0.031 on 10 held-out splits) are **not** this 50-split full-gallery number. Do not compare them directly.

### Conclusions

- `c_s` is a stable **instance geometry** across people (ρ_rel ≈ 0.75). It is only weakly aligned with SBERT.
- This is the scorecard the semantic EEGNet finetunes are trying to move: raise ρ_semantic, especially on **held-out** sentences, without destroying ρ_reliability / z-AUROC.

---

## Semantic EEGNet — from-scratch two-loss (FAIL)

### Goal

Finetune EEGNet so EEG prototype geometry tracks SBERT, while keeping cross-subject identity.

First recipe (in-batch, **random init**):

```
L = L_inv + λ L_sem
```

`L_inv` pulls the 3 views of a sentence to their prototype. `L_sem` is stopgrad KL of in-batch EEG prototype softmax toward SBERT softmax. λ from init gradient norms (r=0.5).

### Setup

- Train: `sbatch_train_eegnet_semantic.sh`, job `761735` (~20 min; 13:11–13:31 IDT)
- RSA of that checkpoint: job `761799` (wrote `reports/rsa_split_half_semantic.json`, later **overwritten** by the α=0.25 warm-start RSA)
- **Did not load** `eegnet_probe/best.pt` (`--checkpoint` skipped training; there was no `--eegnet-init` yet)
- Batch 12 sentences × 3 subjects; lr **1e-3**; τ^E=0.07; τ^T auto **0.05**; λ=**0.044**
- Checkpoint dir `checkpoints/eegnet_semantic/` (this FAIL was later overwritten by the warm-start run)

### Result — **FAIL**

| Epoch | Held-out z-AUROC | Held-out proto–SBERT Spearman |
| ----- | ---------------- | ----------------------------- |
| 1 | 0.551 | 0.031 |
| **7 (best RSA)** | 0.528 | **0.034** |
| 15 | 0.523 | 0.033 |

Final probe: held-out z-AUROC **0.528** (chance). RSA job `761799` on those weights: ρ_reliability **0.483 ± 0.056**, ρ_semantic 0.090 / 0.085. Identity collapsed; the “semantic” Spearman is not usable without reliability.

### Conclusions

- Training semantic KL **from scratch** wipes the 0.69 tag. Do not read 0.09 RSA here as a win.
- The ~0.695 in `probe_token_graph.json` is **GAT on frozen EEGNet**, not a better EEGNet. Best mean-pool remains `eegnet_probe/best.pt` (z-AUROC **0.6875**).

### Next steps

Warm-start from that probe, drop the two-loss / λ balancer, use one mixture-KL, select checkpoints on a Pareto of (ρ_rel, ρ_sem, z-AUROC).

---

## In-batch mixture-KL, warm-start (α=0.25 and α=0.5)

### Goal

Load the 0.69 probe. One loss: for query `z_{i,u}`, leave-subject-`u` prototypes of the **other ~11 batch sentences** form `p`; teacher is

```
q_ii = 1 − α
q_ij = α · softmax_{k≠i}(cos(t_i, t_k) / τ^T)   (j ≠ i)
L = mean KL(q || p)
```

`p` uses CLIP `cos / τ^E` (not `τ^E · cos`). Epoch 0 is printed before any step. `best.pt` = Pareto member with highest z-AUROC, then ρ_sem, then ρ_rel. If later epochs are dominated, keep the loaded 0.69 weights.

### Setup

Shared: `--eegnet-init checkpoints/eegnet_probe/best.pt`, lr **1e-4**, 12×3, 15 epochs, τ^E=0.07, τ^T=0.05, Pareto gate (10 held-out 9/9 splits).

| Run | Job | α | Checkpoint | RSA job |
| --- | --- | - | ---------- | ------- |
| mix-KL in-batch | `761883` (~13 min; 14:09–14:22) | **0.25** | `checkpoints/eegnet_semantic/best.pt` (overwrites the from-scratch FAIL) | `761905` → `reports/rsa_split_half_semantic.json` |
| mix-KL in-batch | `761894` (~24 min; 14:30–14:54) | **0.50** | `checkpoints/eegnet_semantic_alpha0_5/best.pt` | `761946` → `reports/rsa_split_half_semantic_alpha0_5.json` |

RSA gallery from here on: **125 unique texts** (3 duplicate strings merged). Train 95 / held-out 30. Permutations 5,000 (all-gallery).

### Training (Pareto picked epoch 15 both times)

Epoch 000 is the loaded probe: z-AUROC **0.6875**, gate ρ_rel 0.901, gate ρ_sem 0.031.

| | α=0.25 | α=0.50 |
| - | ------ | ------ |
| Best epoch | 15 | 15 |
| Held-out z-AUROC | **0.706** | 0.697 |
| Gate ρ_reliability | 0.919 | 0.911 |
| Gate ρ_semantic | 0.0315 | 0.0315 |

α=0.5 spent epochs 1–4 *below* init z-AUROC; α=0.25 rose from epoch 1.

### Full RSA (50 splits, merged 125 texts)

| Checkpoint | ρ_reliability | ρ_semantic A / B | train sem A/B (n=95) | held-out sem A/B (n=30) |
| ---------- | ------------- | ---------------- | -------------------- | ----------------------- |
| Probe (unmerged 128; job `761687`) | 0.753 | 0.078 / 0.076 | 0.077 / 0.075 | 0.061 / 0.064 |
| mix-KL α=0.25 | **0.776 ± 0.041** | 0.086 / 0.086 | 0.088 / 0.088 | 0.066 / 0.066 |
| mix-KL α=0.50 | 0.753 ± 0.038 | **0.089 / 0.088** | 0.089 / 0.088 | 0.069 / 0.069 |

All-gallery semantic permutation p=0.0002 on both finetunes (null mean ~0). The α=0.5 semantic bump vs α=0.25 is **~0.003** with SD ~0.01; CIs overlap. Reliability **dropped back** to the probe.

### Conclusions

- Warm-start + mixture-KL **does not collapse** identity (unlike from-scratch).
- α=0.25 is the better in-batch run: z-AUROC 0.688 → **0.706**, ρ_rel 0.753 → **0.776**, semantic only +0.008 on the mixed gallery. Held-out semantic stays **~0.066**.
- α=0.5 puts more mass on SBERT neighbors, weakens the same-sentence positive, and does **not** buy a real semantic win.
- In-batch `p` only sees ~11 other sentences. Next: compare `z̄_i` to a **global** train-text bank.

---

## Global EMA bank mixture-KL

### Goal

Same `q_mix = (1−α)δ_i + α q^sem`, but `q^sem` and `p` are over **all N train texts** (N=257), not the batch.

- Frozen SBERT: `q^sem_ij = softmax_{k≠i}(cos(t_i,t_k)/τ^T)`
- EEG bank `m_j ∈ R^{128}`: init = mean train embedding per unique text from the 0.69 probe; EMA `m_i ← normalize(β m_i + (1−β) stopgrad(z̄_i))`, β=0.99
- Query `z̄_i` = L2-normalized **mean of the 3 subject views** in the batch
- `p_i = softmax_j(cos(z̄_i, m_j) / τ^E)`, j=1…N (includes j=i)
- Gradients only through `z̄_i`. Pareto gate unchanged.

### Setup

| Run | Job | α | Checkpoint | RSA |
| --- | --- | - | ---------- | --- |
| global mix-KL | `762190` (~18 min; 18:30–18:47) | 0.50 | `checkpoints/eegnet_semantic_alpha0_5_2/` | none |
| global mix-KL | `762194` (~20 min; 18:52–19:11) | **0.25** | `checkpoints/eegnet_semantic_global/` | `762899` → `reports/rsa_split_half_semantic_global.json` |

τ^T scan is **global** N-way (target 0.5 log(N−1)); still picks **0.05**. Warm-start `eegnet_probe/best.pt`, lr 1e-4, 12×3, 15 epochs.

RSA job `762899` is the first with **first-class train vs held-out** printout and **separate** 5,000-label permutation tests on each gallery.

### Metrics

**α=0.25 global (primary)** — Pareto epoch **15**, held-out z-AUROC **0.703**.

| Gallery | ρ_reliability | ρ_semantic A / B | perm p (sem A / B) |
| ------- | ------------- | ---------------- | ------------------ |
| all (125 texts) | **0.847 ± 0.028** | 0.090 / 0.090 | 0.0002 / 0.0002 |
| train (95) | 0.837 ± 0.034 | **0.097 / 0.095** | 0.0002 / 0.0002 |
| **held-out (30)** | 0.860 ± 0.038 | **0.062 / 0.068** | **0.087 / 0.071** |

**α=0.50 global** — Pareto epoch 14, held-out z-AUROC **0.698**. No 50-split RSA. Same pattern as in-batch α=0.5: weaker identity than α=0.25, gate ρ_sem still 0.032.

### Conclusions

- Global bank **tightens instance geometry** a lot (ρ_rel 0.78 → **0.85**) and lifts **train** semantic RSA to ~0.096.
- **Held-out semantic RSA does not move** (0.062 / 0.068 vs probe 0.061 / 0.064) and is **not** clearly above the permutation null (p≈0.07–0.09).
- The all-gallery 0.090 is mostly **train-text** alignment. The loss can see those 257 texts; it cannot see held-out sentences.
- z-AUROC 0.703 is slightly below in-batch α=0.25 (0.706). Reliability vs identity-AUROC can trade.

---

## ListNet ranking over the global bank

### Goal

Separate run (`--listnet`), **do not overwrite** mixture-KL checkpoints. Same EMA bank and `z̄_i` vs `m_j`, **no** `(1−α)δ_i`:

```
q_i = softmax_j(cos(t_i, t_j) / τ^T)     # full N, diagonal included
p_i = softmax_j(cos(z̄_i, m_j) / τ^E)
L   = mean_i KL(q_i || p_i)
```

Listwise ranking: if SBERT ranks j above k, EEG softmax should too. Self-sim `cos(t_i,t_i)=1` still puts mass on `m_i`.

### Setup

- Train: `sbatch_train_eegnet_ranking.sh`, job `763373` (~20 min; 08:36–08:56 IDT 2026-08-18)
- RSA: `sbatch_rsa_split_half_ranking.sh`, job `763408` (checkpoint is epoch **0** = the 0.69 probe)
- Checkpoint: `checkpoints/eegnet_ranking/best.pt`
- τ^T scan on **full** softmax (diagonal on): picks **0.20** (τ=0.05 was collapsed, H=0.01)

### Result — **FAIL as a finetune** (Pareto kept epoch 0)

| Epoch | Held-out z-AUROC | Gate ρ_rel | Gate ρ_sem |
| ----- | ---------------- | ---------- | ---------- |
| **0 (saved)** | **0.6875** | 0.901 | 0.0312 |
| 1 | 0.685 | 0.898 | 0.0314 |
| 15 | 0.669 | 0.883 | 0.031 |

Every later epoch is worse on z-AUROC and reliability; semantic gate never rises. `best.pt` **is** `eegnet_probe/best.pt`. RSA of that file matches the merged-gallery probe (ρ_rel **0.758**, sem 0.087 / 0.085; held-out sem **0.061 / 0.064**).

### Conclusions

- Matching SBERT ranks **without** an explicit same-sentence mixture **erodes** the identity tag and does not help semantics.
- Keep mixture-KL (α=0.25) if anything is kept; do not ship ListNet weights.

---

## Mix-KL with BERT-L12 teacher (ZuCo 2.0)

### Goal

Same global mix-KL recipe as α=0.25 on ZuCo 2.0, with the teacher RDM from BERT-base uncased layer 12 (mean of non-special tokens) instead of MPNet.

### Setup

- Train: `sbatch_train_eegnet_semantic_bert_l12.sh`, job `769697` (~28 min; 16:47–17:14 IDT 2026-08-20)
- RSA: `sbatch_rsa_split_half_semantic_bert_l12.sh`, job `769910`
- Checkpoint: `checkpoints/eegnet_semantic_bert_l12/best.pt` (Pareto epoch **15**)
- Init: frozen `eegnet_probe/best.pt`; α=0.25; τ^T scan picked **0.05**
- Isolation: does not overwrite `eegnet_probe` or `eegnet_semantic_global`

### Metrics

Cheap gate ρ_sem stayed ~0.015–0.018. 50-split RSA (125 merged texts; held-out 30):

| Teacher RDM | All-gallery ρ_sem | Held-out 30 ρ_sem | Held-out p (one-sided) |
| ----------- | ----------------- | ----------------- | ---------------------- |
| BERT-L12 (trained against) | 0.114 / 0.113 | **0.160 / 0.161** | 0.0008 |
| MPNet (cross-space) | 0.088 / 0.087 | 0.064 / 0.068 | ≈0.08 / 0.08 |

Held-out z-AUROC **0.702**; split-half ρ_rel **0.845**.

### Conclusions

- Identity matches other mix-KL runs (z-AUROC 0.702, ρ_rel 0.845).
- Alignment to **BERT-L12** on the 30 held-out sentences is 0.160, above the permutation null.
- Alignment to **MPNet** on those same 30 sentences is 0.064 / 0.068, in the same range as MPNet-teacher mix-KL (0.062 / 0.068, p≈0.08).

---

## Semantic EEGNet at a glance

Cheap gate ρ_sem (~0.031) omitted — use 50-split RSA. Sem columns are vs **MPNet** unless noted.

| Encoder | Held-out z-AUROC | RSA ρ_rel | RSA sem (all) | RSA sem (held-out 30) |
| ------- | ---------------- | --------- | ------------- | --------------------- |
| Mean-pool probe `eegnet_probe` | 0.688 | 0.753* | 0.078* | 0.061 / 0.064 |
| From-scratch L_inv+λ L_sem | **0.528** | 0.483 | 0.090† | — |
| In-batch mix-KL α=0.25 | **0.706** | 0.776 | 0.086 | 0.066 / 0.066 |
| In-batch mix-KL α=0.50 | 0.697 | 0.753 | 0.089 | 0.069 / 0.069 |
| Global mix-KL α=0.25 | 0.703 | **0.847** | 0.090 | 0.062 / 0.068 (p≈0.08) |
| Global mix-KL α=0.50 | 0.698 | — | — | — |
| ListNet (epoch 0 kept) | 0.688 | 0.758 | 0.087 | 0.061 / 0.064 |
| Global mix-KL BERT-L12 α=0.25 | 0.702 | 0.845 | 0.114 vs L12 / 0.088 vs MPNet | 0.160 vs L12 / 0.064 / 0.068 vs MPNet (p≈0.08) |

\*First RSA used 128 unmerged indices; later rows use 125 merged texts (small difference).  
†Semantic Spearman after identity collapse is not a success.

### Conclusions

- **Identity** can be strengthened (best z-AUROC **0.706** in-batch α=0.25; best ρ_rel **0.847** global α=0.25).
- **Held-out SBERT geometry does not follow.** ~0.06 Spearman on 30 unseen sentences, permutation-ambiguous after the global run. Mix-KL with a BERT-L12 teacher reaches 0.160 vs BERT-L12 on those 30 sentences and 0.064 / 0.068 vs MPNet (p≈0.08).
- Train-gallery semantic RSA moving (global 0.097) is the model fitting texts that appear in `q` / the bank. That is not transfer.
- Do not CLIP on these finetunes expecting SBERT retrieval. The 0.69 tag was never a semantics number; mixture-KL made it a **sharper instance tag**, not a meaning vector.

### Next steps

1. Do not keep ListNet or from-scratch semantic KL. If a semantic EEGNet is used at all, **in-batch or global mix-KL α=0.25** is the only non-collapsed recipe, and it still fails held-out RSA.
2. Do not treat all-gallery ρ_semantic ≈ 0.09 as the headline — report **held-out-only**.
3. Sentence CLIP, lemma CE, token GAT, and SBERT-lemma retrieval stay parked. A different EEG object (not another loss on mean-pool `c_s`) is still the requirement for meaning.

---

## ZuCo 1.0 word-locked cache

### Goal

Build a word-locked NR cache for ZuCo 1.0 Task 2, matching the 2.0 window, and attach `word_texts` so content-word nuisances and text RSA can run.

### Setup

- Preprocess: job `775535` on `s-002` (~3.5 h; 12:00–15:29 IDT 2026-08-23)
- Script: same word-locked pipeline as 2.0; output **only** `datasets/cache_word_locked_zuco1`
- Window: −100..+600 ms, 350 samples @ 500 Hz
- `scripts/attach_word_texts.py` on the 1.0 cache only (2.0 cache untouched)

### Metrics

| | ZuCo 1.0 | ZuCo 2.0 |
| --- | --- | --- |
| Recordings (npz) | **3472** (128 dropped) | 5986 |
| Subjects | 12 (`Z*`) | 18 (`Y*`) |
| EEG tensor | `(T, 105, 350)` | `(T, 105, 350)` |
| `word_texts` | written on all 3472 files | already present |

Raw MATLAB:

- 1.0 `rawData`: `(105, time)` float32
- 2.0: `(time, 105)` float64
- Both releases have **105** electrodes. NR mats have no `chanlocs`. Index identity 1.0 ↔ 2.0 was **not** established.

### Conclusions

- Cache exists and is isolated from 2.0 (`datasets/cache_word_locked` unchanged).
- Electrode **count** matches; electrode **index correspondence** is unproven.

---

## Transfer RSA: 2.0 probe on ZuCo 1.0

### Goal

Encode the 1.0 cache with frozen ZuCo 2.0 `eegnet_probe` (never trained on any 1.0 text) and run the unique-text / partial / split-half RSA stack.

### Setup

- Job `776258` (`sbatch_rsa_zuco1_probe.sh`)
- Checkpoint: `checkpoints/eegnet_probe/best.pt`
- Cache: `datasets/cache_word_locked_zuco1`
- Split: within-subject 0.15 / 0.10, seed 42 on 1.0 `sentence_index`
- Split-half: **6/6** (12 subjects), not 9/9
- Reports: `reports/text_space_diagnostic_zuco1/`, `reports/partial_rsa_eegnet_probe_zuco1/`
- Isolation: no writes to 2.0 `text_space_diagnostic`, `partial_rsa_eegnet_probe`, `stimulus_subset_rsa`, or `cache_word_locked`

Gallery: 189 unique texts (train 144 / held-out 45). Unique strings train 225 / val 45 / test 30.

### Metrics

Split-half ρ_rel **0.231** ± 0.062 (2.0 native probe on 2.0 was ~0.75).

Unique-text RSA (partial-RSA gallery, held-out 45; 5000 label perms):

| Space | Unique held raw | p | Unique held partial |
| ----- | --------------- | - | ------------------- |
| MPNet | 0.045 | 0.200 | 0.028 |
| BERT-L4 | −0.023 | 0.593 | −0.032 |
| BERT-L12 | −0.003 | 0.497 | −0.016 |
| GloVe | 0.018 | 0.396 | 0.020 |
| POS | −0.153 | 0.984 | −0.166 |

`n_content_words` was all zeros on this run (`word_texts` had not been attached yet). `n_words` held RSA 0.052; `n_chars` 0.014.

### Conclusions

- The 2.0 identity tag does not transfer: ρ_rel 0.23 vs ~0.75 on 2.0.
- Held-out semantic RSA is at noise (MPNet 0.045, p=0.20; BERT-L12 and GloVe near 0).

---

## Native ZuCo 1.0 EEGNet probe

### Goal

Train EEG–EEG Supervised Contrastive EEGNet on ZuCo 1.0 only, same recipe as the 2.0 mean-pool probe (15 epochs, 16 texts × 2 views).

### Setup

- Job `780632` on `s-005` (~29 min; 16:43–17:12 IDT 2026-08-25)
- Checkpoint: `checkpoints/eegnet_probe_zuco1/best.pt` only
- Cache: `datasets/cache_word_locked_zuco1` (train 2604 / val 522 / test 346)
- Isolation: does not overwrite `checkpoints/eegnet_probe/`
- Report: `reports/probe_eegnet_zuco1.json`, plots under `reports/eegnet_probe_zuco1/`

### Metrics

Best held-out z-AUROC **0.590** at epoch **13**. Train SupCon stuck near **3.43**.

| Split | n | unique texts | raw AUROC | z-AUROC | verdict |
| ----- | - | ------------ | --------- | ------- | ------- |
| Train | 2604 | 225 | 0.546 | 0.584 | WEAK |
| Held-out val+test | 868 | 75 | 0.550 | **0.590** | **WEAK** |
| All | 3472 | — | 0.548 | 0.584 | WEAK |

Subject-z cosine (held-out): same-sentence-diff-subject **0.082** vs diff-sentence-diff-subject **−0.0005** (gap **0.083**). Raw embeddings collapsed (same-sentence cosine **0.979** vs diff-sentence **0.977**).

ZuCo 2.0 probe (`eegnet_probe`, job `758600`) for the same gate: held-out z-AUROC **0.688**, z-scored cosine gap **0.271**.

Cross-subject NN R@1 held-out (z-scored): 0.021 vs chance 0.013.

### Conclusions

- Native 1.0 identity is **WEAK** (0.590). Train and held-out z-AUROC are almost the same (0.584 vs 0.590).
- The 2.0 probe’s 0.688 / 0.27 cosine gap does not appear on 1.0 under the same loss.

---

## Native ZuCo 1.0 RSA

### Goal

Unique-text, partial, and stimulus-subset RSA with frozen `eegnet_probe_zuco1` on the 1.0 cache (after `word_texts`).

### Setup

- Full stack: job `780823` (`sbatch_rsa_eegnet_probe_zuco1.sh`)
- Held-out-only subsets: job `782961` (part 4 only; 1000 draws of 30 from the **45** held-out texts)
- Reports: `reports/text_space_diagnostic_eegnet_probe_zuco1/`, `reports/partial_rsa_eegnet_probe_zuco1_native/`, `reports/stimulus_subset_rsa_eegnet_probe_zuco1/` (30-of-**189**), `reports/stimulus_subset_rsa_eegnet_probe_zuco1_heldout/` (30-of-**45**)
- Isolation: does not overwrite transfer reports or 2.0 RSA dirs
- Gallery: 189 unique texts (train 144 / held-out 45); unique strings train 225 / val 45 / test 30
- Split-half: 6/6

### Metrics

ρ_rel **0.359** ± 0.065 (transfer 2.0→1.0 was 0.231; 2.0 native ~0.75).

Nuisance RSA (held-out unique-text): `n_words` 0.128, `n_chars` 0.093, `n_content_words` 0.075.

Unique-text RSA on the shared 45 held-out texts (5000 perms):

| Space | Held raw | p | Held partial | Split-half held raw |
| ----- | -------- | - | ------------ | ------------------- |
| MPNet | 0.082 | 0.109 | 0.067 | 0.068 |
| BERT-L4 | 0.051 | 0.309 | 0.054 | 0.058 |
| BERT-L12 | **0.128** | 0.097 | 0.116 | 0.118 |
| GloVe | **0.166** | 0.057 | 0.164 | **0.148** |
| POS | −0.071 | 0.768 | −0.081 | −0.048 |

**30-of-189** (mixes train + held-out texts; 1000 subsets):

| Space | Subset raw mean | p(ρ>0) | Diamond (all 189, 30-index slice) |
| ----- | --------------- | ------ | --------------------------------- |
| MPNet | 0.046 | 0.694 | 0.082 |
| BERT-L4 | 0.149 | 0.926 | 0.051 |
| BERT-L12 | 0.163 | 0.949 | 0.128 |
| GloVe | 0.135 | 0.901 | 0.166 |
| POS | 0.135 | 0.917 | −0.071 |

Win rates vs MPNet (raw): BERT-L12 0.849, BERT-L4 0.804, GloVe 0.773, POS 0.773.

**30-of-45 held-out only** (job `782961`; diamond = RSA on all 45):

| Space | Subset raw mean | 95% | p(ρ>0) | Diamond (45) |
| ----- | --------------- | --- | ------ | ------------ |
| MPNet | 0.081 | [−0.035, 0.205] | 0.918 | 0.082 |
| BERT-L4 | 0.052 | [−0.081, 0.206] | 0.769 | 0.051 |
| BERT-L12 | 0.129 | [0.004, 0.253] | **0.980** | 0.128 |
| GloVe | **0.165** | [0.033, 0.302] | **0.994** | 0.166 |
| POS | −0.069 | [−0.223, 0.073] | 0.172 | −0.071 |

Win rates vs MPNet (raw / partial): GloVe **0.799 / 0.849**, BERT-L12 **0.716 / 0.713**, BERT-L4 0.385 / 0.441, POS 0.037 / 0.043. POS vs GloVe 0.003.

Promising spaces for linear mapping (val ρ rule): MPNet, BERT-L12. Ridge/PLS train–test RSA gaps on MPNet were small (~0.01); BERT-L12 Ridge gaps were 0.17–0.25.

### Conclusions

- Native 1.0 reliability (0.359) is above transfer (0.231) and well below 2.0 (~0.75).
- On held-out 1.0 texts, GloVe and BERT-L12 sit above MPNet (subset means 0.165 and 0.129 vs 0.081; GloVe p(ρ>0)=0.994). POS is at or below zero once train texts are excluded.
- Full-gallery 30-of-189 overstated POS (mean 0.135) because those draws include train texts; 30-of-45 does not.

---

## Combined ZuCo 1.0 + 2.0 EEGNet probe

### Goal

One EEGNet on both caches, with a **global unique-text split** so the same `sentence_text` string is never train in one release and held-out in the other. Loss is the mean of per-dataset SupCon.

### Setup

- Split: `scripts/global_text_split.py` — union of unique `sentence_text`, seed 42, val 0.15 / test 0.10. Empty texts get unique `__empty__:` keys.
- Train: `scripts/train_eegnet_probe_combined.py`, `sbatch_probe_eegnet_combined.sh`
- Shared EEGNet (25,440 params), per-trial z-score, then 16×2 unique-text EEG–EEG SupCon
- `L = 0.5 L_1.0 + 0.5 L_2.0`
- Gate: mean of held-out z-AUROC on 1.0 and 2.0
- Job `783077`: GPU OOM with both dataset graphs live
- Fix: sequential `0.5 L_1.backward()` then `0.5 L_2.backward()`, then one AdamW step
- Job `783106` on `s-005`: success (~14 min; 16:05–16:19 IDT 2026-08-26)
- Isolation: `checkpoints/eegnet_probe_combined/`, `reports/eegnet_probe_combined/`, `reports/probe_eegnet_combined.json`
- `encode_word_locked_batch(..., apply_per_trial_zscore=False)` default stays off so older probes are unchanged

### Split counts

| | Count |
| --- | --- |
| Unique texts (union) | 594 (train 446 / val 89 / test 59) |
| Overlap strings (in both releases) | 50 |
| Recordings | 9458 (1.0: 3472 / 2.0: 5986) |
| Subjects | 12 Z* + 18 Y* |

Recordings by dataset × split: 1.0 train/val/test 2563 / 533 / 376; 2.0 4603 / 839 / 544.

### Metrics

Best mean held-out z-AUROC **0.6205** at epoch **15**.

| Dataset | Held-out z-AUROC | verdict | ρ_rel (6/6 or 9/9) | LOO unique-text R@1 (chance) | z-scored cosine gap |
| ------- | ---------------- | ------- | ------------------ | ---------------------------- | ------------------- |
| 1.0 | **0.570** | WEAK | 0.403 | 0.0154 (0.0128), gallery 78 | 0.076 |
| 2.0 | **0.671** | PASS | 0.864 | 0.0304 (0.0123), gallery 81 | 0.234 |
| mean gate | **0.621** | | | | |

Native single-dataset probes: 1.0 z-AUROC 0.590, 2.0 0.688.

1.0 raw embeddings remain collapsed (same-sentence cosine ~0.968 vs diff ~0.965). 2.0 raw AUROC 0.630.

### Conclusions

- Joint training does not lift 1.0 above WEAK (0.570 vs native 0.590).
- 2.0 stays PASS (0.671 vs native 0.688); ρ_rel 0.864.
- The global string split is in force for later CLIP (50 overlapping sentences share a split).

---

## Dual-head CLIP: BERT-L12 + GloVe (combined caches)

### Goal

Map frozen combined-probe word tokens to BERT-L12 (768-d) and GloVe (300-d) sentence banks with two CLIP heads. Fusion weight `w` is chosen on val unique-text R@1.

### Setup

- Job `783183` on `s-004` (~2.1 h; 16:48–18:56 IDT 2026-08-26)
- Scripts: `scripts/dual_head_clip.py`, `scripts/train_clip_bert_glove.py`
- Checkpoint: `checkpoints/clip_bert_glove_combined/best.pt`
- Report: `reports/clip_bert_glove_combined.json`
- EEGNet: **frozen** `eegnet_probe_combined/best.pt` (25,440 params)
- Per-trial z-score → mean-pool z ∈ R^128 → subject z-score (train-only stats, 30 subjects)
- `h_B`: 128→256→768; `h_G`: 128→256→300; two `logit_scale`s
- Trainable heads+τ: 340,526
- Loss: `L = L_BERT + 0.5 L_GloVe`
- Batch: 16 unique texts × 2 views; 223 batches/epoch; 15 epochs
- Same global unique-text split as the combined probe
- `w` grid `{1, 0.75, 0.5, 0.25, 0}` on pooled val unique-text R@1

### Training

Best **mean** val unique-text R@1 **0.0248** at epoch **11** (BERT 0.0313, GloVe 0.0182). Train in-batch top-1 at that epoch: BERT 0.338, GloVe 0.274. Epoch 15 train top-1 BERT 0.403 / GloVe 0.324 while val mean R@1 fell to 0.0208.

Selected **w\* = 1** (BERT-L12 only).

Val unique-text R@1 by `w` (n=1372 queries, gallery 89, chance 0.0112):

| w | R@1 | R@5 | MRR |
| - | --- | --- | --- |
| **1.0** | **0.0313** | 0.117 | 0.096 |
| 0.75 | 0.0211 | 0.130 | 0.093 |
| 0.50 | 0.0190 | 0.112 | 0.088 |
| 0.25 | 0.0168 | 0.084 | 0.078 |
| 0.0 (GloVe only) | 0.0182 | 0.077 | 0.072 |

### Scorecard at w\* = 1 (unique-text gallery, every EEG is a query)

| Split | n / unique | R@1 (chance) | R@5 | MRR |
| ----- | ---------- | ------------ | --- | --- |
| val pooled | 1372 / 89 | 0.0313 (0.0112) | 0.117 | 0.096 |
| val 1.0 | 533 / 46 | 0.0544 (0.0217) | 0.229 | 0.160 |
| val 2.0 | 839 / 49 | 0.0358 (0.0204) | 0.170 | 0.129 |
| test pooled | 920 / 59 | **0.0446 (0.0169)** | 0.167 | 0.130 |
| test 1.0 | 376 / 32 | 0.0771 (0.0312) | 0.269 | 0.190 |
| test 2.0 | 544 / 32 | 0.0680 (0.0312) | 0.281 | 0.188 |

Test pooled R@1 at other `w` (not used for selection): w=0.5 **0.0489**; w=0 0.0402; all vs chance 0.0169.

### Conclusions

- Val fusion never beat BERT-only; GloVe-only val R@1 0.0182 vs chance 0.0112.
- Test pooled unique-text R@1 is 0.0446 vs chance 0.0169 (~2.6×). Per-dataset test galleries of 32 texts: 1.0 0.077 vs 0.031; 2.0 0.068 vs 0.031.
- Train in-batch top-1 kept rising after epoch 11 while val unique-text R@1 did not.

---

## CLIP control evaluation

### Goal

Stage-6-style retrieval controls on frozen dual-head CLIP (`clip_bert_glove_combined/best.pt`, `w*=1`): honest / unique-text / mean-pool galleries, word-order shuffle, Gaussian noise, and 5000 sentence-label permutations.

### Setup

- Job `785320` on `s-005` (~6 min; 12:10–12:16 IDT 2026-08-27). Earlier job `785300` was superseded.
- Script: `scripts/evaluate_clip_bert_glove.py` (`sbatch_eval_clip_bert_glove.sh`)
- Checkpoint: `checkpoints/clip_bert_glove_combined/best.pt` (epoch 11)
- Split: global unique-text **test** (pooled 920 / 59; zuco1 376 / 32; zuco2 544 / 32)
- `w* = 1` locked from CLIP val (BERT-L12 cosine)
- Controls: clean / temporal-shuffle (permute word order in the EEG sequence) / Gaussian σ=0.1 after per-trial z-score
- Galleries: honest (no dedupe) / unique-text / mean-pool by `sentence_text`
- 5000 label permutations on **clean** only
- Isolation: `reports/clip_bert_glove_combined/eval_controls.json`

### Metrics

Clean unique-text (every EEG is a query; chance = 1 / n_unique):

| Scope | n / unique | R@1 (chance) | R@5 | MRR | perm p_top1 |
| ----- | ---------- | ------------ | --- | --- | ----------- |
| pooled | 920 / 59 | **0.0446 (0.0169)** | 0.167 | 0.130 | 0.0002 |
| zuco1 | 376 / 32 | 0.0771 (0.0312) | 0.269 | 0.190 | 0.0002 |
| zuco2 | 544 / 32 | 0.0680 (0.0312) | 0.281 | 0.188 | 0.0018 |

Other galleries, pooled test:

| Gallery | R@1 (chance) | R@5 | MRR | perm p_top1 |
| ------- | ------------ | --- | --- | ----------- |
| honest (920-way) | 0.0022 (0.0011) | 0.014 | 0.015 | 0.0002 |
| unique-text | 0.0446 (0.0169) | 0.167 | 0.130 | 0.0002 |
| mean-pool (59-way) | 0.0678 (0.0169) | 0.254 | 0.182 | 0.015 |

zuco2 mean-pool unique-text R@1 perm p_top1 = 0.074 (n=32; not < 0.05).

Corruptions on unique-text pooled: **temporal_shuffle = clean** (R@1 0.0446 / R@5 0.167 / MRR 0.130). Gaussian σ=0.1: pooled R@1 still 0.0446 (R@5 0.162 / MRR 0.130); zuco2 unique-text 0.0699 vs clean 0.0680.

### Conclusions

- Unique-text pooled R@1 is 2.63× chance and permutation-significant. Honest 920-way is only ~2× chance (0.0022 vs 0.0011).
- Word-order shuffle is a no-op because CLIP z is EEGNet **mean-pool** over words. Gaussian σ=0.1 after z-score does not move unique-text R@1.
- Mean-pool over subjects raises pooled R@1 0.0446 → 0.0678, but the 32-text zuco2 mean-pool top-1 is not permutation-significant.

---

## EEG-input controls (no word-order shuffle)

### Goal

Corrupt the EEG **before** EEGNet (matched-random, length-matched swap, within-word time shuffle, electrode permutation) and compare unique-text retrieval plus z geometry. `length_only` is a length-oracle baseline (expected 1/k_q ties; no jitter).

### Setup

- Job `785441` on `s-005` (~14 min; 13:36–13:50 IDT 2026-08-27)
- Checkpoint / split / `w*=1` same as CLIP control eval
- Corruptions applied to the word-locked tensor before EEGNet
- Swap donors on test: exact_length=0.552, mean\|Δn\|=1.15, same_subject=0.992, diff_text=0.998
- z geometry: 100-rec subset (50/50 1.0 and 2.0), unnormalized EEGNet mean-pool z ∈ R^128; Δ = ‖z_c − z_clean‖ / ‖z_clean‖
- Isolation: `reports/clip_bert_glove_combined/eval_eeg_input_controls.json`, `z_geometry.json`

### Metrics

z geometry (n=100):

| Corruption | mean cos | mean Δ |
| ---------- | -------- | ------ |
| matched_random | −0.009 | 3.34 |
| eeg_swap | −0.084 | 1.59 |
| within_word_time | 0.046 | 2.12 |
| electrode_perm | 0.136 | 2.24 |

Unique-text full-pool R@1 (chance = 1 / n_unique):

| Corruption | pooled 59-way (0.0169) | zuco1 32-way (0.0312) | zuco2 32-way (0.0312) |
| ---------- | ---------------------- | --------------------- | --------------------- |
| clean | **0.0446** | 0.0771 | 0.0680 |
| matched_random | 0.0141 | 0.0160 | 0.0257 |
| eeg_swap | 0.0380 | 0.0585 | 0.0570 |
| within_word_time | 0.0239 | 0.0372 | 0.0294 |
| electrode_perm | 0.0163 | 0.0372 | 0.0239 |
| length_only | **0.491** | 0.755 | 0.526 |

### Conclusions

- Length alone is an order of magnitude stronger than CLIP cosine on the 59-way unique-text gallery (0.491 vs 0.045). Unique-text CLIP is not a length-oracle.
- Destroying spatial structure (matched_random, electrode_perm) drops pooled unique-text R@1 to chance or below. Length-matched EEG swap only mildly hurts (0.038 vs 0.045): residual score is compatible with length / subject / dataset cues that swap preserves.
- Within-word time shuffle sits in between (0.024). Mean-pool EEGNet is more sensitive to electrode identity than to within-word time.

---

## Length-controlled 5-way + Ridge n_words

### Goal

Ask whether CLIP ranking survives when the gallery is length-matched, and how much frozen EEG / CLIP-BERT encodes sentence length.

### Setup

- Job `785839` on `s-004` (~12 min; 15:43–15:55 IDT 2026-08-27)
- Script: length-controlled eval on the same CLIP checkpoint (`w*=1`)
- `n_words` = `len(sentence_text.split())`, not EEG lengths
- **5-way:** true sentence + 4 unique-text distractors; prefer exact n_words, then \|Δn\|=1, then wider rings; chance = 1/5. Length-oracle ranks by −\|n_query − n_j\| in the same gallery.
- **Exact-length variable-k:** gallery = all unique test texts with the same n_words; drop k_q=1; chance = mean 1/k_q (oracle = chance, all same length)
- Pooled test: 59 unique texts; 5-way skipped=0; exact-all dropped 13 singletons (n=754 queries). Exact match in 5-way galleries is rare (6/59 texts).
- RidgeCV: train unique-text prototypes → n_words; eval on val/test unique-text prototypes. Features: EEGNet-128, CLIP BERT pre-L2 (`clip_bert_proj`), CLIP BERT L2 (`clip_bert_l2`)
- Isolation: `reports/clip_bert_glove_combined/eval_length_controlled.json`

### Metrics

Clean unique-text, pooled test:

| Protocol | R@1 | chance | MRR | n | len-oracle R@1 |
| -------- | --- | ------ | --- | - | -------------- |
| 5-way | **0.227** | 0.200 | 0.488 | 920 | 0.485 |
| exact-length (drop k=1) | **0.419** | 0.368 | 0.657 | 754 | 0.368 |

Per-dataset clean unique-text:

| Scope | 5-way R@1 (chance 0.200) | exact R@1 (chance) |
| ----- | ------------------------ | ------------------ |
| zuco1 | 0.253 | 0.554 (0.438, n=184) |
| zuco2 | 0.232 | 0.503 (0.445, n=459) |

Pooled unique-text under EEG-input corruptions:

| Corruption | 5-way R@1 | exact R@1 |
| ---------- | --------- | --------- |
| clean | 0.227 | 0.419 |
| matched_random | 0.216 | 0.411 |
| eeg_swap | 0.216 | 0.395 |
| within_word_time | 0.249 | 0.419 |
| electrode_perm | 0.213 | 0.379 |

Ridge n_words (unique-text prototypes):

| Features | val R² | test R² | test Pearson | test MAE (dummy 8.03) |
| -------- | ------ | ------- | ------------ | --------------------- |
| EEGNet-128 | 0.374 | 0.447 | 0.737 | 5.53 |
| clip_bert_proj | 0.495 | 0.591 | 0.776 | 4.70 |
| clip_bert_l2 | 0.572 | **0.676** | 0.833 | 4.12 |

### Conclusions

- Length-controlled CLIP is only slightly above chance: 5-way 0.227 vs 0.200 (oracle 0.485); exact-length 0.419 vs 0.368. The 59-way unique-text hit (0.045 vs 0.017) is mostly length, not fine semantic ranking.
- Corruptions shrink that small gap toward chance. electrode_perm exact R@1 0.379 vs chance 0.368.
- Frozen EEGNet already encodes length (test R² 0.447). The CLIP BERT head concentrates it further (L2 R² 0.676). Length is in z and is amplified by the BERT projector.

---

## Decoded-length 59-way retrieval

### Goal

If CLIP unique-text R@1 were only decoded length, a Ridge n̂ → −\|n̂_i − n_j\| ranker would match CLIP cosine on the same 59-way gallery.

### Setup

- Job `817044` on `s-004` (~58 min; 06:44–07:42 IDT 2026-08-31)
- Script: `scripts/evaluate_decoded_length_retrieval.py`
- RidgeCV fit on train unique-text prototypes (same features as above), applied to each test EEG query
- Score(i, j) = −\|n̂_i − n_j\|; ties broken as expected uniform among closest n_j
- True-length oracle: n̂ replaced by true n_i on the same gallery
- Isolation: `reports/clip_bert_glove_combined/eval_decoded_length_retrieval.json`

### Metrics

Pooled unique-text 59-way (n=920, chance 0.0169):

| Method | R@1 | vs chance |
| ------ | --- | --------- |
| CLIP BERT cosine | **0.0446** | 2.63× |
| decoded length EEGNet-128 | 0.0244 | 1.44× |
| decoded length CLIP BERT L2 | 0.0203 | 1.20× |
| decoded length CLIP BERT proj | 0.0332 | 1.96× |
| true-length oracle | **0.482** | 28.4× |

### Conclusions

- Decoded length from EEGNet or CLIP embeddings does **not** reproduce CLIP cosine (0.020–0.033 vs 0.045). CLIP is using more than a 1-D length score, but that extra is small next to the length oracle (0.482).
- Combined with the length-controlled eval: CLIP has a weak residual ranking signal beyond length; 59-way unique-text R@1 is not a semantic retrieval number.

---

## Length-matched local mix-KL (capped \|H\|=12 + global)

### Goal

Warm-start the frozen-EEGNet CLIP BERT head and train a length-matched local mixture-KL (plus a global mix-KL term) so the head ranks among same-length texts instead of relying on length.

### Setup

- Job `827623` on `s-004` (~4.2 h; 12:31–16:43 IDT 2026-08-31)
- Scripts: `scripts/clip_local_mixkl.py`, `scripts/train_clip_local_mixkl.py` (`sbatch_train_clip_local_mixkl.sh`)
- Init: `checkpoints/clip_bert_glove_combined/best.pt`; **reset τ_E = 0.07**; freeze EEGNet + GloVe; train BERT head + τ_E (230,401 params)
- Local: α=0.2, τ_T=0.05, \|H\|=12, \|R\|=4 (length-matched neighborhood, cap 12, 4 random)
- Global: α_G=0.25, τ_T^G=0.05, β=0.25
- Batch: 16 unique texts × 2 views; 223 batches/epoch; 15 epochs; lr=1e-4, wd=0.05
- Checkpoint rule (val only): highest exact-length unique-text R@1 among epochs with Δ_swap-norm > 0 and full R@1 not collapsed (≥ max(chance, 0.5 × epoch-0 full R@1))
- 5 **fixed** val swap maps reused every epoch (seeds 42, 10049, 20056, 30063, 40070); epoch 0 = warm-start eval before any mix-KL step
- Isolation: `checkpoints/clip_bert_local_mixkl/`, `reports/clip_bert_local_mixkl/` (does not touch combined CLIP, probes, or caches)

### Metrics

| Epoch | exact R@1 (chance 0.360) | S | Δ_norm | full R@1 | length R² |
| ----- | ------------------------ | - | ------ | -------- | --------- |
| 0 (warm-start) | 0.417 | 0.088 | 0.087 | 0.0313 | 0.493 |
| **1 (selected)** | **0.420** | 0.093 | 0.095 | 0.0262 | 0.510 |
| 15 | 0.411 | 0.079 | 0.065 | 0.0270 | 0.558 |

Test unique-text BERT R@1 vs frozen CLIP:

| Scope | mix-KL R@1 (chance) | frozen CLIP |
| ----- | ------------------- | ----------- |
| pooled | **0.0370 (0.0169)** | 0.0446 |
| zuco1 | 0.0612 (0.0312) | 0.0771 |
| zuco2 | 0.0588 (0.0312) | 0.0680 |

Val pooled unique-text R@1 0.0262 vs CLIP 0.0313. Length R² rose 0.493 → 0.558 over 15 epochs.

### Conclusions

- Selected epoch 1: tiny exact-length lift (0.417 → 0.420) and a **drop** in full unique-text R@1 (0.0313 → 0.0262). Test pooled 0.0370 is below frozen CLIP 0.0446.
- Length R² kept rising while exact R@1 did not. Local mix-KL at τ_T=0.05 did not buy semantic ranking; it slightly hurt the 59-way score.
- τ_T=0.05 was later shown to be too flat (next section).

---

## Local teacher entropy scan

### Goal

Pick τ_T so the local BERT teacher q^{sem,L} is neither one-hot nor uniform: closest mean H(q) to 0.5 log\|H_i\|. This is **not** a global N-way scan.

### Setup

- Job `828964` on `s-004` (~5 min; 17:28–17:32 IDT 2026-08-31)
- Script: `scripts/scan_local_teacher_entropy.py`
- Grid: {0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0}
- Modes: capped \|H\|≈12 (mean \|H\|=11.49, 445 neighborhoods) and exact-length-all (mean \|H\|=16.62, 436 texts; 10 singleton lengths skipped)
- Isolation: `reports/clip_local_teacher_entropy.json`, `reports/clip_local_teacher_entropy/`

### Metrics

Both modes pick **τ_T = 0.03**.

| τ_T | capped H/log\|H\| | capped top-1 | exact_all H/log\|H\| | exact_all top-1 |
| --- | ----------------- | ------------ | -------------------- | --------------- |
| 0.01 | 0.192 | 0.825 | 0.173 | 0.830 |
| **0.03** | **0.534** | **0.553** | **0.516** | **0.549** |
| 0.05 | 0.725 | 0.394 | 0.718 | 0.381 |
| 0.10 | 0.882 | 0.238 | 0.878 | 0.223 |

### Conclusions

- Old local mix-KL τ_T=0.05 is too flat (H/log\|H\| ≈ 0.72, teacher top-1 ≈ 0.38). τ_T=0.03 sits on the 0.5 log\|H\| target (H/log\|H\| ≈ 0.52–0.53, top-1 ≈ 0.55).
- Same pick for capped \|H\|=12 and exact-length-all.

---

## Exact-length L_local-only mix-KL

### Goal

Ablate the capped neighborhood and the global term: H_i = **all** same-n train texts, β=0, τ_T from the scan (0.03).

### Setup

- Job `828965` on `s-004` (~1.2 h; 17:28–18:41 IDT 2026-08-31)
- Script: `sbatch_train_clip_local_exact.sh` → `train_clip_local_mixkl.py --local-bank exact_all --skip-singleton-lengths --beta 0 --alpha 0.2 --tau-t 0.03`
- Skip 10 singleton-length train texts (146 recs; lengths 5, 44, 47, 48, 50, 51, 52, 54, 55, 62) → train 436 texts / 7020 recs; 219 batches/epoch
- Same CLIP init, frozen EEGNet+GloVe, τ_E reset 0.07, lr=1e-4, 5 epochs, same 5 val swap maps and checkpoint rule
- Isolation: `checkpoints/clip_bert_local_exact_mixkl/`, `reports/clip_bert_local_exact_mixkl/`

### Metrics

| Epoch | exact R@1 | S | Δ_norm | full R@1 | length R² |
| ----- | --------- | - | ------ | -------- | --------- |
| 0 | 0.417 | 0.088 | 0.087 | 0.0313 | 0.493 |
| **2 (selected)** | **0.432** | **0.112** | 0.093 | 0.0292 | 0.536 |
| 5 | 0.427 | 0.104 | 0.088 | 0.0233 | 0.543 |

Test unique-text: pooled **0.0370** (chance 0.0169); zuco1 0.0691; zuco2 0.0551. Same pooled test R@1 as capped mix-KL.

### Conclusions

- Exact-length bank + τ_T=0.03 lifts val exact R@1 more than capped+global (0.432 vs 0.420) and Δ_norm stays positive. Full unique-text R@1 still dips (0.0313 → 0.0292); test pooled stays 0.0370 < frozen CLIP 0.0446.
- This checkpoint is the unfreeze init (not the later low-LR run).

---

## Exact-length mix-KL, 4× lower LR

### Goal

Same exact-length L_local-only recipe at lr=2.5e-5 (¼ of 1e-4), 8 epochs, logging τ_E each epoch. Check whether the exact R@1 bump survives slower BERT-head motion.

### Setup

- Job `830021` on `s-004` (~3.3 h; 19:59–23:15 IDT 2026-08-31)
- `sbatch_train_clip_local_exact_lowlr.sh`; otherwise identical to job `828965` (α=0.2, τ_T=0.03, β=0, exact_all, skip singletons)
- Isolation: `checkpoints/clip_bert_local_exact_lowlr/`, `reports/clip_bert_local_exact_lowlr/`

### Metrics

τ_E: 0.0700 → 0.0675 over 8 epochs (slow).

| Epoch | exact R@1 | Δ_norm | full R@1 | τ_E |
| ----- | --------- | ------ | -------- | --- |
| 0 | 0.417 | 0.087 | 0.0313 | 0.0700 |
| **2 (selected)** | **0.4315** | **0.0969** | 0.0306 | 0.0694 |
| 8 | 0.414 | 0.084 | 0.0277 | 0.0675 |

Test unique-text: pooled **0.0402** (chance 0.0169); zuco1 0.0798; zuco2 0.0680. Closest of the mix-KL runs to frozen CLIP 0.0446 / 0.0771 / 0.0680.

### Conclusions

- Lower LR preserves the epoch-2 exact R@1 bump (0.432) without collapsing full R@1 as hard. Test pooled 0.0402 is still below frozen CLIP 0.0446.
- τ_E barely moves. The exact-length lift is a BERT-head effect, not a temperature collapse.

---

## One-hot exact-length InfoNCE vs α=0.2 mix-KL

### Goal

Test whether the soft BERT teacher is **capping** exact-length retrieval: replace q_ij with 1[j=i] (InfoNCE / CE among exact-length texts; α=0). Same bank, LR, epochs as the low-LR mix-KL run.

### Setup

- Job `833305` on `s-005` (~2.6 h; 11:28–14:01 IDT 2026-09-01)
- `sbatch_train_clip_local_exact_onehot.sh`: `--alpha 0`, one-hot identity teacher, lr=2.5e-5, 8 epochs, exact_all, skip singletons, β=0
- Compare to `reports/clip_bert_local_exact_lowlr.json` (α=0.2, same everything else)
- Isolation: `checkpoints/clip_bert_local_exact_onehot/`, `reports/clip_bert_local_exact_onehot/`

### Metrics

| Run | best ep | exact R@1 | Δ_norm | full R@1 | test pooled R@1 |
| --- | ------- | --------- | ------ | -------- | --------------- |
| mix-KL α=0.2 | 2 | **0.4315** | 0.0969 | 0.0306 | **0.0402** |
| one-hot α=0 | 5 | 0.4300 | **0.1023** | 0.0321 | 0.0359 |

Δ exact R@1 (one-hot − mix-KL) = **−0.0015**.

### Conclusions

- Soft BERT teacher does **not** cap exact-length retrieval. One-hot is not better on the checkpoint metric (−0.0015) and is worse on test pooled unique-text (0.0359 vs 0.0402).
- Keep α=0.2 mix-KL. Use `clip_bert_local_exact_mixkl/best.pt` (higher LR, epoch 2) as the unfreeze init; low-LR is the cleaner frozen-head reference.

---

## Unfreeze EEGNet on exact-length mix-KL

### Goal

Unfreeze EEGNet at 1/20 BERT LR on the exact-length local mix-KL loss, starting from `clip_bert_local_exact_mixkl/best.pt`. Test whether a small EEGNet step can move z without destroying the probe geometry.

### Setup

- Job `834040` on `s-005` (~3.5 h; 18:32–22:04 IDT 2026-09-01)
- Script: `sbatch_train_clip_local_exact_unfreeze.sh` → `train_clip_local_mixkl.py --unfreeze-eegnet --eegnet-lr-mult 0.05`
- Init: `checkpoints/clip_bert_local_exact_mixkl/best.pt` (epoch 2, val exact R@1 0.4322)
- Checkpoint: `checkpoints/clip_bert_local_exact_unfreeze/best.pt` (selected **epoch 2**)
- Report: `reports/clip_bert_local_exact_unfreeze.json`
- Log: `logs/eeg2text-clip-local-exact-unfreeze-834040.out`
- Loss unchanged: exact-length local mix-KL, α=0.2, τ_T=0.03, β=0, skip singletons
- BERT lr 1e-4; EEGNet **5e-6** (25,360 trainable); BN frozen; GloVe frozen; τ_E reset 0.07; 8 epochs
- Extra val monitors: S_exact, Δ_swap-norm, full R@1, length R², τ_E, **A_EEG** (val z-AUROC on 128-d), **D_drift** on 400 fixed val recordings vs epoch-0 z
- Isolation: `checkpoints/clip_bert_local_exact_unfreeze/`, `reports/clip_bert_local_exact_unfreeze/` only

### Metrics

| Epoch | exact R@1 (chance 0.360) | Δ_norm | full R@1 | A_EEG | D_drift |
| ----- | ------------------------ | ------ | -------- | ----- | ------- |
| 0 (warm-start) | 0.432 | 0.093 | 0.0292 | 0.624 | 0.000 |
| **2 (selected)** | **0.434** | **0.099** | 0.0262 | 0.626 | 0.131 |
| 8 | 0.423 | 0.076 | 0.0226 | 0.628 | 0.218 |

Test unique-text BERT R@1 vs frozen baselines:

| Scope | unfreeze R@1 (chance) | exact mix-KL | frozen CLIP |
| ----- | --------------------- | ------------ | ----------- |
| pooled | **0.0326 (0.0169)** | 0.0370 | **0.0446** |
| zuco1 | 0.0452 (0.0312) | 0.0691 | 0.0771 |
| zuco2 | 0.0515 (0.0312) | 0.0551 | 0.0680 |

### Conclusions

- **FAIL.** Tiny exact-length val lift (0.432 → 0.434) with a **drop** in full unique-text R@1 (0.0292 → 0.0262) and test pooled 0.0326 < frozen mix-KL 0.0370 < frozen CLIP 0.0446.
- D_drift rises (0 → 0.131 at the saved epoch → 0.218 by epoch 8) while A_EEG barely moves (0.624 → 0.626). EEGNet is drifting without buying semantic ranking.
- Unfreezing the full EEGNet on this loss is not the path to SBERT/BERT retrieval.

### Next steps

1. Restrict the unfreeze to the last EEGNet block, with bootstrap checkpoint selection vs epoch 0. → **Last-block mix-KL**.
2. Sentence-level CLIP / mix-KL levers on mean-pool `c_s` stay exhausted. The remaining object change is **word-level** first-pass EEG.

---

## Last-block exact-length mix-KL

### Goal

Same exact-length local mix-KL, but unfreeze **only the last EEGNet separable block** (512 params) and select checkpoints with sentence-bootstrap vs epoch 0. Init from frozen CLIP BERT, not the earlier mix-KL head.

### Setup

| Run | Job | Node | EEGNet lr | Wall time (IDT 2026-09-02) | Log |
| --- | --- | ---- | --------- | -------------------------- | --- |
| last-block 0.01× | `837478` | s-004 | 1e-6 | ~3.1 h (10:10–13:19) | `logs/eeg2text-clip-local-exact-lastblock-837478.out` |
| **last-block 0.05×** | **`837726`** | s-004 | **5e-6** | ~1.9 h (13:30–15:24) | `logs/eeg2text-clip-local-exact-lastblock-highlr-837726.out` |

- Script: `sbatch_train_clip_local_exact_lastblock.sh` → `train_clip_local_mixkl.py --unfreeze-eegnet-last-block --select-bootstrap`
- Init: `checkpoints/clip_bert_glove_combined/best.pt`
- Checkpoint: `checkpoints/clip_bert_local_exact_lastblock/best.pt` (**epoch 0**, fallback)
- Report: `reports/clip_bert_local_exact_lastblock.json` (`updated_at` 2026-09-02T15:24 from job 837726)
- Bootstrap: n=2000, require P(Δ exact R@1 > 0) ≥ 0.95 **and** P(Δswap > 0) ≥ 0.95 vs epoch 0
- Isolation: overwrites the same last-block dirs; the high-LR report is the one on disk

### Metrics

No epoch met both bootstrap gates. Best later exact R@1 (epoch 6, 0.4286) was not selected.

| Epoch (job 837726) | exact R@1 | Δ_norm | full R@1 | D_drift | boot P(ΔR@1>0) |
| ------------------ | --------- | ------ | -------- | ------- | -------------- |
| **0 (saved)** | **0.417** | 0.087 | **0.0313** | 0.000 | — |
| 6 (best later) | 0.429 | 0.098 | 0.0270 | 0.005 | 0.66 |
| 8 | 0.427 | 0.091 | 0.0277 | 0.006 | 0.63 |

Test unique-text at the saved epoch **equals frozen CLIP** (epoch 0 = warm-start): pooled **0.0446** / zuco1 0.0771 / zuco2 0.0680.

### Sentence CLIP / mix-KL at a glance (honest unique-text test, 59-way)

| Run | EEGNet | Test pooled R@1 (chance 0.0169) |
| --- | ------ | -------------------------------- |
| frozen CLIP BERT | frozen | **0.0446** |
| exact mix-KL (higher LR) | frozen | 0.0370 |
| exact mix-KL low-LR | frozen | 0.0402 |
| one-hot exact InfoNCE | frozen | 0.0359 |
| full unfreeze mix-KL | all conv/proj | 0.0326 |
| last-block mix-KL | last block; epoch 0 kept | **0.0446** |

### Conclusions

- **Null as a finetune.** Bootstrap selection kept epoch 0. D_drift ≤ 0.006 (vs 0.13 on full unfreeze). No harm, no gain.
- Sentence-level mix-KL on mean-pool `c_s` is closed: no variant beat frozen CLIP unique-text R@1, and length-controlled eval already showed that 59-way hit is mostly length.

---

## First-pass word-locked caches

### Goal

Recache **first-pass** word-locked EEG so pooling across refixations happens **after** EEGNet. Keep every first-pass landing (multiple epochs per textual word). Original `cache_word_locked*` stays untouched.

### Setup

| Job | Node | Wall time (IDT) | Output |
| --- | ---- | --------------- | ------ |
| `838102` | s-005 | ~5.3 h (2026-09-02 18:38–23:58) | `datasets/cache_word_locked_firstpass_zuco1` — **3405** `.npz` (195 dropped) |
| `838103` | s-004 | started 19:23, superseded | ZuCo 2.0 attempt; log ends after header |
| `838712` | s-005 | ~10.8 h (2026-09-03 00:00–10:49) | `datasets/cache_word_locked_firstpass` — **5893** `.npz` (389 dropped) |

- Scripts: `sbatch_preprocess_first_pass_zuco1.sh`, `sbatch_preprocess_first_pass_zuco2.sh` → `scripts/preprocess_first_pass_cache.py`
- Window unchanged: **−100..+600 ms**, L=350 @ 500 Hz

| | Original (`cache_word_locked*`) | First-pass (`cache_word_locked_firstpass*`) |
| --- | --- | --- |
| Epochs | one per first-landed word | all first-pass fixations; repeats per `word_index` allowed |
| Tensor | `(T_words, 105, 350)` | `(N_epochs, 105, 350)`, N ≥ unique words |
| Text | `word_texts` (T,) | `word_texts` (N,) + `all_word_texts` (T_text,) |
| Extra | timing only | `n_visits`, `n_first_pass`, `revisited`, durations |
| Count 2.0 / 1.0 | 5986 / 3472 | **5893 / 3405** |

### Conclusions

- Caches exist and are isolated. Slightly fewer sentence recordings pass filters (stricter visit structure; more epochs per kept sentence).
- All later word-temporal CLIP work uses these dirs and the same global unique-text split (seed 42): train **7051** / val **1350** / test **897** recordings; **594** unique texts (446 / 89 / 59).

---

## Word temporal CLIP (frozen EEGNet + position Transformer)

### Goal

Map first-pass EEGNet tokens through a **sentence-position Transformer** to frozen **per-word BERT-L12**. No sentence pooling in the loss.

```
first-pass EEG (N, 105, 350) → per-trial z → EEGNet 128-d (frozen)
  → equal-mean pool by word_index → subject z-score
  → Linear 128→256 + learned pos(word_index)
  → 1-layer 4-head Transformer (d=256) → MLP 768-d → CLIP vs BERT-L12 words
```

### Setup

- Train: `sbatch_train_clip_word_temporal.sh`, job `843218` on `s-005` (~4.0 h; 11:55–15:58 IDT 2026-09-03)
- Checkpoint: `checkpoints/clip_word_temporal/best.pt` (best val in-sentence R@1 at **epoch 14**)
- Reports: `reports/clip_word_temporal.json`, `reports/clip_word_temporal/`
- EEGNet init: frozen `eegnet_probe_combined/best.pt`
- Trainable: **1,151,489** (proj + Transformer + head + τ); EEGNet 25,440 frozen
- Loss: unique-text diagonal CLIP, 16 texts × 2 views, 220 batches/epoch, 15 epochs, lr 1e-4, wd 0.05

**In-sentence R@1** = retrieve the correct word among co-occurring words in the same recording. **Global word R@1** = unique-word gallery across the split (U ≈ 1722 val / 1225 test). **Sentence-pool R@1** = unique-text sentence gallery.

### Metrics

Val in-sentence R@1: 23.2% (epoch 1) → **29.85%** (epoch 14) → 29.11% (epoch 15). Train batch top-1 → 33.3%. τ 14.5 → 20.4.

| Split | Scope | In-sent R@1 (chance) | Global word R@1 (chance) | Sent-pool R@1 (chance) |
| ----- | ----- | -------------------- | ------------------------ | ---------------------- |
| val | pooled | **29.85% (9.32%)** | 0.84% (0.06%) | 3.19% (1.12%) |
| val | zuco1 | 29.70% (9.15%) | 1.36% (0.11%) | 7.07% (2.17%) |
| val | zuco2 | 29.94% (9.44%) | 1.45% (0.11%) | 4.11% (2.04%) |
| test | pooled | **30.16% (8.80%)** | 1.00% (0.08%) | 3.12% (1.69%) |
| test | zuco1 | 27.64% (7.90%) | 1.52% (0.13%) | 5.43% (3.12%) |
| test | zuco2 | 32.27% (9.55%) | 2.18% (0.17%) | 9.45% (3.12%) |

In-sentence ≈ **3.4× chance** on test. Global word and sentence-pool stay near chance.

### Conclusions

- **PASS as within-sentence word discrimination.** Frozen EEGNet + a small temporal head can pick the right word among the other words in the same sentence.
- **FAIL as open-vocab / sentence retrieval.** Cross-sentence word ID and sentence-pool do not move.

---

## Word temporal controls

### Goal

Ask whether the ~30% in-sentence R@1 is EEG content, position structure, or a metric artifact.

### Setup

- Job `854909` on `s-004` (~42 min; 13:52–14:34 IDT 2026-09-06)
- Script: `sbatch_eval_clip_word_temporal_controls.sh`
- Checkpoint: `clip_word_temporal/best.pt` (epoch 14)
- Report: `reports/clip_word_temporal/eval_controls.json`

### Metrics (pooled in-sentence R@1)

| Control | Val | Test |
| ------- | --- | ---- |
| clean | 29.85% | **30.16%** |
| eeg_swap (mean, 5 maps) | 29.36% | 30.08% |
| token_shift_k1 | 29.21% | 29.77% |
| token_shift_all_k | 23.24% | 25.30% |
| **eval_no_pos** | **9.39%** | **8.57%** |
| within_word_time | 29.42% | 30.00% |
| electrode_perm | 29.22% | 29.90% |
| same_position | 6.27% (ch 3.12%) | 8.06% (ch 3.77%) |
| same_position_same_T | 14.63% (ch 11.13%) | 16.68% (ch 12.68%) |

`eval_no_pos` is chance (in-sentence chance ≈ 8.8–9.3%). EEG swap / electrode perm / within-word time do **not** move the metric. Global word R@1 stays ≤ 1.04% under all of these.

### Conclusions

- In-sentence success is **position-structured**, not cross-recording EEG binding or electrode/time fine structure.
- Removing learned positions at eval collapses the score to chance. A ±1 token roll does not.

---

## Position ablations: pos-only vs no-pos

### Goal

Train the same unique-text CLIP with **positional embeddings only** (`pos_only`) or **no positions** (`no_pos`).

### Setup

| Run | Job | Wall time (IDT 2026-09-06) | Best epoch | Checkpoint |
| --- | --- | -------------------------- | ---------- | ---------- |
| pos_only | `856514` on s-004 | ~4.8 h (15:10–19:59) | **7** | `checkpoints/clip_word_temporal_posonly/best.pt` |
| no_pos | `856515` on s-005 | ~1.2 h (16:43–17:53) | **7** | `checkpoints/clip_word_temporal_nopos/best.pt` |

Same 16×2 unique-text CLIP, 15 epochs, lr 1e-4. Reports under `reports/clip_word_temporal_posonly/` and `reports/clip_word_temporal_nopos/`.

### Metrics (pooled)

| Ablation | Val in-sent (chance 9.32%) | Test in-sent (chance 8.80%) | Test global word |
| -------- | -------------------------- | --------------------------- | ---------------- |
| full (main) | 29.85% | 30.16% | 1.00% |
| **pos_only** | **30.27%** | **31.14%** | 0.72% |
| **no_pos** | **13.12%** | **11.80%** | 0.18% |

no_pos train batch top-1 stalls at ~6.7% (full ~33%).

### Conclusions

- **Position is necessary and largely sufficient** for in-sentence R@1. pos_only matches (slightly beats) the full Transformer; no_pos is near chance.
- Global word retrieval stays at chance. Position helps **slot discrimination inside a sentence**, not open-vocabulary word ID.

---

## Conditional (t, T) word CLIP

### Goal

Replace in-sentence CLIP with **conditional InfoNCE**: for a query word at textual position **t** in a sentence of length **T**, retrieve among unique training texts that share the same **(t, T)** slot. Train galleries: 952 slots, mean k = 9.1.

### Setup

- Train: `sbatch_train_clip_word_temporal_cond_tT.sh`, job `858384` on `s-004` (~1.7 h; 21:26–23:08 IDT 2026-09-06)
- Checkpoint: `checkpoints/clip_word_temporal_cond_tT/best.pt` (best val same-tT R@1 at **epoch 12**)
- Reports: `reports/clip_word_temporal_cond_tT/clip_word_temporal_cond_tT.json`
- Log: `logs/eeg2text-clip-wt-cond-tT-858384.out`
- Same encoder as the main word-temporal run; loss = `cond_tT`; gate = val same-tT unique-text R@1

### Metrics

| Split | In-sent R@1 (chance) | **Same-tT R@1 (chance, mean k)** | Global word R@1 |
| ----- | -------------------- | -------------------------------- | --------------- |
| val pooled | 10.04% (9.32%) | **41.72% (32.72%, k=3.6)** | 0.14% |
| val zuco1 | 10.13% (9.15%) | 51.59% (43.62%) | 0.26% |
| val zuco2 | 9.99% (9.44%) | 49.19% (38.08%) | 0.29% |
| test pooled | 8.49% (8.80%) | **44.68% (36.95%, k=3.1)** | 0.18% |
| test zuco1 | 7.52% (7.90%) | 53.48% (44.53%) | 0.24% |
| test zuco2 | 9.31% (9.55%) | 52.99% (44.68%) | 0.34% |

Chance-normalized S on test pooled same-tT: **0.123**. In-sentence R@1 is at chance by design (gallery is cross-text same slot).

### Conclusions

- **Partial.** The model learns **(t, T)-conditional text identity** (~1.27× chance). It does **not** keep the main run’s within-sentence word discrimination, and global word / sentence-pool stay at chance.
- This is slot-conditional retrieval, not open vocabulary.

---

## Cond-tT pos-only + EEG-input controls

### Goal

(1) Train cond-tT with positions only. (2) Corrupt EEG at eval on the full cond-tT checkpoint and measure same-tT R@1.

### Setup

| Run | Job | Wall time (IDT 2026-09-09) | Report |
| --- | --- | -------------------------- | ------ |
| cond-tT posonly | `871767` on s-005 | ~2.2 h (15:28–17:42) | `reports/clip_word_temporal_cond_tT_posonly/` |
| cond-tT controls | `871768` on s-005 | ~53 min (15:28–16:21) | `reports/clip_word_temporal_cond_tT/eval_controls.json` |

posonly checkpoint: `checkpoints/clip_word_temporal_cond_tT_posonly/best.pt` (epoch **8**). Controls use the full cond-tT epoch-12 weights. Bootstrap 2000, cluster = sentence recording.

### Metrics — pos-only vs full

| Split | Full same-tT | Pos-only same-tT | In-sent (both ≈ chance) |
| ----- | ------------ | ---------------- | ----------------------- |
| val | 41.72% (S=0.134) | **41.13% (S=0.125)** | ~10% |
| test | 44.68% (S=0.123) | **41.85% (S=0.078)** | ~9% |

### Metrics — controls on full cond-tT (test pooled same-tT)

| Control | Same-tT R@1 | S |
| ------- | ----------- | - |
| clean | **44.68%** | 0.123 |
| **eeg_swap** (mean) | **37.60%** | **0.010** |
| token_shift_k1 | 44.67% | 0.122 |
| eval_no_pos | 46.04% | 0.144 |
| within_word_time | 39.05% | 0.033 |
| electrode_perm | 42.69% | 0.091 |

Δ_EEG (clean − swap) = **+7.08 pp** R@1, S +0.112 (perm p=0.0005). `eval_no_pos` stays high because the **gallery is defined by (t, T)**, not by learned pos embeddings.

### Conclusions

- pos_only **matches** full cond-tT on val same-tT. Slot identity is mostly positional.
- Unlike the main in-sentence metric, cond-tT **is EEG-swap sensitive**. There is a real EEG contribution on top of (t, T) structure, on the order of ~7 pp test R@1.
- `eval_no_pos` is not a valid “drop positions” control for this gallery.

---

## Structure baselines (zero-EEG vs BERT prototype)

### Goal

How much of same-(t, T) retrieval is available with **no EEG content**, using the pos-only cond-tT checkpoint.

### Setup

- Job `873755` on `s-004` (~5 min; 10:25–10:31 IDT 2026-09-10)
- Script: `sbatch_eval_word_temporal_structure_baselines.sh`
- Checkpoint: `clip_word_temporal_cond_tT_posonly/best.pt` (`zero_eeg_tokens=True`)
- Report: `reports/clip_word_temporal_cond_tT_posonly/structure_baselines.json`
- Scorers: **zero_eeg_model** (pos-only forward) vs **train_bert_structural_prototype** (mean train BERT-L12 word vector per slot)

### Metrics (test same-tT)

| Method | Aggregation | R@1 (chance) | S | n |
| ------ | ----------- | ------------ | - | - |
| zero_eeg | recording-weighted | **0.419 (0.370)** | 0.078 | 7623 |
| zero_eeg | unique-text macro | 0.380 (0.375) | 0.008 | 832 |
| bert_proto | recording-weighted | 0.332 (0.370) | −0.060 | 7623 |
| bert_proto | unique-text macro | 0.375 (0.375) | 0.000 | 832 |

Val pooled zero_eeg macro R@1 0.392 (S=0.085) vs bert_proto 0.336 (S=0). Pre-MLP within-(t, T) hidden diameters are large (val max 41, test max 38) — the Transformer state is not collapsed inside a slot.

### Conclusions

- Substantial same-(t, T) ranking exists **without EEG**. Train BERT prototypes alone do **not** reproduce that (macro at chance).
- Full cond-tT test macro 0.447 vs zero-EEG macro 0.380: EEG adds a modest lift (~7 pp) on top of structure. Headline same-tT R@1 is not a semantics number.

---

## mrRSA of cond-tT outputs (GloVe / fastText)

### Goal

Test whether 768-d cond-tT geometry aligns with linguistic semantics beyond fixation-pattern / count structure. Multiple-regression RSA on exact-(t, T) pairs.

### Setup

| Job | Role | Wall time (IDT 2026-09-10) | Report |
| --- | ---- | -------------------------- | ------ |
| `874221` | GloVe (first write) | 12:00–12:15 | superseded |
| `874311` | GloVe (final) | 12:17–12:33 | `reports/clip_word_temporal_cond_tT/mrrsa/results.json` |
| `874707` | fastText prefetch | 13:21 (already on disk) | `models/fasttext/cc.en.300.bin` |
| `874714` | fastText | 13:22–13:34 | `reports/clip_word_temporal_cond_tT/mrrsa_fasttext/results.json` |

- Checkpoint: `clip_word_temporal_cond_tT/best.pt`; zero control = posonly
- Slot-balanced pairs; inference unit = unique sentence text; 5 swap maps; 1000 bootstrap / 1000 perms / 5 CV folds

### Metrics

**GloVe** (val 649 pairs / test 313)

| Split | Control | R² | ling\|struct ΔR² | CV R² |
| ----- | ------- | -- | ---------------- | ----- |
| val | clean | 0.169 | 0.013 | −0.079 |
| val | swap_mean | 0.225 | 0.048 | 0.123 |
| val | zero_eeg | 0.117 | 0.014 | −0.024 |
| test | clean | 0.106 | 0.055 | 0.350 |
| test | zero_eeg | 0.235 | 0.088 | 0.304 |

Test clean top drop-one ΔR²: fixation_pattern **0.033**, context_glove 0.030.

**fastText** (val 1403 / test 702)

| Split | Control | R² | ling\|struct ΔR² | CV R² |
| ----- | ------- | -- | ---------------- | ----- |
| val | clean | 0.205 | 0.030 | **−0.128** |
| test | clean | 0.111 | **0.109** | 0.199 |
| test | swap_mean | 0.045 | 0.044 | 0.263 |
| test | zero_eeg | 0.095 | 0.004 | 0.122 |

### Conclusions

- **Inconclusive for clean EEG semantics.** GloVe linguistic ΔR² is tiny on val; fixation pattern dominates. fastText test ΔR² looks larger, but val CV R² is negative.
- Swap and electrode controls often match or beat clean R². zero_eeg already carries pair-wise structure.

---

## Offset RSA (lexical neighbors)

### Goal

Ask whether representations align with fastText neighbors at offsets k ∈ {−2,−1,0,+1,+2}, at local (128-d EEGNet) and final (768-d) stages.

### Setup

- Job `874713` (~14 min; 13:22–13:35 IDT 2026-09-10)
- Script: `sbatch_eval_word_temporal_offset_rsa.sh`
- Report: `reports/clip_word_temporal_cond_tT/offset_rsa/results.json`
- Primary: slot-balanced Spearman ρ; joint regression with fixation nuisances

### Metrics (Spearman ρ)

| Split | View | k−2 | k−1 | k+0 | k+1 | k+2 | offset ΔR² |
| ----- | ---- | --- | --- | --- | --- | --- | ---------- |
| val | clean local | −0.075 | 0.044 | 0.021 | −0.059 | −0.062 | 0.015 |
| val | clean final | 0.035 | 0.010 | −0.000 | −0.004 | −0.020 | **0.004** |
| test | clean local | −0.062 | −0.025 | 0.031 | −0.161 | −0.050 | — |
| test | clean final | 0.088 | 0.002 | −0.064 | −0.104 | −0.114 | — |
| test | zero final | 0.074 | 0.064 | −0.050 | −0.018 | 0.060 | — |

No on-target (k=0) peak. Val clean-final full R² 0.171 is almost all structure.

### Conclusions

- **Null.** No lexical-offset gradient at either stage. EEG content does not unlock neighbor structure that zero-EEG lacks.

---

## Token locality (single-token donor swap)

### Goal

Causally test whether the pooled EEGNet token at offset Δ from the target word drives same-(t, T) retrieval. Replace that token with a donor (same subject/dataset, matched textual position).

### Setup

- Job `875207` (~12 min; 14:29–14:41 IDT 2026-09-10)
- Script: `sbatch_eval_word_temporal_token_locality.sh`
- Checkpoint: `clip_word_temporal_cond_tT/best.pt`
- Report: `reports/clip_word_temporal_cond_tT/token_locality/results.json`
- 5 donor maps; 2000 bootstrap; I = clean R@1 − corrupt R@1

### Metrics (recording-weighted)

| Split | Δ | clean R@1 | corrupt R@1 | I |
| ----- | - | --------- | ----------- | - |
| val | −1 | 0.418 | 0.415 | 0.003 |
| val | **0** | 0.417 | 0.407 | **0.010** |
| val | +1 | 0.421 | 0.419 | 0.002 |
| test | **0** | 0.448 | 0.443 | **0.005** |
| test | +1 | 0.452 | 0.444 | 0.008 |
| test | random perm | 0.447 | 0.447 | **0.000** |

Peak effects ≤ 1 pp — far smaller than the ~12 pp cond-tT lift over chance.

### Conclusions

- **Weak / non-specific.** Retrieval is not localized to one EEG token. A distributed bag is consistent with the data.
- Does not support a “single critical word token” account of cond-tT.

---

## Sentence bag vs Transformer (same-T aggregation)

### Goal

Hold frozen cond-tT EEGNet tokens fixed. Compare sentence-level same-T retrieval from a **mean bag + MLP** vs a **small masked Transformer**, same sentence-BERT head and conditional sentence-length InfoNCE.

### Setup

- Job `875629` (~10 min; 15:38–15:49 IDT 2026-09-10)
- Script: `sbatch_train_sentence_bag_comparison.sh`
- Token init: `clip_word_temporal_cond_tT/best.pt`
- Checkpoints: `checkpoints/sentence_bag_comparison/bag_best.pt` (epoch **25**), `transformer_best.pt` (epoch **14**)
- Report: `reports/sentence_bag_comparison/results.json`
- Gate: val same-T unique-text-macro R@1; 50-epoch cap, patience 10; bootstrap 2000

### Metrics

| Split | Model | same-T macro R@1 (chance) | S | global macro R@1 (chance) |
| ----- | ----- | ------------------------- | - | ------------------------- |
| val | bag | 0.476 (0.305) | 0.246 | 0.034 (0.011) |
| val | transformer | **0.512 (0.305)** | **0.298** | 0.022 (0.011) |
| test | bag | 0.457 (0.370) | 0.138 | 0.034 (0.017) |
| test | transformer | **0.500 (0.370)** | **0.207** | 0.051 (0.017) |

Word-level cond-tT test same-T (recording-weighted / that protocol’s S): 0.447 / 0.123. Test same-T recording-weighted actually favors the **bag** (0.460 vs Transformer 0.397).

### Conclusions

- Transformer wins the **macro** gate (+4.3 pp test R@1, +0.069 S). Recording-weighted test goes the other way.
- Global sentence retrieval stays near chance (~3–5%). Aggregation helps same-T ranking, not cross-sentence semantics.
- Incremental, not a new retrieval regime.

---

## Cond-tT generalization (held-out text, cross-dataset, LOSO)

### Goal

Retrain a fresh conditional head on **frozen** combined-probe EEGNet features under text-held-out, cross-dataset, and leave-one-subject-out protocols, in **strict** (source normalization only) and **adapted** (target calibration) modes.

Scope caveat: EEGNet itself was pretrained on all data. These jobs hold out the **conditional head**, not the encoder.

### Setup

| Job | Scope | Array | Wall time (IDT 2026-09-10) |
| --- | ----- | ----- | -------------------------- |
| `875906` | directional (3 protocols × 2 norms) | 0–5 | 17:16–18:28 |
| `876097` | LOSO (30 subjects × 2 norms) | 0–59 | 18:30–23:10 |
| `884663` | LOSO aggregate (strict + adapted) | 0–1 | finished 2026-09-12 15:40 IDT; 10k bootstrap |

- Scripts: `sbatch_cond_tT_generalization_directional.sh`, `..._loso.sh`, `..._aggregate.sh`
- Per-run reports: `reports/clip_word_temporal_cond_tT/generalization/<protocol>/{strict,adapted}/results.json` — **66/66 present**
- Aggregate: `reports/clip_word_temporal_cond_tT/generalization/aggregate/loso_both_strict.json`, `loso_both_adapted.json` (30 folds, n=7653 queries, mean k=3.12)
- `.err` has a CUDA init warning; aggregation is CPU-only and both array tasks wrote the JSONs
- Train: 15 epochs, lr 1e-4, wd 0.05; gate = val union unique-text-macro R@1
- Primary test metric: **fixed_union_unique_text_macro** R@1

Protocols: `heldout_combined` (train 446 texts → test 59); `cross_zuco1_to_zuco2`; `cross_zuco2_to_zuco1`; LOSO 12 Z* + 18 Y*.

### Metrics — directional (test clean, strict)

| Protocol | R@1 | chance | S | pos_only | whole-sent swap |
| -------- | --- | ------ | - | -------- | --------------- |
| heldout_combined | **0.427** | 0.372 | 0.088 | 0.387 | 0.395 |
| cross_zuco1_to_zuco2 | 0.383 | 0.375 | 0.013 | 0.366 | 0.366 |
| cross_zuco2_to_zuco1 | 0.356 | 0.353 | 0.004 | 0.338 | 0.389 |

heldout_combined adapted: R@1 0.418, S 0.073. Cross-dataset adapted ≈ strict.

### Metrics — LOSO (30 folds)

| Mode | mean macro R@1 | mean S | min / max R@1 | S > 0 |
| ---- | -------------- | ------ | ------------- | ----- |
| strict | **0.442** | 0.124 | 0.351 (zdm) / 0.573 (yac) | 29/30 |
| adapted | 0.437 | 0.116 | — | — |

By dataset (strict): zuco1 mean ≈ 0.40; zuco2 mean ≈ 0.47. In-distribution cond-tT test macro was 0.447.

### Metrics — LOSO pooled aggregate (job `884663`, 10k bootstrap / 10k perms)

Pooled over all 30 held-out subjects. Subject-blocked CIs cluster on subject (30); text-blocked on unique sentence (46). Same point estimate; text-blocked CIs are wider.

| Mode | Block | R@1 (chance 0.365) | S | R@1 95% CI | perm p (R@1>chance) |
| ---- | ----- | ------------------ | - | ---------- | ------------------- |
| **strict** | subject | **0.444** | **0.124** | [0.429, 0.460] | 0.0001 |
| strict | text | 0.444 | 0.124 | [0.377, 0.516] | 0.0048 |
| adapted | subject | 0.442 | 0.121 | [0.425, 0.458] | 0.0001 |
| adapted | text | 0.442 | 0.121 | [0.375, 0.512] | 0.0055 |

**Controls vs clean** (subject-blocked; Δ = clean − control):

| Control | strict R@1 / S | Δ R@1 (95% CI) | p(Δ>0) | adapted Δ R@1 |
| ------- | -------------- | -------------- | ------ | ------------- |
| pos_only | 0.404 / 0.061 | **0.040 [0.024, 0.055]** | 0.0001 | 0.038 |
| whole-sentence swap | 0.385 / 0.031 | **0.059 [0.040, 0.078]** | 0.0001 | 0.065 |
| token permutation | 0.440 / 0.118 | 0.004 [−0.003, 0.012] | 0.15 | 0.002 |
| within-word time | 0.407 / 0.066 | 0.037 [0.020, 0.054] | 0.0002 | 0.037 |
| electrode perm | 0.428 / 0.099 | 0.016 [0.003, 0.029] | 0.014 | 0.032 |
| structural prototype | 0.328 / −0.059 | 0.117 [0.095, 0.139] | 0.0001 | 0.114 |

### Conclusions

- **Held-out texts and LOSO hold** (0.427 / **0.444** ≈ in-distribution 0.447). Pooled strict LOSO is above chance after subject-blocked (p=0.0001) and text-blocked (p=0.0048) permutation.
- **Cross-dataset transfer fails** (S ≈ 0–0.01) even when val union R@1 during training looks high (zuco1→zuco2 val 0.530).
- Pooled Δ vs pos_only is **+4.0 pp** (CI 2.4–5.5); vs whole-sentence swap **+5.9 pp**. Token permutation does not move R@1 (Δ 0.004, p=0.15). Adapted ≈ strict.
- Structural prototype is **below** chance (0.328). The LOSO hit is not a BERT-prototype leak.

---

## Word-level / cond-tT at a glance

| Stage | Primary metric | Best pooled number | vs chance | Verdict |
| ----- | -------------- | ------------------ | --------- | ------- |
| Word temporal CLIP | test in-sent R@1 | **30.2%** | 8.8% (~3.4×) | PASS within sentence; fail global |
| + eval_no_pos | in-sent R@1 | 8.6% | chance | position required |
| pos_only / no_pos | test in-sent R@1 | 31.1% / 11.8% | 8.8% | position sufficient |
| cond-tT | test same-tT R@1 | **44.7%** | 37.0% (S=0.12) | slot-conditional; EEG-swap sensitive |
| cond-tT pos_only | test same-tT R@1 | 41.9% | 37.0% | matches full on val |
| zero-EEG structure | test same-tT rec-wt | 41.9% | 37.0% | structure explains much of the headline |
| mrRSA / offset RSA / token locality | ling. ΔR² / ρ / I | small / flat / ≤1 pp | — | no clean lexical channel |
| sentence Transformer | test same-T macro | 50.0% | 37.0% | modest vs bag; global still chance |
| gen. held-out / LOSO / cross-ds | test macro R@1 | 0.427 / **0.444** / ~0.36 | S 0.09 / **0.124 [0.10, 0.15]** / ~0 | texts+subjects transfer; datasets do not |

### Conclusions

- Sentence CLIP on mean-pool `c_s` remains closed. Unfreeze and last-block mix-KL did not beat frozen CLIP unique-text R@1 (**0.0446**).
- Word-level first-pass EEG **does** support within-sentence slot discrimination (~30% in-sent R@1) and a weaker (t, T)-conditional text hit (~45% vs 37% chance). Both are largely **positional / structural**. EEG adds a swap-sensitive increment on cond-tT (~7 pp), not open-vocab semantics.
- Do not scorecard cond-tT as word decoding. Global word R@1 stays ~0.2%. Lemma CE, SBERT-lemma retrieval, and electrode GAT stay parked.

### Next steps

1. A different EEG object is still required for meaning (not another loss on `c_s`, and not another head on (t, T) slots).
2. If anything else is trained on this stack, treat zero-EEG / pos_only / length as the first controls, not afterthoughts.



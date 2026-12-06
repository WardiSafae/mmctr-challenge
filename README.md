<div align="center">

# MM-CTR — Behavior-Aligned Embeddings + Transformer / DCNv2 CTR

**WWW 2025 · EReL@MIR · Multimodal CTR Prediction Challenge** — MicroLens_1M_x2

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13%20(tested)-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A5%202.0-orange) ![License](https://img.shields.io/badge/license-MIT-green) ![Test AUC](https://img.shields.io/badge/Codabench%20test%20AUC-0.7496-brightgreen)

</div>

> **In short.** The provided BERT/CLIP embeddings describe *what a video is*, not *how it is consumed*. I train a small network
> `f(BERT ⊕ CLIP) → R^128` contrastively on viewing histories (no labels), then feed its output to a Transformer + DCNv2 CTR model
> trained separately. **Codabench test AUC: 0.7496 for the cascade vs 0.7280 without the extractor (+0.0216)**, the same gap as on
> validation, reproduced on two seeds, with only 50% of the training data. The embeddings also improve the **organizers' fixed DIN**
> (validation AUC 0.7605 → 0.7749, one configuration), so the gain is not tied to my CTR model.

| | Task 2 alone (organizers' embeddings) | **Cascade, Tasks 1 & 2 (behavior embeddings)** |
|---|---|---|
| Validation AUC (seeds 2025 / 7), CTR of this repo, 50% of train | 0.7287 / 0.7285 | **0.7503 / 0.7500** |
| **Codabench test AUC** (seed 2025) | 0.7280 | **0.7496** |
| Organizers' fixed DIN, validation AUC (`--quick`, 1 seed, 100% of train) | 0.7605 | **0.7749** |

**Quick start**

```bash
pip install -r requirements.txt
pytest -q tests                                                          # 2 end-to-end tests on synthetic data (CPU)
python run.py --task 1and2 --data_dir DATA --out_dir out                 # embeddings, then CTR, then submission.zip
```

---

## Contents

1. [Problem formulation](#1-problem-formulation)
2. [Solution architecture](#2-solution-architecture)
3. [Approach and justification per task](#3-approach-and-justification-per-task)
4. [Execution workflow](#4-execution-workflow)
5. [Implementation](#5-implementation)
6. [Hyperparameters and fixed settings](#6-hyperparameters-and-fixed-settings)
7. [Results and interpretation](#7-results-and-interpretation)
8. [Limitations and improvements](#8-limitations-and-improvements)
9. [Compliance with the rules](#9-compliance-with-the-rules)
10. [Reuse guide](#10-reuse-guide)
11. [Validation status and attribution](#11-validation-status-and-attribution)
12. [References and repository layout](#12-references-and-repository-layout)

---

## 1. Problem formulation

### 1.1 Context

The **Multimodal CTR Prediction Challenge** (WWW 2025, EReL@MIR workshop) is about micro-video recommendation: predict whether a user will
**click** on a video, using both past behavior and the multimodal content (title, image) of the videos. It has two sub-tasks (item
representation, then click prediction) and their cascade; the leaderboard is unified on AUC.

### 1.2 Data (MicroLens_1M_x2, about 866 MB)

| File | Content | Size |
|---|---|---|
| `train.parquet` | `user_id`, `item_id` (target), `timestamp`, `hist_seq` (50 items, left-padded with 0), `hist_seq_ts`, `label`, `likes_level`, `views_level` | 6,155,540 rows |
| `valid.parquet` | same columns, with `label` | 340,220 rows |
| `test_unlabeled.parquet` | same columns, **without** `label` or `ID` (the submission ID is the row index, from 0) | 343,025 rows |
| `item_info.parquet` | `item_id`, `item_tags` (`array[5]`), reference 128-d embedding; **row `item_id = 0` is a zero padding row** | 91,718 rows |
| `item_raw_feature.parquet` | title, tags, like/view levels, `txt_emb_BERT` (768-d), `img_emb_CLIPRN50` (1,024-d) | 91,717 rows |

### 1.3 Formalization

- **Input**: a user whose history is `H = (h_1, …, h_50)` (the last 50 videos watched) and a candidate video `j`.
- **Output**: `p = P(click = 1 | H, j)`, a score in `[0, 1]` (average click rate about 20%).
- **Metric**: **AUC** = probability that a clicked example gets a higher score than a non-clicked one (0.5 = chance). It is a *ranking*
  metric: it depends neither on the decision threshold nor on calibration. Log loss is tracked as a complement.

### 1.4 The three tasks

| Task | What is produced | Main constraints | Official evaluation |
|---|---|---|---|
| **1: Embeddings** | One 128-d embedding per video (replaces the one in `item_info.parquet`) | Provided data only; open-source models; user histories may be used, but no end-to-end training with the CTR | Organizers' **fixed** DIN CTR model |
| **2: CTR model** | A click-prediction model | One neural network trained end to end; no ensemble, no data augmentation | `prediction.csv` submission |
| **1 & 2: Cascade** | Both, as **two separate, disjoint models** | Only the 128-d embedding may change; no other data or feature | `prediction.csv` submission |

Since 2026-10-16 the leaderboard is **unified**: only the `Task1&2` column is scored, whatever the task.

### 1.5 Structural facts established by diagnosis

- **User-disjoint split**: 0.000 of the validation and test users appear in train (`scripts/check_leakage.py`).
- **Non-temporal split**: the timestamp ranges of the three splits overlap, with almost identical medians.
- **Padding**: id 0 is reserved (histories are padded with 0, first row of `item_info.parquet`).

### 1.6 Submission format

`submission.zip` containing `prediction.csv` with columns `ID,Task1&2` (click probabilities, `ID` from 0 to 343,024).

---

## 2. Solution architecture

### 2.1 Overview

![Solution architecture](figures/architecture.png)

> **Regenerate the figure** (LaTeX/TikZ only). From the repository root:
>
> ```bash
> cd figures
> pdflatex architecture.tex                                         # produces architecture.pdf
> pdftoppm -png -r 200 -singlefile architecture.pdf architecture    # produces architecture.png (shown above)
> # without pdftoppm: magick -density 200 architecture.pdf architecture.png
> ```
>

### 2.2 Reading the architecture

| Block | Inputs | Processing | Output |
|---|---|---|---|
| **Task 1** (`extract_embeddings.py`) | BERT 768-d + CLIP-RN50 1,024-d of each video; co-viewed video pairs from `hist_seq` (50% of train) | Per-modality L2 normalization, z-score, MLP tower 1792 → 512 → 128, InfoNCE loss | `item_emb_d128.parquet` (row 0 = zero padding) |
| **Task 2** (`train.py`) | History, target video, like/view levels, tags, frozen 128-d embedding | 192-d item representation, Transformer over history ⊕ target, target attention, DCNv2 ∥ MLP | Click probability, `prediction.csv`, `submission.zip` |
| **Orchestration** (`run.py`) | `--task`, `--rows`, `--seed` | Chains extraction, training, merging, ablation | Folders `task2/`, `task1and2/`, `emb_*/`, `compare_*/` |
| **Guards** | Real or synthetic data | `tests/`, `scripts/check_leakage.py`, `embedding_report.json` | Format, leakage and embedding-quality checks |
| **DIN evaluation** (`scripts/prepare_din_eval.py`) | `item_emb_d128.parquet` + organizers' baseline repo | Two arms that differ only in `item_info.parquet` | Validation AUC of the fixed DIN, per arm |

### 2.3 Design principles

1. **Two separate models** (cascade): required by the rules, and practical: the extractor takes about 2 minutes versus about 25 for the CTR at 50% of train.
2. **The embedding reads content only**: a vector exists for *every* video, including rare or new ones.
3. **One shared training subset** (fixed seed) for the embedding and the CTR: the extractor never learns from rows the CTR has not seen.
4. **One entry point** (`run.py`): each task is reproduced by one command, with adjustable seed and training fraction.

---

## 3. Approach and justification per task

### 3.1 Task 1: behavior-aligned embeddings

**Principle.** Learn `f : R^1792 → R^128` so that two videos **watched one after the other** by the same user get close embeddings.

**Mechanism.**

| Step | Detail |
|---|---|
| Content | Provided BERT (768) and CLIP-RN50 (1,024), L2-normalized **per modality**, concatenated (1,792), then z-scored per dimension |
| Positive pairs | Two items of `hist_seq` 1 to 3 positions apart, sampled in a vectorized way; real, distinct items; about 3.8M training pairs (50% of train) |
| Network | `Linear(1792→512)`, `LayerNorm`, `GELU`, `Dropout(0.1)`, `Linear(512→128)`, L2-normalized output; **one network shared** by both sides of a pair (985K parameters) |
| Loss | Symmetric InfoNCE, temperature 0.1, negatives = the other pairs of the batch (4,096); off-diagonal entries naming the **same item** are masked |
| Check | Recall@10 on 20,000 pairs from held-out sequences, compared with a 128-d PCA of the same content |

**Why these choices.**

| Choice | Argument | Alternative discarded |
|---|---|---|
| Content as input, not the identifier | Covers every video, including rare ones; no identifier memorization | Classic item2vec (one row per identifier) |
| Contrastive learning with in-batch negatives | Cheap, scalable, standard; no negative table | Full softmax over 91,717 items |
| L2 normalization + temperature 0.1 | Bounded cosine similarity; consistent with nearest-neighbor retrieval by dot product | MSE loss on embeddings |
| Mask for duplicates in the batch | Popular videos appear several times per batch: without a mask an item is its own negative | No mask |
| Window of 3 positions | Captures local co-consumption without diluting with distant pairs | Pairs over the whole history |
| No label, no target item | The extractor cannot learn an example's label; complies with the rules | Training on clicks |
| Same subset as the CTR | The embeddings never saw rows absent from the CTR | Using all of train |

### 3.2 Task 2: CTR model

**Principle.** Predict the click by comparing the candidate video with the history, then modelling feature interactions.

**Mechanism.**

| Step | Detail |
|---|---|
| Item representation (192-d) | Learned ID embedding (64) ⊕ masked mean of learned tag embeddings (64) ⊕ `Linear + LayerNorm` projection of the **frozen** 128-d embedding (64) |
| History encoding | Each history item is concatenated with the target (384-d) + learned position embedding, then a 2-layer Transformer (4 heads, FFN 768, pre-norm, dropout 0.2, padding mask) |
| Aggregation | Target-guided attention (query = `Linear` of the target, masked softmax) → 384-d history vector |
| Interactions | `[target 192 ⊕ like/view levels 128 ⊕ history 384]` = 704 → `CrossNetV2` (3 layers) **in parallel** with an MLP 1024-512-256 → concatenation (960) → MLP 64-32 → logit |
| Loss and optimization | BCE on logits, AdamW, cosine LR, mixed precision, gradient clipping (norm 5), early stopping on validation AUC |
| Size | 23,762,817 parameters, of which 12,022,913 trainable; the other 11,739,904 are the frozen embedding table |

**Why these choices.**

| Choice | Argument | Alternative discarded |
|---|---|---|
| **Frozen** embedding table + learned projection | Respects "no end-to-end training with the extractor"; the projection lets the CTR adapt the scale | Fine-tuning the embedding inside the CTR |
| Target concatenated to every history item | Target-aware encoding, as in DIN but with a Transformer | Encoding the history alone |
| Learned positions on a right-aligned sequence | Position index equals recency (last interaction = position 49) | Sinusoidal positions |
| Pre-normalization | Stable training without warm-up | Post-norm |
| DCNv2 ∥ MLP | Explicit bounded-degree interactions + MLP capacity | MLP alone |
| No user embedding | Validation and test users are absent from train | `user_id` embedding |
| Timestamps unused | The rules forbid changing input features; gain unmeasured | Temporal features |

### 3.3 Tasks 1 & 2: the cascade

**Principle.** Train the extractor (Task 1), freeze its outputs, then train the CTR (Task 2) with these embeddings in place of the organizers'. Only the 128-d embedding of `item_info.parquet` changes.

| Point | Justification |
|---|---|
| Two disjoint models, never trained jointly | Rule ("joint training is impractical in production") |
| Same seed, subset and hyperparameters for the three ablation arms | Isolate the effect of the embeddings (organizers', PCA, behavior) |
| `item_emb_d128.parquet` as the only contact point | Simple, checkable interface, in the format of `item_info.parquet` (padding row kept) |
| Measurement | +0.0216 AUC on validation **and** on the Codabench test; the PCA alone brings nothing (0.7284 vs 0.7287) |

### 3.4 Relation to the first-place solution

The CTR architecture follows the published first-place solution for Task 2 (Xu et al., arXiv:2505.03543). It is a **standalone PyTorch
reimplementation**, not a contribution of this work, with documented variants:

| Element | First-place report | This repository | Status |
|---|---|---|---|
| Backbone | Transformer + DCNv2 in parallel | Same | Kept |
| History aggregation | Last 16 outputs + max pooling | Target-guided attention over the whole history | Motivated, **not ablated** |
| Multimodal embedding | Raw concatenation of the frozen vector | z-scored, `Linear 128→64` + `LayerNorm` | Motivated, gain **not isolated** |
| Training | Adam, lr 5e-4, batch 128, patience 5 | AdamW (wd 1e-5), cosine LR, batch 1,024, patience 1, 3 epochs | Supported by trials, partly confounded |
| Minor details | n/a | Pre-norm encoders, learned positions, tag mean-pooling | Not ablated |

> **Evidence is borrowed, and the baseline is stronger than this CTR on x2.** The first-place ablation (removing DCNv2: AUC 0.9776 → 0.9632;
> removing the Transformer: 0.9688) was run on the older **x1** data, which had a label leak, and was **not re-run on x2**. On x2, the
> organizers' DIN scores higher than this CTR with the same embeddings (validation AUC 0.7605 vs 0.7434, both on 100% of train, see section 7).
> This CTR is a reimplementation that was not tuned for x2.
>
> The first-place report also names the lever this work addresses: *"Aligning multi-modal embeddings with the downstream CTR task is the key
> to further improving the performance of the model."* The authors concatenated the provided embedding for lack of time, and on x1 adding it hurt
> their DIN baseline (AUC 0.9326 → 0.8577). The Task 1 extractor addresses the same lever with a different method (contrastive learning on
> co-viewed videos; the authors suggest quantization into learnable semantic item embeddings).

---

## 4. Execution workflow

### 4.1 Sequence

```text
 data (Parquet)
        │
        ▼
     run.py ──┬── --task 2 ────────► train.py ───────────────────────────────► task2/submission.zip
              ├── --task 1 ────────► extract_embeddings.py ► merge_embeddings ► task1/item_info.parquet
              │                                                (to evaluate with the organizers' fixed DIN)
              ├── --task 1and2 ────► extract_embeddings.py ► train.py ────────► task1and2/submission.zip
              └── --task compare ──► CTR (organizers) ► CTR (PCA) ► CTR (behavior)  → 3 submissions
```

### 4.2 Commands

| Goal | Command | Outputs | Duration (Kaggle GPU, 50% of train) |
|---|---|---|---|
| Check the install | `pytest -q tests` | `2 passed` | 1 to 2 min (CPU) |
| Task 2 | `python run.py --task 2 --data_dir DATA --out_dir out` | `out/task2/` | about 25 min |
| Task 1 | `python run.py --task 1 --data_dir DATA --out_dir out` | `out/emb_behavior/`, `out/task1/item_info.parquet` | about 2 min |
| Cascade 1 & 2 | `python run.py --task 1and2 --data_dir DATA --out_dir out` | `out/task1and2/` | about 27 min |
| Three-arm ablation | `python run.py --task compare --data_dir DATA --out_dir out` | `out/compare_*/` | about 75 min |
| Another seed | add `--seed 7` | same | same |
| Whole train set | add `--rows 0` | same | about 17 min per epoch |
| Leakage check | `python scripts/check_leakage.py --data_dir DATA` | printed | about 35 s |
| Reproduce the full 100% run | `python train.py --config configs/final.yaml --data_dir DATA --out_dir out_final` | `out_final/` | about 50 min |
| Evaluate embeddings with the fixed DIN | see [10.4](#104-evaluate-your-embeddings-with-the-organizers-fixed-din) | `din_eval/` | about 60 to 70 min per arm |

> `DATA` is the folder containing the five Parquet files. `1and2` is an alias of `1&2` (avoids shell escaping of `&`).

### 4.3 Typical session

1. `pip install -r requirements.txt`, then `pytest -q tests`.
2. `python scripts/check_leakage.py --data_dir DATA` (check the split).
3. `python run.py --task 2 ...` (reference), then `python run.py --task 1and2 ...` (cascade).
4. Check `submission.zip` (columns `ID,Task1&2`, 343,025 rows, `ID` from 0 to n−1, no NaN), then submit it.
5. Optional: evaluate the embeddings with the organizers' DIN (section 10.4).

---

## 5. Implementation

About 1,300 lines of Python (package, entry points, scripts and tests), with no dependency on FuxiCTR (FuxiCTR is only needed to run the organizers' DIN, section 10.4).
Comments and log messages in the source are partly in French.

| File | Role | Mechanism |
|---|---|---|
| `run.py` | Single entry point | Runs each step as a subprocess; forwards `--rows`, `--seed`, `--epochs`, `--device` to both stages; alias `1and2` |
| `train.py` | Task 2: training + submission | Loads the YAML config, applies overrides, sets the seed, loads data, trains, validates, predicts the test set, writes `submission.zip` |
| `predict.py` | Regenerate a submission | Rebuilds the data pipeline, loads `best.pt`, writes `submission.zip` |
| `extract_embeddings.py` | Task 1 | Sources `provided` (128-d PCA of BERT ⊕ CLIP), `behavior` (contrastive extractor), `raw` (recomputed from titles and images); detects columns; writes `item_emb_d128.parquet` with the padding row |
| `mmctr/data.py` | Data | Vectorized Arrow reading (`_list_to_matrix`); `ItemTable` (re-indexing, 0 = padding, tags, standardized frozen table); `_load_split` (useful columns only, fixed-seed subset); `build_data`; `iterate` |
| `mmctr/model.py` | CTR model | `MMCTRModel`: item representation, pre-LN Transformer, target-guided attention, `CrossNetV2` ∥ MLP, empty-history handling |
| `mmctr/engine.py` | Training loop | AdamW on trainable parameters, per-epoch cosine LR, AMP, clipping, early stopping, best-state restore, `write_submission` |
| `mmctr/behavior_embedding.py` | Core of Task 1 | `sample_pairs` (co-viewed pairs), `Tower`, symmetric InfoNCE with duplicate mask, `recall_at_k`, JSON report |
| `mmctr/utils.py` | Utilities | Seeds, YAML reading, timestamped logger |
| `configs/default.yaml` | Reference configuration | 50% of train, selected hyperparameters (section 6) |
| `configs/final.yaml` | Reported full run | 100% of train, `seq_len 64` (legacy of an override, see section 6) |
| `configs/smoke.yaml` | CPU tests | Tiny model |
| `scripts/make_synthetic_data.py` | Test data | Mini dataset with the exact x2 schema and a group structure |
| `scripts/merge_embeddings.py` | Task 1 → fixed DIN | Replaces the embedding column of `item_info.parquet`, padding row kept |
| `scripts/prepare_din_eval.py` | Fixed-DIN evaluation | Builds the `ref` and `std` arms from the organizers' repo, then collects the validation AUCs |
| `scripts/check_leakage.py` | Leakage check | Timestamp ranges, user overlap, "future" rate per label; stops if users are disjoint |
| `tests/test_smoke.py` | End-to-end tests | Task 2 (AUC > 0.7, submission format) and behavior cascade (recall@10, padding row) on synthetic data |
| `notebooks/mmctr_kaggle.ipynb` | Run on Kaggle | Locates data and repo, runs tests, tasks, ablation, leakage check |
| `notebooks/din_evaluation_kaggle.ipynb` | Fixed-DIN evaluation on Kaggle | Clones the baseline, prepares the arms, trains, collects, writes the submission file |
| `figures/architecture.tex` | Figure | TikZ source of the overview |

---

## 6. Hyperparameters and fixed settings

### 6.1 Data and preprocessing

| Parameter | Value | Justification |
|---|---|---|
| Share of train | 50% (3,077,770 rows), random subset with fixed seed (0) | Halves compute; same subset for embedding and CTR; validation and test always complete |
| `seq_len` | 50 | Actual length of `hist_seq` |
| `max_tags` | 5 | Width of `item_tags` |
| Side variables | `likes_level`, `views_level` (shifted by +1, vocabulary 12) | 0 reserved for padding |
| Embedding table | Standardized per dimension, zero padding row | Homogeneous scale with the other inputs |
| Columns read | History, target, side variables, label, `ID` | `hist_seq_ts`, `timestamp`, `user_id` ignored (memory, compliance) |

### 6.2 Extractor (Task 1)

| Parameter | Value | Status |
|---|---|---|
| Co-occurrence window | 3 positions | Fixed in advance, **not tuned** |
| Temperature τ | 0.1 | Fixed in advance, **not tuned** |
| Pairs | 4M sampled (3,800,227 train, 20,000 evaluation) | Fixed |
| Batch | 4,096 | Fixed |
| Epochs | 2 | Fixed |
| Network | 1792 → 512 → 128, `LayerNorm`, `GELU`, dropout 0.1 | Fixed |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 | Fixed |
| Held-out sequences | Rows whose index is a multiple of 20 (~5%) | Fixed |

### 6.3 CTR model

| Parameter | Value | Justification |
|---|---|---|
| `emb_dim` | 64 (item 192-d, sequence 384-d) | 128 tested and rejected (see 6.5) |
| Transformer | 2 layers, 4 heads (dimension 96), FFN 768, pre-LN | Capacity / cost trade-off |
| Dropout | 0.2 (Transformer and MLPs; none in the cross network) | Overfitting seen at 4 epochs |
| Cross network | 3 layers | Usual value for DCNv2 |
| Deep MLP / head | 1024-512-256 / 64-32 | Usual values |

### 6.4 Training

| Parameter | Value | Justification |
|---|---|---|
| Optimizer | AdamW, `lr 5e-4`, `weight_decay 1e-5` | Selected after trials (6.5) |
| Batch | 1,024 | Fits in GPU memory with mixed precision |
| Epochs / patience | 3 / 1 | A 4th epoch degraded validation at 2M rows |
| Scheduler | Per-epoch cosine (`T_max = epochs`, `min_lr 1e-6`): LR about 5e-4, 3.75e-4, then 1.25e-4 | Regularizes a model that overfits quickly |
| Gradient clipping | Norm 5.0 | Robustness to spikes |
| Mixed precision | On GPU | Speed |
| Seed | 2025 (variability check: 7) | Reproducibility |

### 6.5 Trials (validation AUC, 2M rows unless stated)

| Trial | Result | Decision |
|---|---|---|
| Reference (2 epochs, `wd 1e-6`, constant LR) | 0.7095 | Starting point |
| PCA embeddings (2 epochs) | 0.7086 | No gain |
| `emb_dim 128`, dropout 0.1 (3 epochs) | 0.7047; about 2.5× slower | Rejected |
| `wd 1e-5` + cosine LR (4 epochs) | 0.7169 at epoch 3; 0.7135 at epoch 4 | Kept with 3 epochs. *Caution: confounded with one extra epoch relative to the reference.* |
| Full run 100% (`final.yaml`, 3 epochs) | 0.7434 | Reported |

### 6.6 Organizers' fixed DIN (section 7.3)

Run unchanged from `reczoo/WWW2025_MMCTR_Challenge` with FuxiCTR 2.3.10. Settings seen in the logs: DIN with `embedding_dim 64`,
`embedding_regularizer 1e-6`, `learning_rate 1e-3`, `batch_size 8192`, `net_dropout 0.1`, `net_regularizer 0`, `dnn_hidden_units [1024, 512, 256]`,
`attention_hidden_units [512, 256]`, `max_len 64`, early stopping patience 3, learning rate reduced on plateau, 8,341,506 parameters, trained on
the **whole** train set. The `--quick` option restricts the provided tuning grid to the single configuration above.

### 6.7 What was fixed without tuning (for transparency)

All extractor hyperparameters; the CTR dimensions (except `emb_dim`); `patience`; clipping; batch size. They were not optimized, which leaves room
for improvement (section 8). `configs/final.yaml` keeps `seq_len: 64` to match the reported run: histories have length 50, so 14 positions are
masked padding, with no effect on the model but about 28% extra compute.

---

## 7. Results and interpretation

All values are AUC. Training on Kaggle (GPU); validation = 340,220 examples; test = 343,025 examples.

### 7.1 Main results

| Configuration | Train share | Validation AUC | Codabench test AUC |
|---|---|---|---|
| Task 2, organizers' embeddings (seed 2025) | 50% | 0.7287 | **0.7280** |
| Task 2, organizers' embeddings (seed 7) | 50% | 0.7285 | not submitted |
| PCA of BERT + CLIP (seed 2025) | 50% | 0.7284 | not submitted |
| **Cascade, behavior embeddings (seed 2025)** | 50% | **0.7503** | **0.7496** |
| **Cascade, behavior embeddings (seed 7)** | 50% | **0.7500** | not submitted |
| Task 2, organizers' embeddings | 100% | 0.7434 | not submitted |
| Organizers' fixed DIN, organizers' embeddings (`--quick`) | 100% | 0.7605 | not submitted |
| Organizers' fixed DIN, behavior embeddings (`--quick`) | 100% | **0.7749** | not submitted |

### 7.2 Ablation at 50%: validation AUC per epoch

| Embeddings | Seed | Epoch 1 | Epoch 2 | Epoch 3 | Validation loss | Recall@10 |
|---|---|---|---|---|---|---|
| Organizers' | 2025 | 0.7051 | 0.7209 | 0.7287 | 0.4471 | n/a |
| Organizers' | 7 | 0.7056 | 0.7223 | 0.7285 | 0.4474 | n/a |
| PCA | 2025 | 0.7031 | 0.7204 | 0.7284 | 0.4470 | 0.0114 |
| **Behavior** | 2025 | 0.7268 | 0.7440 | **0.7503** | 0.4354 | 0.0305 |
| **Behavior** | 7 | 0.7287 | 0.7432 | **0.7500** | 0.4358 | 0.0281 |

### 7.3 Evaluation with the organizers' fixed DIN (Task 1 protocol)

Same DIN, same data, same configuration; **only `item_info.parquet` differs** (`ref` = organizers' embeddings, `std` = this work's embeddings
standardized per dimension, padding row zero). One configuration (`--quick`), one seed, validation AUC.

| Epoch | `ref` | `std` | Gap |
|---|---|---|---|
| 1 | 0.7364 | 0.7524 | +0.0160 |
| 2 | 0.7522 | 0.7668 | +0.0146 |
| 3 | 0.7605 | 0.7730 | +0.0124 |
| 4 | 0.7605 | 0.7749 | +0.0143 |
| **Best (early stopping)** | **0.7605** (loss 0.4276) | **0.7749** (loss 0.4202) | **+0.0143** (loss −0.0074) |

Both arms start overfitting after epoch 3 or 4 and stop on early stopping (epoch 6 for `ref`, epoch 7 for `std`). Training took about 61 and 70 minutes.

### 7.4 Interpretation

1. **The gain is real and confirmed outside the selection.** +0.0216 AUC on validation (0.7503 − 0.7287) **and** on the Codabench test (0.7496 − 0.7280). The validation → test drop is 0.0007 for both submissions, so the optimism due to selecting on validation is very small.
2. **It comes from alignment with behavior, not from recompressing the content.** A PCA of the same content gives 0.7284, the same as the organizers' embeddings.
3. **It is reproducible.** +0.0216 (seed 2025) and +0.0215 (seed 7), with a seed-to-seed difference of 0.0002 to 0.0003 in final AUC (two seeds: a rough estimate).
4. **The signal is immediately usable.** The gain is already +0.022 at epoch 1, and the validation loss also falls (0.4471 → 0.4354): it is not only a ranking effect.
5. **The extractor learns behavioral structure.** Recall@10 of co-viewed pairs is 2.7 times higher than the PCA (0.0305 / 0.0281 vs 0.0114 / 0.0117).
6. **The gain transfers to a different model.** With the organizers' fixed DIN, the embeddings improve validation AUC by +0.0143 and are ahead at each of the first four epochs. This is smaller than +0.0216 with this CTR; models, baselines (0.7605 vs 0.7287) and training shares (100% vs 50%) differ, and the causes were not tested. The check is one configuration and one seed.
7. **More data helps.** Going from 50% to 100% of train improves Task 2 from 0.7287 to 0.7434 (+0.0147). The cascade was not run at 100%.
8. **This CTR is not the strongest model on x2.** With the same organizers' embeddings, the fixed DIN reaches 0.7605 vs 0.7434 for this CTR (both validation, 100% of train). Possible reasons, untested: settings inherited from x1, overfitting of this CTR (train loss 0.41 vs 0.44 validation at 50%; the ID embedding holds 5.87M parameters), implementation differences. The embedding gain is visible on both models.

### 7.5 Validity of the measurements

- **Leakage**: no leakage through a user's own history is possible (validation and test users are absent from train). The split is not temporal: an embedding learned on train can reflect co-occurrences from *other* users more recent than the evaluated example, which is the usual setting of a random user split and also applies to the CTR itself.
- **Comparisons**: seed, subset and hyperparameters constant between arms.
- **Opposite bias**: on the CTR's training rows, the embeddings have seen those users' histories, which validation and test users do not have; this tends to *under*estimate the gain.
- **Not comparable**: scores published for the old x1 version (label leak), such as 0.98 for the first place.

### 7.6 Measured costs (Kaggle GPU)

| Step | Duration |
|---|---|
| Extractor (including loading) | about 2 min (25 to 35 s per epoch) |
| CTR at 50% of train | about 7.5 min per epoch, about 25 min for 3 epochs including test |
| CTR at 100% of train | about 17 min per epoch |
| CTR with `emb_dim 128` | about 2.5× longer |
| Fixed DIN (100% of train) | about 10 min per epoch, 61 to 70 min per arm |

---

## 8. Limitations and improvements

### 8.1 Limitations

| Limitation | Consequence | Path |
|---|---|---|
| Cascade evaluated at 50% of train only | Gain at full scale unknown | `run.py --task 1and2 --rows 0` |
| Two seeds only (PCA: one; DIN: one) | Variability roughly estimated | 5 seeds, bootstrap on validation |
| Epoch and hyperparameter selection on validation | Validation AUC slightly optimistic | Confirmed by the test (gap 0.0007); user-level cross-validation |
| Extractor hyperparameters not tuned | Gain probably sub-optimal | Sweep window, temperature, width, epochs |
| Extractor probably under-trained | Loss 7.58 → 7.38 in 2 epochs vs about 8.3 for random scores; recall@10 still rising | Train longer with a decaying LR |
| In-batch negatives drawn by popularity | Popular videos penalized too much | Uniform negatives, popularity correction (logQ) |
| Recall@10 held out by row, not by user | Internal indicator somewhat optimistic | Split by `user_id` |
| Fixed DIN: one configuration, one seed, validation only | Task 1 evaluation is partial | Full provided grid, more seeds, test submission |
| `raw` variant of the embeddings (unstandardized) not tested with the DIN | Effect of embedding scale not isolated | Run the `raw` arm |
| No item2vec / identifier-based baseline | Cannot separate "content network" from "any behavioral signal" | Train one embedding per ID on the same pairs |
| This CTR below the organizers' DIN on x2 | CTR not tuned for x2 | Ablate and tune (8.2) |
| `--source raw` and `predict.py` not run on real data | Code not validated | Run them |

### 8.2 Improvements, by area

**Task 1 (ordered by cost).** Train longer (5 to 10 epochs) with a decaying LR; sweep window (1, 3, 5, 10), temperature (0.05 to 0.2), width and batch;
add uniformly drawn negatives and a popularity correction; add `item_tags` (and possibly like/view levels) to the tower input (check the rules);
train on 100% of the train histories; sample pairs evenly per user; weight pairs by time gap using `hist_seq_ts` (rule check needed); asymmetric
"next video" objective; per-modality towers with modality dropout; fine-tune the encoders in `raw` mode.
*Controls worth adding*: an item2vec baseline, text-only and image-only variants, recall@10 split by user and by item popularity, a random-init tower.
*Avoid for now*: training embeddings with click labels, or on test-user histories.

**Task 2.** Ablate target attention vs last-16 + max pooling, and the projection vs raw concatenation; dedicated dropout and weight decay on the ID embedding;
per-step schedule with warm-up; data resident on GPU in `int32`, `torch.compile`; cross-attention or a light DIN variant (cost `O(B·L·D²)`);
temporal features (rule check needed). *Forbidden for Task 2: ensembles, data augmentation.*

**Engineering.** Pinned versions, deterministic mode, configuration and versions stored in the checkpoint, targeted unit tests (`_list_to_matrix`, `ItemTable`,
`sample_pairs`), continuous integration.

---

## 9. Compliance with the rules

| Rule | How it is met | Where |
|---|---|---|
| No external data | Only the five provided files are read | `mmctr/data.py`, `extract_embeddings.py` |
| Open-source models only | PyTorch; BERT/CLIP embeddings provided; `--source raw` only uses open models | `extract_embeddings.py` |
| Extractor and CTR **separate**, never end to end | Frozen embedding table in the CTR; two independent steps | `mmctr/model.py`, `run.py` |
| Only the 128-d embedding changes (Tasks 1 & 2) | The CTR reads the same files; `merge_embeddings.py` only replaces the embedding column, padding row kept | `scripts/merge_embeddings.py` |
| CTR: one network, end to end | A single `MMCTRModel`, trained with one loss | `mmctr/model.py`, `mmctr/engine.py` |
| No ensemble, no trees, no augmentation | No model or data averaging at training | none |
| Training histories allowed for Task 1 | Used without label or target item, on the train split only | `mmctr/behavior_embedding.py` |
| No change to input variables | `timestamp` and `hist_seq_ts` unused | `mmctr/data.py` |
| Fixed DIN for Task 1 evaluation | Organizers' code run unchanged; only `item_info.parquet` differs between arms. `--quick` restricts the provided tuning grid to one configuration, so it is an internal comparison; the provided grid (embedding_dim 32/64 × embedding_regularizer 1e-6/1e-7) was not run | `scripts/prepare_din_eval.py` |
| Submission format `ID,Task1&2` | `prediction.csv` in `submission.zip`, checked (343,025 rows, `ID` 0 to n−1). The organizers' `prediction.py` writes a `Task1` column, renamed to `Task1&2` before zipping | `mmctr/engine.py`, `notebooks/din_evaluation_kaggle.ipynb` |
| MIT or Apache 2.0 license for awarded teams | MIT | `LICENSE` |

---

## 10. Reuse guide

### 10.1 Installation

```bash
git clone <repository-url> && cd mmctr-challenge
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch, numpy, pandas, pyarrow, scikit-learn, pyyaml, tqdm (+ transformers, pillow for --source raw)
pytest -q tests                          # 2 end-to-end tests on synthetic data (CPU)
```

### 10.2 Data

Download MicroLens_1M_x2 (ModelScope: `reczoo/MicroLens_1M_x2`, archive of about 866 MB) and extract the five Parquet files into a `DATA` folder.
On Kaggle or Colab, write outputs to the working directory (inputs are read-only).

### 10.3 Common uses

```bash
python run.py --task 2     --data_dir DATA --out_dir out                # CTR, organizers' embeddings
python run.py --task 1and2 --data_dir DATA --out_dir out                # full cascade
python run.py --task 1and2 --data_dir DATA --out_dir out --seed 7       # another seed
python run.py --task 1and2 --data_dir DATA --out_dir out --rows 0       # whole train set
python train.py --data_dir DATA --item_emb my_embeddings.parquet --out_dir out_my_emb   # your own embeddings
python predict.py --ckpt out/task1and2/best.pt --item_emb out/emb_behavior/item_emb_d128.parquet   # regenerate a submission
```

### 10.4 Evaluate your embeddings with the organizers' fixed DIN

Needs a GPU, FuxiCTR 2.3.10 and the organizers' repository. The organizers' README recommends Python 3.12.3; the evaluation reported here ran on Kaggle with
Python 3.13 without problems. `notebooks/din_evaluation_kaggle.ipynb` runs all of it; the same steps by hand:

```bash
git clone https://github.com/reczoo/WWW2025_MMCTR_Challenge BASELINE
pip install "fuxictr==2.3.10" polars "ray[data]>=2.52.0" pydantic h5py

# 1) build the two arms: ref (organizers' embeddings) and std (yours, standardized, padding row zero)
python scripts/prepare_din_eval.py prepare --data_dir DATA --emb out/emb_behavior/item_emb_d128.parquet \
       --baseline BASELINE --out_root din_eval --variants ref std --quick      # drop --quick for the full provided grid

# 2) train each arm (run from the arm's folder; each arm has its own checkpoints and results)
(cd din_eval/din_ref && python run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_01.yaml --gpu 0)
(cd din_eval/din_std && python run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_01.yaml --gpu 0)

# 3) best validation AUC per arm and the gap
python scripts/prepare_din_eval.py collect --out_root din_eval

# 4) optional: test predictions; the organizers' prediction.py writes a `Task1` column, rename it to `Task1&2` before submitting
```

The loader of the organizers indexes `item_info.parquet` by row position, so row *i* must be item *i* and row 0 must stay the zero padding row; the script checks this.
Use `--variants ref std raw` to also test the unstandardized embeddings.

### 10.5 Plug in your own embeddings (Task 2 or cascade)

Provide a Parquet file with columns `item_id` and `item_emb_d128` (128 floats), **including the `item_id = 0` row set to zero**, then pass
`--item_emb path.parquet` to `train.py`. The dimension is not imposed by the model (the projection adapts), but the rules require 128.

### 10.6 Adapt to another dataset

Everything goes through the YAML (`configs/default.yaml`):

| Key | Role |
|---|---|
| `data.dir`, `train`, `valid`, `test`, `item_info` | File paths |
| `data.seq_col` / `seq_len` | History column and length (right-aligned, 0 = padding) |
| `data.side_cols` | Categorical side variables (integers ≥ 0); ignored if absent |
| `data.max_tags` | Width of `item_tags` (0 = padding) |
| `data.emb_col` | Embedding column (detected by the `item_emb` prefix if absent) |
| `data.max_train_rows` | Share of train (`null` = all) |
| `output.id_col`, `pred_columns`, `csv_name` | Submission format |

Data contract: `item_info` with `item_id` (equal to the row index), `item_tags` (list of integers) and an embedding; id 0 reserved for padding; binary labels in train and validation.

### 10.7 Change the model or the extractor

| To change… | Edit |
|---|---|
| Size of the Transformer, cross network, MLP | `model` section of the YAML |
| Optimizer, LR, scheduler, epochs | `train` section of the YAML |
| Window, temperature, number of pairs, extractor epochs | `extract_embeddings.py` arguments (`--window`, `--tau`, `--pairs`, `--epochs`, `--batch`) |
| Pair sampling (for example time weighting) | `sample_pairs` in `mmctr/behavior_embedding.py` |
| CTR architecture | `MMCTRModel` in `mmctr/model.py` |

### 10.8 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `KeyError: history column not found` | Different column name | Set `data.seq_col` |
| GPU out of memory | Batch too large | `train.py --batch_size 512` (with `run.py`: edit `train.batch_size` in the YAML) |
| RAM out of memory | Too many rows | `run.py --rows 1000000` (or `train.py --max_train_rows 1000000`) |
| `--task 1&2` fails in the shell | `&` is interpreted | Use `--task 1and2` |
| Slightly different results on other hardware | No strict deterministic mode | Fix the seed, accept ±0.0003 AUC |
| Embedding column not found | Name differs from `item_emb_d128` | Rename the column or set `data.emb_col` |
| Write refused on Kaggle | Read-only input folder | Write to `/kaggle/working` |
| Fixed-DIN arms give identical results | Same checkpoint folder reused | Use one folder per arm (`prepare_din_eval.py` does this) |

### 10.9 Outputs

`out/task2/`, `out/task1and2/`: `best.pt`, `prediction.csv`, `submission.zip` · `out/emb_behavior/`: `item_emb_d128.parquet`, `embedding_report.json` · `out/task1/item_info.parquet` · `din_eval/din_*/`: checkpoints, logs, `DIN_microlens_mmctr_tuner_config_01.csv`.

### 10.10 License

MIT (see `LICENSE`). If you reuse this code, cite this repository and the paper whose CTR architecture it follows (section 12).

---

## 11. Validation status and attribution

### 11.1 What was run

- **On the real MicroLens_1M_x2 dataset (Kaggle, GPU)**: loading of the five files; Task 2 at 50% and 100% of train; `extract_embeddings.py` in `provided` and `behavior` modes; `run.py` (tasks 2, 1, 1 & 2, compare); `merge_embeddings.py`; `submission.zip` format; two Codabench submissions (seed 2025, 50% of train): **0.7496** (cascade) and **0.7280** (Task 2).
- **Fixed-DIN evaluation** (organizers' baseline, FuxiCTR 2.3.10, `--quick`, one seed): both arms trained and compared on validation (section 7.3). Test predictions were generated for both arms (343,025 rows, `Task1&2`) but **not submitted**.
- **Leakage check**: 0.000 of the validation and test users appear in train. The current version of the script, which stops cleanly in that case, was only tested on synthetic data (one set without leakage, one set with a deliberate leak).
- **On synthetic data** with the x2 schema: the two tests (`tests/test_smoke.py`).

### 11.2 What was not done

Full provided DIN grid; DIN test submission (so no test AUC for the DIN); unstandardized (`raw`) embeddings with the DIN; cascade at 100% of train; `--source raw` extraction; `predict.py` on real data;
tuning of the extractor; more than two seeds; an item2vec baseline; leaderboard rank (see the challenge page).

### 11.3 Technologies

- **Used and exercised**: Python, PyTorch (models, training, mixed precision), PyArrow and pandas (Parquet), NumPy, scikit-learn (PCA, AUC, log loss), PyYAML, tqdm, pytest, Kaggle (GPU), ModelScope (download).
- **FuxiCTR 2.3.10** (with polars, ray): used **only** to run the organizers' fixed DIN baseline for the Task 1 evaluation. The CTR model of this repository does not depend on it.
- **Provided, not recomputed**: BERT (768-d) and CLIP-RN50 (1,024-d) embeddings of `item_raw_feature.parquet`; the reference embedding of `item_info.parquet`.
- **Present but never run**: `transformers` and `pillow` (`--source raw` mode).

### 11.4 Originality

The CTR architecture reproduces a published approach. The extractor combines known techniques (item2vec, InfoNCE, a content tower): it is a motivated,
simple design choice, not an invention. The contribution of this work is the combination, its rule-compliant integration, and the evaluation method
(multi-seed ablation, PCA negative control, leakage check, transfer to the organizers' DIN, honesty about limits).

---

## 12. References and repository layout

### 12.1 References

- MM-CTR challenge page (Codabench, competition 5372); dataset `reczoo/MicroLens_1M_x2` (ModelScope); baseline `reczoo/WWW2025_MMCTR_Challenge` (FuxiCTR).
- First-place solution: Xu et al., arXiv:2505.03543.
- Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale* (MicroLens), 2023.
- Wang et al., *DCN V2*, WWW 2021 · Zhou et al., *Deep Interest Network*, KDD 2018 · Vaswani et al., *Attention Is All You Need*, 2017.
- Devlin et al., *BERT*, 2019 · Radford et al., *CLIP*, 2021 · van den Oord et al., *Contrastive Predictive Coding (InfoNCE)*, 2018 · Barkan and Koenigstein, *Item2Vec*, 2016.

### 12.2 Repository layout

```text
mmctr-challenge/
├── README.md  LICENSE  requirements.txt  .gitignore
├── run.py  train.py  predict.py  extract_embeddings.py        # entry points
├── configs/      default.yaml  final.yaml  smoke.yaml
├── mmctr/        data.py  model.py  engine.py  behavior_embedding.py  utils.py
├── scripts/      make_synthetic_data.py  merge_embeddings.py  prepare_din_eval.py  check_leakage.py
├── tests/        test_smoke.py
├── notebooks/    mmctr_kaggle.ipynb  din_evaluation_kaggle.ipynb
└── figures/      architecture.tex  (+ architecture.pdf / architecture.png to generate)
```

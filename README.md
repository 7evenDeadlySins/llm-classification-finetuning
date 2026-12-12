# LLM Classification Finetuning

Compare two responses to a shared prompt and predict **A wins, B wins, or tie** for the [Kaggle competition](https://www.kaggle.com/competitions/llm-classification-finetuning).

The project provides a frozen prompt-grouped holdout, frozen and LoRA Skywork reward-model classifiers, validation reports, and full-data checkpoint builds. Model workflows require **one CUDA GPU**.

## Start here

```bash
uv sync --locked                              # 1. Install locked Python 3.14+ dependencies
uv run model SR2-Qwen3-4B-lora                # 2. Validate on the frozen 11,495-row holdout
uv run result                                 # 3. Synthesize PNG + XLSX report in results/comprehensive/
uv run model SR2-Qwen3-4B-lora --build        # 4. Build full-data checkpoint + merged backbone
```

1. Follow [getting started](docs/guides/getting-started.md) to configure `.env` and offline Hugging Face caches.
2. Start directly from the saved processed split, or [prepare or merge data](docs/reference/data-preparation.md) from raw sources.
3. Run single models with `uv run model` or batch queues with [`scripts/validate.py`](scripts/validate.py) and [`scripts/build.py`](scripts/build.py) (see [commands](docs/reference/commands.md)).
4. For remote GPU runs (`!validate.ipynb`, `!build.ipynb`, and `Colab_G4.js`/`Colab_H100.js`), use the [Colab workflow](docs/workflows/colab.md). For competition scoring, follow the [Kaggle agent workflow](docs/workflows/kaggle-agent-workflow.md) and [Kaggle submission guide](docs/workflows/kaggle-submission.md).

```mermaid
flowchart LR
    Data["Processed split & external merge"] --> Val["Holdout validation<br/>(uv run model / scripts/validate.py)"]
    Val -- "Exit 75 (epoch saved)" --> Val
    Val -- "Exit 0" --> Rep["PNG & XLSX report<br/>(uv run result)"]
    Data --> Build["Full-data build<br/>(--build / scripts/build.py)"]
    Build -- "Exit 75 (epoch saved)" --> Build
    Build -- "Exit 0" --> Kaggle["Publish to Kaggle Models<br/>& run submit.ipynb (T4 x2)"]
```

LoRA jobs on real external rows commit a resumable checkpoint after every optimizer update. On Colab Drive, a background writer saves these updates in order while training continues. After one joint epoch is saved, the job pauses with exit status `75`. Re-run the same command or Colab notebook until exit status `0` confirms all outputs are published. See [resuming joint training](docs/reference/caching.md#resuming-joint-training).

## Datasets and presets

`config.yaml` and `configs/*.yaml` are independent, complete presets (no inheritance) and remain the sole authority for parameter values. Both tie-supplement paths (`train_supplement_path`, `build_supplement_path`) are currently disabled (`null`) in all presets.

| Preset | Dataset | External selection | LoRA validation mode | Target hardware |
| --- | --- | --- | --- | --- |
| [config.yaml](config.yaml) | `external_merged` (220,492 rows) | Ranked via `external_english_rarity_rank.csv` (matches Kaggle token budget & tie share) | [Two-stage validation](docs/reference/data-preparation.md#two-stage-lora-validation) | Colab G4 (96 GB, BF16/SDPA) |
| `configs/1.yaml`–`7.yaml` | `external_merged` (220,492 rows) | All 163,015 external train rows (`external_rank_path: null`) | Two-stage validation (192,621 → 68,919 rows) | Colab G4 (96 GB, BF16/SDPA) |
| `configs/1_H100.yaml` | `external_merged` (220,492 rows) | All 163,015 external train rows (`external_rank_path: null`) | Two-stage validation | Colab H100 (80 GB, BF16/SDPA) |
| `configs/l1.yaml` | `lmsys33k` (78,540 rows; Kaggle + LMSYS + ranked Arena ties) | Fixed saved table (`external_rank_path: null`) | Single-stage against the same 11,495 holdout rows | Colab G4 (96 GB, BF16/SDPA) |

Data utilities under `data/` include [merge_external_data.py](data/merge_external_data.py), [generate_synthetic_tie.py](data/generate_synthetic_tie.py), and [generate_tie_duplicate.py](data/generate_tie_duplicate.py). See [data preparation](docs/reference/data-preparation.md) and [LMSYS33K data notes](data/processed/lmsys33k/README.md).

## Model profiles

Selectors and YAML section names are case-sensitive. Both active profiles train and predict on original A/B orientations only, pool the last real token of each branch, and share the fixed tie coefficient `t` (default `√5 ≈ 2.236068`). `ALL` runs configured frozen SR2 before LoRA.

| CLI selector | YAML section / checkpoint dir | Backbone and classifier |
| --- | --- | --- |
| `SR2-Qwen3-4B` | `SR2_Qwen3_4B` | Frozen Skywork reward-trained Qwen3-4B; SR2 head; shares feature/head caches with warmup |
| `SR2-Qwen3-4B-lora` | `SR2_Qwen3_4B_lora` | Skywork reward-trained Qwen3-4B LoRA; swap-equivariant three-class head |

Retired profiles and historical formats live in [migration](docs/archive/migration.md).

## Documentation

### Core & Agent Entry Points
- [AGENTS.md](AGENTS.md) — Agent rules, essential commands, task routing, and critical gotchas
- [structure.md](structure.md) — Codebase map, module ownership, runtime flow, and core invariants

### Guides (`docs/guides/`)
- [Getting started](docs/guides/getting-started.md) — Install dependencies, configure `.env`, and run a first validation
- [Troubleshooting](docs/guides/troubleshooting.md) — Diagnose setup, input, cache, GPU, and report failures

### Reference (`docs/reference/`)
- [Commands](docs/reference/commands.md) — CLI modes, checkpoints, cache refresh, and batch scripts
- [Configuration](docs/reference/configuration.md) — YAML fields, defaults, paths, GPU settings, and token budgets
- [Data preparation](docs/reference/data-preparation.md) — Grouping, balancing, original-only schema, and external merging
- [Recommended external data](docs/reference/recommended-external-data.md) — Active external sources, deduplication rules, and integration notes
- [External training data](docs/reference/external-training-data.md) — Candidate multi-turn human preference datasets and label semantics
- [Model workflows](docs/reference/models.md) — Validate/build frozen or LoRA SR2 and inspect build outputs
- [LoRA training](docs/reference/lora.md) — Head math, warmup, batch packing, dynamic checkpoint depth, and memory tuning
- [Caching and Python APIs](docs/reference/caching.md) — Cache keys, multipart storage, and CPU preparation APIs
- [Reports](docs/reference/reports.md) — Predictions, config snapshots, timings, and GPU memory peaks

### Workflows (`docs/workflows/`)
- [Colab](docs/workflows/colab.md) — Remote Drive setup, cache persistence, and notebook behavior
- [Kaggle submission](docs/workflows/kaggle-submission.md) — Prepare model inputs and run the offline T4 x2 submission notebook
- [Kaggle agent workflow](docs/workflows/kaggle-agent-workflow.md) — End-to-end guide for publishing models to Kaggle and submitting

### Reports & Archive (`docs/reports/`, `docs/archive/`)
- [Data source audit (2026-11-17)](docs/reports/data-source-audit-2026-11-17.md) — Validation regression analysis, distribution shifts, and tie semantics
- [Kaggle results (2026-11-19)](docs/reports/kaggle-results-2026-11-19.md) — Test scores and config diffs for LMSYS33K full-data builds
- [Migration](docs/archive/migration.md) — Retired selectors, old config keys, archived SR2 heads, and five-fold artifacts

The active config is [config.yaml](config.yaml); [configs/](configs/) holds independent complete presets. Frozen SR2 and warmup extraction budgets are sized for Colab G4 (RTX PRO 6000 Blackwell, 96 GB VRAM) with BF16 and fused SDPA.

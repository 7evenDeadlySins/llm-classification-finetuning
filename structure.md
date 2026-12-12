# Codebase Reference

Architectural map of module ownership, runtime flow, generated artifacts, and system invariants. Keep user interaction in CLI modules, orchestration in pipelines, and domain behavior in focused classes. Prefer package public exports to private cross-package helpers.

## Documentation boundaries

| Document / Directory | Owns |
| --- | --- |
| [AGENTS.md](AGENTS.md) | Agent working rules, essential commands, task-to-doc routing, and critical gotchas |
| [README.md](README.md) | Project overview, quick start, active profiles, and top-level navigation |
| `docs/guides/` | Local setup ([getting-started.md](docs/guides/getting-started.md)) and failure diagnosis ([troubleshooting.md](docs/guides/troubleshooting.md)) |
| `docs/reference/` | Authoritative specs: CLI ([commands.md](docs/reference/commands.md)), YAML/defaults ([configuration.md](docs/reference/configuration.md)), data ([data-preparation.md](docs/reference/data-preparation.md), [recommended-external-data.md](docs/reference/recommended-external-data.md), [external-training-data.md](docs/reference/external-training-data.md)), models/training ([models.md](docs/reference/models.md), [lora.md](docs/reference/lora.md)), caches/APIs ([caching.md](docs/reference/caching.md)), and reporting ([reports.md](docs/reference/reports.md)) |
| `docs/workflows/` | Operational runbooks: [colab.md](docs/workflows/colab.md), [kaggle-submission.md](docs/workflows/kaggle-submission.md), and [kaggle-agent-workflow.md](docs/workflows/kaggle-agent-workflow.md) |
| `docs/reports/` | Read-only dated audits and competition results ([data-source-audit-2026-11-17.md](docs/reports/data-source-audit-2026-11-17.md), [kaggle-results-2026-11-19.md](docs/reports/kaggle-results-2026-11-19.md)) |
| `docs/archive/` | Historical migrations and retired profiles ([migration.md](docs/archive/migration.md)) |
| This file | Runtime flow, entry points, module ownership, artifact map, and core invariants |

Keep detailed behavior in its owning guide and link to it here. Preset parameter values belong in YAML; parser defaults belong in [configuration.md](docs/reference/configuration.md). Preserve historical run snapshots and reports when updating current docs.

## Runtime flow

```mermaid
flowchart TD
    Raw["Raw training CSV"] --> Prep["Grouped original-only split"]
    Prep --> Saved["Saved Kaggle split"]
    Saved --> Merge["Frozen-holdout hard-vote merge"]
    External["Pinned real preference releases"] --> Merge
    Merge --> Data["Saved merged data"]
    Ranking["Optional external ranking CSV"] --> Selection["Scope-specific external selection"]
    Data --> Selection
    Selection --> Validate["Holdout validation"]
    Selection --> Warmup["Train-only head-warmup cache"]
    Selection --> Build["Full-data build"]
    TrainTies["Optional train supplement"] --> Validate
    TrainTies --> Warmup
    BuildTies["Optional build supplement"] --> Build
    Validate --> Run["Predictions, metrics, config"]
    Run --> Report["PNG and XLSX report"]
    Build --> Checkpoint["SR2 adapter/head checkpoint"]
    Build --> Merged["Merged backbone and tokenizer"]
    Build --> Head["Frozen SR2 head checkpoint"]
```

The tracked processed split enters this flow without downloading raw data. Validation does not write production checkpoints; full-data builds combine Kaggle train and validation IDs (plus eligible external rows). Frozen SR2 saves only `head[_TAG].pt`; LoRA builds save `adapter[_TAG].pt` and export `merged[_TAG]/`. Paths and `.env` resolve from the process working directory, except batch scripts which resolve from the project root. See [path resolution](docs/reference/configuration.md#configuration-files-and-paths).

## Entry points

### Console scripts (`pyproject.toml`)

| Command | Module (`src/llm_classification_finetuning/`) | Responsibility |
| --- | --- | --- |
| `init` | `cli.py` | Download missing `train.csv`, then preprocess |
| `data` | `data/cli.py` | Download missing `train.csv` only |
| `preprocess` | `preprocess/cli.py` | Rebuild the processed holdout |
| `model` | `models/cli.py` | Parse selector/mode (`ALL`, `warmup`, active profiles), run pipelines, report GPU peaks/timings |
| `result` | `result/cli.py` | Select a validation run and synthesize PNG/XLSX reports |

CLI modules translate expected `DataPreparationError` subclasses to exit status `1`. `models/cli.py` owns `ALL` iteration and the build-only `warmup` selector outside the model registry.

### Standalone scripts and notebooks

| Path | Responsibility |
| --- | --- |
| [scripts/validate.py](scripts/validate.py), [scripts/build.py](scripts/build.py) | Batch holdout validation and full-data builds/warmup; delegate subprocesses and data prep to `batch_runner.py` / `run_session.py` ([commands](docs/reference/commands.md#batch-validation-and-builds)) |
| [scripts/Colab_G4.js](scripts/Colab_G4.js), [scripts/Colab_H100.js](scripts/Colab_H100.js) | Browser DevTools console helpers that retry Colab G4/H100 allocation, clear orphan sessions for the current tab, and trigger **Run all** ([Colab](docs/workflows/colab.md#colab-gpu-acquisition-helpers)) |
| [data/merge_external_data.py](data/merge_external_data.py) | Run the real-data external merger without rebuilding the Kaggle holdout ([data preparation](docs/reference/data-preparation.md#merged-external-preferences)) |
| [data/generate_synthetic_tie.py](data/generate_synthetic_tie.py), [data/generate_tie_duplicate.py](data/generate_tie_duplicate.py) | Generate optional train/build tie supplements |
| `!validate.ipynb`, `!build.ipynb` (ignored) | Colab G4/H100 setup, Drive mirror data prep, batch execution, and timestamped Drive build backups ([Colab](docs/workflows/colab.md#local-notebook-behavior)) |
| [submit.ipynb](submit.ipynb) | Self-contained offline Kaggle inference notebook (GPU T4 x2); **duplicates the SR2 head and conversation serializer** outside `src/` ([Kaggle submission](docs/workflows/kaggle-submission.md)) |

## Package map

Paths are relative to `src/llm_classification_finetuning/`. Package `__init__.py` files expose public interfaces.

### Application and data preparation

| Module | Owns |
| --- | --- |
| `__init__.py` | Working-directory `.env` loading and PyTorch/HF environment defaults |
| `config.py` | Immutable config dataclasses, strict YAML validation, path resolution, and shared warmup settings |
| `model_storage.py` | Native HF Hub cache routing, offline local-only loading, and timed backbone loading |
| `cli_config.py`, `cli_output.py` | Shared `--config` argument and download/split summaries |
| `errors.py`, `timing.py` | Domain error hierarchy and `HH:MM:SS` duration formatting |
| `batch_runner.py`, `run_session.py` | Batch subprocess execution, mirror-backed data preparation, progress queues, logs, and receipts |
| `pipeline.py` | `PrepareDataPipeline` (download + preprocess) and `EnsureProcessedDataPipeline` (local check / mirror restore) |
| `external_pipeline.py` | `MergeExternalDataPipeline` (frozen baseline, conversion/voting, length exclusion, staged audits, publication) |
| `data/downloader.py`, `data/external.py` | Kaggle `train.csv` download and pinned external release download/checksum lock |
| `preprocess/external.py` | Strict text-only source adapters, Arena history alignment, hard-label conversion, and vote identities |
| `preprocess/deduplication.py` | `ExternalBattleDeduplicator`: prompt+unordered-pair dedup, validation isolation, and majority voting |
| `preprocess/splits.py`, `preprocess/token_balance.py` | Exact-response tie correction, grouped class quotas, canonical token counting, and balanced group swaps |
| `preprocess/synthetic_tie.py`, `preprocess/tie_duplicate.py` | Deterministic train/build synthetic-tie and prioritized tie-duplicate supplement generators |

### Model profiles and warmup

| Module | Owns |
| --- | --- |
| `models/__init__.py`, `models/profile.py` | Lazy ordered active profile registry (`SR2-Qwen3-4B`, `SR2-Qwen3-4B-lora`) and immutable profile identities |
| `models/warmup.py` | Standalone train-partition SR2 head warmup sharing SR2's cache namespace |
| `models/SR2_Qwen3_4B/__init__.py`, `profile.py` | Frozen SR2 registration and lazy pipeline export |
| `models/SR2_Qwen3_4B/pipeline.py` | Frozen-head validation (plateau early stopping) and exponential fixed-epoch build orchestration |
| `models/SR2_Qwen3_4B/checkpoint.py` | FP32 head-only checkpoint with preflight, CPU readback validation, and atomic replacement |
| `models/SR2_Qwen3_4B_lora/__init__.py`, `profile.py` | Active LoRA SR2 registration surface and cycle-free profile identity |

### Shared infrastructure (`models/common/`)

| Module | Owns |
| --- | --- |
| `contracts.py` | Execution modes, pipeline interface, and validation/build/warmup result summaries |
| `inputs.py`, `external_selection.py`, `supplement.py` | Processed table loading, ranked/two-stage external selection, supplement loading, and source fingerprinting |
| `data.py` | Official chat-template conversation serialization and pairwise dataset repository |
| `hardware.py`, `backbone.py` | Single-GPU placement, precision validation, phase/global GPU peak tracking, and backbone content fingerprints |
| `cache_storage.py` | Locked file sessions, atomic/multipart publication, Windows ACL-safe staged replacement, and checksums |
| `token_cache.py`, `cache.py` | Content-addressed token cache and per-branch SQLite frozen/warmup embedding cache |
| `extraction_batching.py` | Deterministic branch extraction batch plans (contiguous DP vs. best-fit) |
| `model.py`, `orientation.py`, `loss.py` | Base `PairwiseClassificationHead`, A/B alignment, and label-smoothed losses |
| `trainer.py`, `progress.py`, `publishers.py` | Shared metric contracts, CPU-only stage progress, and atomic validation/metrics/config publication |

### SR2 LoRA implementation (`models/SR2_Qwen3_4B_lora/`)

| Module | Owns |
| --- | --- |
| `data.py`, `batching.py` | Branch flattening/right-padding, CPU loader prep, global base plans, merged optimizer groups, and epoch repacking |
| `heads.py`, `model.py` | Swap-equivariant SR2 head (`swap_equivariant_abs_diff_v10`), differentiable shared backbone/adapters, lazy frozen backbone loading, and application of the same checkpoint prefix to both branches |
| `checkpointing.py` | Joint micro-batch checkpoint depth, decoder boundary measurements, and device-local calibration against the forward/backward peak at the token threshold |
| `extractor.py`, `warmup_feature_cache.py` | Adapter-free feature extraction and shared embedding-cache reuse across frozen SR2 and warmup |
| `trainer.py` | Frozen-head validation, exponential warmup/build, cosine joint training, shuffle replay, and memory intervals |
| `warmup_cache.py`, `joint_checkpoint.py` | Completed warmup state persistence and per-update joint checkpoints. `JointCheckpoint` owns the ordered Colab Drive writer and drains it before releasing the session lock. |
| `checkpoint.py`, `pipeline.py` | Portable adapter/head saving, merged-backbone/tokenizer export, and end-to-end LoRA validation/build pipelines |

### Reporting (`result/`)

| Module | Owns |
| --- | --- |
| `synthesizer.py` | Run discovery, holdout CSV validation, A/B alignment, and source-ID records |
| `writers.py`, `publisher.py` | Confusion-matrix PNG, filterable Excel workbook, and staged backup/restore publication |

## Files and generated artifacts

Default paths assume the root preset and working directory. `RESULT_PATH` defaults to `./results`.

| Path | Role |
| --- | --- |
| `config.yaml`, `configs/*.yaml` | Independent complete presets (source of truth for preset parameters) |
| `.env.example`, `pyproject.toml`, `uv.lock`, `.python-version` | Environment template, package entry points, dependencies, and Python version |
| `data/raw/`, `data/raw/external/` | Ignored raw Kaggle `train.csv` and pinned external releases + download lock |
| `data/processed/train_validation.parquet` | Tracked default Kaggle split (single file or manifest + parts) |
| `data/processed/lmsys33k/` | Historical Kaggle + LMSYS snapshot and frozen Kaggle baseline for the merger |
| `data/processed/external_merged/`, `external_merged_downsampled/` | Real-only merged candidate pools, frozen validation IDs, audits, and checksums |
| `data/processed/external_english_rarity_rank.csv` | English token rarity ranking used by ranked selection and two-stage joint validation |
| `data/tie_duplicate/`, `data/synthetic_tie/` | Optional train/build supplement paths (currently disabled via `null` in presets) |
| `<MODEL_PATH>/models--*/` | Native HF Hub downloads (outside multipart training caches) |
| `<CACHE_PATH>/token_cache/`, `embedding_cache/`, `adapter_batches/plans/` | Shared token, frozen/warmup-feature, and LoRA base-plan stores |
| `<CACHE_PATH>/SR2_Qwen3_4B_lora_warmup/` | Completed Skywork head warmup state shared across frozen SR2, LoRA, and standalone warmup |
| `<CACHE_PATH>/SR2_Qwen3_4B_lora_joint/{validation,build}/<id>/` | Per-update resumable joint checkpoints, epoch snapshots, and session history |
| `<CACHE_PATH>/joint_batches/` | Durable multi-task progress (`BatchProgress`) for `ALL` and batch LoRA queues |
| `models/SR2_Qwen3_4B/head[_TAG].pt` | Frozen SR2 head checkpoint |
| `models/SR2_Qwen3_4B_lora/adapter[_TAG].pt`, `merged[_TAG]/` | LoRA adapter/head checkpoint, full merged backbone + tokenizer export, and `joint_receipt.json` (resumable builds) |
| `<RESULT_PATH>/MODEL-<timestamp>/`, `comprehensive/`, `logs/` | Completed validation runs (plus `joint_receipt.json` for resumable runs), latest synthesized report pair, and batch/session logs |
| `<BUILD_OUTPUT_PATH>/build-<timestamp>/` | Colab build notebook's Drive backups of SR2 outputs |

Runtime artifact directories are not source modules. Application logic must not depend on a specific timestamped run or assume ignored directories exist in a fresh checkout.

## Core invariants

1. **Split integrity & validation isolation:** One shared frozen 11,495-row Kaggle holdout. External deduplication keys on complete prompt + unordered response pair (not `group_id` alone) and excludes any external row sharing a frozen validation prompt. See [data-preparation.md](docs/reference/data-preparation.md).
2. **Input serialization & output order:** Validate unique original IDs (`is_swapped=False`), serialize alternating user/assistant turns via the tokenizer's official chat template with `add_special_tokens=False`, and emit finite normalized probabilities in fixed competition column order. Mirror serializer/head changes in [submit.ipynb](submit.ipynb).
3. **SR2 head architecture:** Both active profiles train on original rows only using `swap_equivariant_abs_diff_v10` (fused L/M subtractive win projections, shared dropout, FP32 clamped tie readout with fixed `t`). See [swap-equivariant head](docs/reference/lora.md#swap-equivariant-head).
4. **Versioned cache identities:** Separate tokens, frozen/warmup features, batch plans, warmup states, and checkpoints; bump cache versions whenever representations or algorithms change. See [caching.md](docs/reference/caching.md).
5. **CPU prep before GPU:** Token/loader/plan preparation and checkpoint write preflights must finish on CPU without loading weights or initializing CUDA. Complete feature/warmup hits skip backbone loading or redundant training.
6. **No truncation & scoped attention:** Never truncate adapter inputs (`max_length: 40960`); right-pad without masks, pool the last real token, and restore global SDPA/checkpoint flags on failure. See [hardware and input limits](docs/reference/lora.md#hardware-and-input-limits).
7. **Optimizer groups & LR schedules:** Preserve row-normalized loss, short-tail merging, and `rows * (longest_A + longest_B)` packing. Frozen validation uses `ReduceLROnPlateau` + early stopping; builds/warmup use endpoint exponential decay; joint training uses optional delay + cosine decay across updates. See [lora.md](docs/reference/lora.md) and [configuration.md](docs/reference/configuration.md).
8. **Mixed precision policy:** Keep trainable adapter/head params, gradients, and AdamW moments in FP32; keep BF16 win computation and FP32 tie/logit arithmetic per documented policy; disable gradient checkpointing during evaluation.
9. **Warmup & joint handoff:** Publish only completed, validated warmup states keyed by sorted training `(id, label)` pairs and supplement hash; clear AdamW moments and step counters once on entering joint training; never persist live LoRA features.
10. **Single-GPU placement & build order:** Load backbones directly on `gpu.device` (no CPU/disk offload). Builds save `adapter[_TAG].pt` (no optimizer state) before exporting `merged[_TAG]/` on CPU via staged replacement.
11. **Staged publication & Windows ACLs:** Stage all artifacts via `CacheStorage` / `staged_output_directory` so Windows directories inherit project ACLs (never publish raw `mkdtemp` directories).
12. **Metrics & immutable history:** Frozen SR2 publishes `best_epoch` predictions; LoRA publishes final-epoch predictions. Append GPU peaks/timings atomically, publish current-only YAML snapshots, and never rewrite historical snapshots or reports. See [reports.md](docs/reference/reports.md).

## Change-impact matrix

Use this checklist before editing cross-cutting components so mirrored code, cache namespaces, and configs stay in sync:

| Change area | Primary code | Must also check or update |
| --- | --- | --- |
| SR2 head math or initialization | `models/SR2_Qwen3_4B_lora/heads.py` | Mirror in [submit.ipynb](submit.ipynb); bump warmup/checkpoint schema or head/init markers; update [lora.md](docs/reference/lora.md) |
| Conversation serialization or pooling | `models/common/data.py`, `models/SR2_Qwen3_4B_lora/extractor.py` | Mirror serializer/pooling in [submit.ipynb](submit.ipynb); bump token/embedding cache version; update [data-preparation.md](docs/reference/data-preparation.md) |
| LoRA batch packing or checkpoint format | `models/SR2_Qwen3_4B_lora/batching.py`, `joint_checkpoint.py` | Bump batch-plan / joint-checkpoint version; update [lora.md](docs/reference/lora.md) and [caching.md](docs/reference/caching.md) |
| External data merge or ranking | `external_pipeline.py`, `models/common/external_selection.py` | Update `validation.validation_fraction` (`11495 / total_rows`) in affected YAMLs; regenerate enabled supplements; update [data-preparation.md](docs/reference/data-preparation.md) |
| YAML schema or defaults | `config.py` | Update [config.yaml](config.yaml) and all presets in `configs/*.yaml` (full-file validation, no inheritance); update [configuration.md](docs/reference/configuration.md) |
| Inference dependencies (`torch`, `transformers`, `pandas`, etc.) | `pyproject.toml`, `uv.lock` | Refresh `RuntimeDiagnostics.LOCKED_VERSIONS` and `PROJECT_REQUIREMENTS` in [submit.ipynb](submit.ipynb); update [kaggle-submission.md](docs/workflows/kaggle-submission.md) |

## Maintenance

Update this file only when module ownership, runtime flow, or core invariants change. Follow [AGENTS.md](AGENTS.md) for formatting and documentation rules.

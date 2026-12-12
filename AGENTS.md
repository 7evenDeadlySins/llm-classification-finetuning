# Agent Instructions

Kaggle [LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning) repository (predict **A wins / B wins / tie**). Python 3.14+ managed with `uv`; model workflows require one CUDA GPU. Active profiles: `SR2-Qwen3-4B` (frozen head) and `SR2-Qwen3-4B-lora` (LoRA + swap-equivariant head).

## Working Rules

### Code
- Modify code only when explicitly asked.
- Follow OOP principles where applicable and match the package's existing architecture and conventions (CLI for user I/O, pipelines for orchestration, focused classes for domain logic; prefer package public exports over private cross-package helpers).
- Run `uv run ruff format <file>` on every Python file (or `submit.ipynb`) after editing it.

### Documentation
- Write concise documentation and keep details in their owning guide instead of duplicating them across files.
- Update [structure.md](structure.md) when module ownership, runtime flow, or invariants change.
- Split detailed documentation into the appropriate `docs/` category as complexity grows; keep `config.yaml` / `configs/*.yaml` as the authority for preset values.
- Documentation-only changes do not require running GPU training, validation, or builds.

## Essential Commands

```bash
uv sync --locked                                     # Install locked dependencies
uv run ruff format <file>                            # Format edited Python file or submit.ipynb (tabs)
uv run model SR2-Qwen3-4B --config config.yaml       # Frozen-head holdout validation
uv run model SR2-Qwen3-4B-lora --config config.yaml  # LoRA holdout validation (exit 75 = rerun to resume)
uv run model SR2-Qwen3-4B-lora --build               # Full-data build + merged backbone export
uv run model warmup --build                          # Standalone train-partition SR2 head warmup
uv run result                                        # Synthesize PNG/XLSX validation report
uv run python scripts/validate.py                    # Batch holdout validation
uv run python scripts/build.py                       # Batch full-data builds and warmup
uv run python data/merge_external_data.py            # Rebuild merged external dataset
```

## Documentation Routing

Read only the owning document for your task before making changes:

| Task / Subsystem | Read first |
| --- | --- |
| Codebase map, module ownership, change-impact matrix, invariants | [structure.md](structure.md) |
| Local setup & troubleshooting | [docs/guides/getting-started.md](docs/guides/getting-started.md), [docs/guides/troubleshooting.md](docs/guides/troubleshooting.md) |
| CLI entry points, modes, exit codes, batch scripts | [docs/reference/commands.md](docs/reference/commands.md) |
| YAML schema, defaults, paths, GPU/token budgets | [docs/reference/configuration.md](docs/reference/configuration.md) |
| Splits, external merge, dedup, chat serialization | [docs/reference/data-preparation.md](docs/reference/data-preparation.md), [docs/reference/recommended-external-data.md](docs/reference/recommended-external-data.md) |
| Candidate external datasets & integration checklist | [docs/reference/external-training-data.md](docs/reference/external-training-data.md) |
| Model profiles, LoRA head math, packing, checkpoints | [docs/reference/models.md](docs/reference/models.md), [docs/reference/lora.md](docs/reference/lora.md) |
| Cache identities, warmup state, joint resume, Python APIs | [docs/reference/caching.md](docs/reference/caching.md) |
| Validation reports, metrics, timings, GPU peaks | [docs/reference/reports.md](docs/reference/reports.md) |
| Colab G4/H100 runs, GPU retry scripts & Drive persistence | [docs/workflows/colab.md](docs/workflows/colab.md) |
| Publishing models to Kaggle & submitting | [docs/workflows/kaggle-agent-workflow.md](docs/workflows/kaggle-agent-workflow.md), [docs/workflows/kaggle-submission.md](docs/workflows/kaggle-submission.md) |

- **Point-in-time evidence** (`docs/reports/`): Read-only audits and competition results; do not treat as evergreen specs or rewrite them.
- **Historical archive** (`docs/archive/`): Retired profiles, older head versions, and legacy migrations; skip unless explicitly investigating history.

## Critical Gotchas

- **Duplicated inference code:** [submit.ipynb](submit.ipynb) lives outside `src/` and duplicates the SR2 head, conversation serializer, and locked inference dependency references (`RuntimeDiagnostics.LOCKED_VERSIONS`, `PROJECT_REQUIREMENTS`). Mirror any head, serialization, or inference-dependency changes there.
- **No truncation & frozen holdout:** Never truncate adapter inputs (`max_length: 40960`); keep the 11,495 Kaggle validation rows strictly isolated from external data and supplements, and update `validation.validation_fraction` (`11495 / total_rows`) after any external merge rebuild.
- **CPU prep before CUDA:** Token/loader/plan preparation and checkpoint write preflights must finish on CPU before loading backbone weights or initializing CUDA.
- **Staged publication on Windows:** Publish artifacts through `CacheStorage` / `staged_output_directory` so destination directory ACLs are inherited (never expose raw `mkdtemp` directories).
- **Resumable LoRA exit code `75`:** Joint training on real external rows saves every optimizer update and exits with status `75` after one epoch until all epochs complete (`0`). Re-run the exact same command (or Colab notebook) to continue.
- **Fresh checkout assumptions:** Do not depend on timestamped `results/` runs or assume ignored local directories (`data/raw/`, `cache/`, `models/`, `!validate.ipynb`, `!build.ipynb`) exist.

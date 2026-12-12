# Colab setup and persistence

[Documentation index](../../README.md)

Run project commands inside the Colab runtime (including when VS Code is the frontend). `/content/...` paths belong to that runtime; a local Windows terminal or `.env` does not configure it.

## Run validation or builds on Colab (G4 / H100)

### Repeat a validation or build run

Assume the Drive-hosted workspace (`My Drive → Colab Notebooks` and `My Drive → llm-classification-finetuning`) is already synced unless the user says local files changed or a run fails with stale or missing inputs. Do not inspect `README.md`, `structure.md`, `configs/`, `scripts/validate.py`, or `scripts/build.py`, and do not list, search, download, or diff Google Drive files (`!validate.ipynb`, `!build.ipynb`, `scripts/`, `configs/`, processed data, caches, or `Hugging Face/`) to verify local-to-Drive consistency beforehand.

```mermaid
flowchart LR
    Open["Open !validate.ipynb or !build.ipynb<br/>from My Drive → Colab Notebooks"] --> GPU["Acquire G4 / H100<br/>(manual or Colab_G4.js / Colab_H100.js)"]
    GPU --> Run["Run all & approve Drive mount"]
    Run --> Check{"Check Drive log<br/>(results/logs/*.log)"}
    Check -- "Batch waiting for resume (exit 75)" --> Open
    Check -- "Completed N/N tasks (exit 0)" --> Done["Inspect results/ or BUILD_OUTPUT_PATH"]
```

1. Open `https://colab.research.google.com/` directly. If no Google session is active, pause immediately and hand browser control to the user to sign in before taking any other step.
2. From Colab's **Google Drive** or **Recent** tab, open `!validate.ipynb` (holdout validation) or `!build.ipynb` (full-data builds/warmup) under **My Drive → Colab Notebooks** rather than uploading through a browser dialog (avoiding duplicate `(N).ipynb` copies). Only update the Drive notebook directly when its local file was explicitly changed, and let any active local Drive sync finish before relying on newly edited `scripts/`, `configs/`, processed data (keeping each manifest with its `.parts/`), or caches.
3. Select **G4 GPU** (or **H100 GPU** for `configs/1_H100.yaml`) in **Runtime → Change runtime type** and let Colab fall back automatically if unavailable. If Colab assigns a non-target runtime, inspect `scripts/validate.py` or `scripts/build.py` (`MODEL_CONFIGS`) at that point: head-only `SR2-Qwen3-4B` validation or builds may continue on any Colab-assigned GPU fallback (not necessarily **A100 GPU**) as long as it is not **CPU** (keep **High RAM** off if switching manually), whereas LoRA runs require **G4** or **H100** matching the selected preset. Release any disallowed fallback (such as **CPU**) rather than running on it.
4. Leave other notebooks' sessions untouched. If this notebook is stuck in `Resuming execution` or attached to a stale session, release it via **Runtime → Disconnect and delete runtime**, then click **Run all** directly (without clicking **Connect** first).
5. Approve Colab's in-page Drive mount dialog when prompted. If Google OAuth/consent requires manual interaction or Drive mounting fails with `credential propagation was unsuccessful`, pause and hand browser control to the user.
6. Once the final cell logs `Saving validation log to ...` or `Saving build log to ...` and launches the queue, avoid polling Colab's cross-origin output iframe (which blanks after disconnect) or making repeated Drive API listings that risk rate limits. Check the Drive-synced `results/logs/validate-*.log` or `build-*.log` for `Batch waiting for resume` (rerun the notebook to continue after exit `75`) or `Completed N/N tasks.` (finished, exit `0`) and verify the runtime has released (**Reconnect** shown, **Disconnect and delete runtime** disabled) before opening `results/` or `BUILD_OUTPUT_PATH`.

### Colab GPU acquisition helpers

When G4 or H100 capacity is contested, run one of the browser DevTools console helpers on the open Colab notebook tab to automate retries and immediately launch **Run all** once the target GPU attaches:

| Script | Target GPU | Stop command in Console | Behavior |
| --- | --- | --- | --- |
| [`scripts/Colab_G4.js`](../../scripts/Colab_G4.js) | `G4` | `window.__stopG4()` | Uses Colab's internal runtime API to select G4, release fallback/orphan sessions owned by the active tab only, stop on CAPTCHA/quota blockers, and run **Run all** on success |
| [`scripts/Colab_H100.js`](../../scripts/Colab_H100.js) | `H100` | `window.__stopH100Retry = true` | Drives Colab UI controls to retry H100 allocation, recover from fallback GPUs, stop on CAPTCHA/quota blockers, and trigger **Run all** on success |

Both scripts leave other notebooks' active sessions untouched and require an already signed-in Colab session.

### First-time Drive setup

Identify the shared folder from the project owner's link:
- **Existing name opens the intended folder:** Reuse it.
- **Name is available:** Add a shortcut directly under **My Drive** named `llm-classification-finetuning`.
- **Another entry uses the name:** Compare targets; move confirmed old uploads to Drive Trash after copying needed files, then reuse or add the shortcut.

Keep `scripts/`, `configs/`, processed data, `cache/`, and `Hugging Face/` in the shared folder, with `DRIVE_DATA_ROOT=/content/drive/MyDrive/llm-classification-finetuning` (and `MODEL_PATH` pointing to `Hugging Face/`).

**Agent authorization:** The project owner authorizes the agent to complete this workflow using the approved Google account, including opening the Drive notebook, approving in-page Drive mount prompts, managing the runtime through completion, and reading completion logs; only upload or audit Drive files when explicitly requested or when diagnosing a failure.

## Set up a manual runtime checkout

1. Select a CUDA runtime and match YAML precision to the GPU (e.g., `fp16` on T4 instead of `bf16`).
2. Mount Drive if you want persistent caches and results:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   ```

3. Clone and install in the runtime terminal (use `uv run` rather than the notebook kernel's Python):

   ```shell
   git clone https://github.com/7evenDeadlySins/llm-classification-finetuning.git /content/llm-classification-finetuning
   cd /content/llm-classification-finetuning
   python -m pip install uv
   uv sync --locked
   ```

4. Create `.env` in `/content/llm-classification-finetuning`:

   ```dotenv
   MODEL_PATH=/content/drive/MyDrive/Hugging Face
   CACHE_PATH=/content/drive/MyDrive/llm-classification-finetuning/cache
   RESULT_PATH=/content/drive/MyDrive/llm-classification-finetuning/results
   HF_ENDPOINT=https://huggingface.co
   HF_HUB_OFFLINE=1
   ```

   Populate `MODEL_PATH` with the complete native Hub cache (e.g., via `download.ipynb` with `HF_HUB_OFFLINE=0`) before offline execution. Restart the kernel if HF libraries were already imported with different settings.
5. Run a command or batch script (note: `os.environ` in a notebook overrides `.env` for child processes):

   ```shell
   uv run model SR2-Qwen3-4B-lora --config configs/1.yaml
   # or: uv run python scripts/validate.py / scripts/build.py
   ```

## Where files are written

| Path / setting | Writer & timing | Persistence |
| --- | --- | --- |
| `PROJECT_DIR` (`/content/...`) | Git checkout, venv, local data | Runtime-local |
| `MODEL_PATH` (Drive) | Populated separately (`HF_HUB_OFFLINE=0`); read offline | Persistent on Drive |
| `CACHE_PATH` (Drive) | Token, feature and warmup caches, plus joint training state after each optimizer update | Persistent on Drive (hits skip writes) |
| `RESULT_PATH` (Drive) | Streams batch logs; publishes completed validation runs and reports | Persistent on Drive |
| `PROJECT_DIR/models/` | `--build` writes `head[_TAG].pt` or `adapter[_TAG].pt` + `merged[_TAG]/` | Runtime-local until copied |
| `BUILD_OUTPUT_PATH` (`!build.ipynb`) | Writes resumable LoRA exports directly and backs up other runtime-local builds | Timestamped backup on Drive |

Allow temporary space beside `CACHE_PATH` for [multipart reconstruction](../reference/caching.md#shared-storage-and-multipart-files). Verify write permissions on Drive shortcuts in the runtime rather than assuming web UI visibility grants write access. For manual runs with local `RESULT_PATH` or `models/`, copy outputs to Drive before releasing the runtime.

## Local notebook behavior

The Git-ignored `!validate.ipynb` and `!build.ipynb` each have four cells:

| Cell | Action |
| --- | --- |
| Settings | Define repo/branch, `PROJECT_DIR`, `DRIVE_DATA_ROOT`, `DRIVE_SCRIPTS_DIR`, `DRIVE_CONFIGS_DIR`, model/cache/result paths, endpoint, `HF_HUB_OFFLINE=1` (and `BUILD_OUTPUT_PATH` for builds) |
| Drive | Mount `/content/drive` and create `MODEL_PATH` |
| Setup | Force-checkout the selected branch (discarding tracked runtime edits) with `cache/` excluded; write runtime `.env`; install `uv` and `uv sync --locked` |
| Run & cleanup | Copy `DRIVE_SCRIPTS_DIR` → `PROJECT_DIR/scripts` and `DRIVE_CONFIGS_DIR` → `PROJECT_DIR/configs` (halting before batch/cleanup on failure); load the synced script's model/config selection and run the checkout's batch runner with `--data-source-root DRIVE_DATA_ROOT`; back up `models/` (builds only); flush/unmount Drive and release runtime in `finally` |

### Data preparation, results, and build backups

- **Data mirror (`DRIVE_DATA_ROOT`):** Batch scripts check each selected YAML's `data.processed_path`, `data.joint_validation_rank_path` (for LoRA validation), `data.external_rank_path`, and scope supplement locally first. Missing or wrong-sized files/volumes are copied from `DRIVE_DATA_ROOT` (including optional `summary.json` and `token_stats.parquet` for fast budgeting). Local manifests stay authoritative; missing data skips that task and logs the error while remaining tasks continue.
- **Results:** Because `RESULT_PATH` points to Drive, logs stream to `<RESULT_PATH>/logs/` and completed runs publish directly to Drive. A planned pause returns 75, prints a resume message, flushes Drive and releases the runtime. Run the notebook again to continue. Exit 0 means the whole selection completed.
- **Build backups (`BUILD_OUTPUT_PATH`):** Defaults to `/content/drive/MyDrive/llm-classification-finetuning/models`. External-data LoRA builds export directly to `<BUILD_OUTPUT_PATH>/build-<origin_run_id>/SR2_Qwen3_4B_lora/`. The cache records these persistent paths for later sessions. After the batch (even if a task fails), existing `models/SR2_Qwen3_4B/` and `models/SR2_Qwen3_4B_lora/` directories are copied to `<BUILD_OUTPUT_PATH>/build-<timestamp>/`. Warmup-only runs skip copying. If copying fails, Drive stays mounted and the runtime stays open for recovery; if copying succeeds or is skipped, `finally` unmounts Drive and releases the runtime.

## Diagnose a failed run

- Read the **first model error** in `<RESULT_PATH>/logs/validate-*.log` or `build-*.log` (the trailing `CalledProcessError` is only a wrapper).
- Verify the selected YAML, runtime cwd, and exported environment (not local Windows `.env`).
- Check Drive sync state (`scripts/`, `configs/`, processed data manifests with `.parts/`, caches, and `Hugging Face/`) only when the log reports missing, outdated, or mismatched files.
- Check [troubleshooting](../guides/troubleshooting.md) for CUDA, memory, and input failures.

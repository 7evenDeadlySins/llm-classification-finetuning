"""Run selected YAML configs for holdout validation."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

CONFIG_DIR = "configs"
MODEL_CONFIGS: dict[str, list[str]] = {
	# "SR2-Qwen3-4B": ["4.yaml", "5.yaml", "6.yaml", "7.yaml"],
	# "SR2-Qwen3-4B": [
	# 	"l1.yaml",
	# 	"l2.yaml",
	# 	"l3.yaml",
	# 	"l4.yaml",
	# ],
	# "SR2-Qwen3-4B-lora": ["1_H100.yaml"],
	"SR2-Qwen3-4B-lora": ["1.yaml"],
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _validate(data_source_root: Path | None = None) -> int:
	from llm_classification_finetuning.batch_runner import run_batch

	return run_batch(
		PROJECT_ROOT,
		CONFIG_DIR,
		MODEL_CONFIGS,
		mode="validate",
		data_source_root=data_source_root,
	)


def main(arguments: Sequence[str] | None = None) -> int:
	os.chdir(PROJECT_ROOT)
	from llm_classification_finetuning.batch_runner import batch_main

	return batch_main(PROJECT_ROOT, CONFIG_DIR, MODEL_CONFIGS, "validate", arguments)


if __name__ == "__main__":
	raise SystemExit(main())

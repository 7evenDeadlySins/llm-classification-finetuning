"""Execute the notebook-configured model queues, one joint epoch per session."""

from __future__ import annotations

import argparse
import os
import re
import runpy
import subprocess
from collections.abc import Sequence
from pathlib import Path

from dotenv import load_dotenv

from .config import AppConfig, resolve_cache_dir, resolve_result_dir
from .errors import DataPreparationError
from .pipeline import EnsureProcessedDataPipeline
from .run_session import (
	JOINT_COMPLETED,
	RESUME_REQUIRED,
	BatchProgress,
	RunSession,
	fingerprint,
)


def run_batch(
	project: Path,
	config_dir: str,
	tasks: dict[str, list[str]],
	*,
	mode: str,
	data_source_root: Path | None = None,
) -> int:
	build = mode == "build"
	queue = BatchProgress(resolve_cache_dir(project), mode, tasks, project / config_dir)
	selected = [
		(model, filename) for model, names in tasks.items() for filename in names
	]
	if not selected:
		print("No configs selected in MODEL_CONFIGS.")
		return 1
	prepared = set()
	failures = []
	with RunSession.open(resolve_result_dir(project), mode) as session, queue.open():
		for index, (model, filename) in enumerate(selected):
			task = f"{filename}: {model}"
			if task in queue.done:
				print(f"Previously completed task: {task}", flush=True)
				continue
			config = project / config_dir / filename
			command = ["uv", "run", "model", model, "--config", str(config)]
			if build:
				command.append("--build")
				if model.endswith("-lora") and len(tasks[model]) > 1:
					stem = Path(filename).stem
					tag = re.sub(r"[^A-Za-z0-9_-]", "-", stem).lstrip("-_")
					if (
						tag != stem
						or sum(Path(name).stem == stem for name in tasks[model]) > 1
					):
						tag = f"{tag or 'config'}-{fingerprint(filename)[:10]}"
					command.extend(["--checkpoint-tag", tag])
			try:
				app = AppConfig.load(config)
				full_data = build and model != "warmup"
				joint_validation = not build and model.endswith("-lora")
				paths = (
					app.data.processed_path,
					app.data.joint_validation_rank_path if joint_validation else None,
					app.data.external_rank_path,
					app.data.build_supplement_path
					if full_data
					else app.data.train_supplement_path,
				)
				if paths not in prepared:
					print(
						f"Preparing processed data for {task}: {paths[0]}", flush=True
					)
					copied = EnsureProcessedDataPipeline(
						app,
						project_root=project,
						source_root=data_source_root,
						include_build_supplement=full_data,
						include_joint_validation=joint_validation,
					).run()
					prepared.add(paths)
					if copied:
						print(
							f"Processed data files copied: {len(copied):,}", flush=True
						)
				print(f"Running {mode} for {task}", flush=True)
				with subprocess.Popen(
					command,
					cwd=project,
					stdout=subprocess.PIPE,
					stderr=subprocess.STDOUT,
					text=True,
					encoding="utf-8",
					errors="replace",
					bufsize=1,
					env=os.environ
					| {
						"PYTHONUNBUFFERED": "1",
						"PYTHONIOENCODING": "utf-8",
						"LLM_TRAINING_LOG": str(session.log_path),
					},
				) as process:
					finished_epoch = False
					for line in process.stdout:
						print(line, end="", flush=True)
						if line.rstrip() == JOINT_COMPLETED:
							finished_epoch = True
					code = process.wait()
				if code == 0:
					queue.record(task)
				elif code != RESUME_REQUIRED:
					raise RuntimeError(f"model exited with code {code}")
				if code == RESUME_REQUIRED or (
					finished_epoch
					and any(
						f"{name}: {selector}" not in queue.done
						for selector, name in selected[index + 1 :]
					)
				):
					print(
						f"Epoch saved for {task}. Batch waiting for resume.", flush=True
					)
					if failures:
						print(f"Failed tasks: {', '.join(failures)}", flush=True)
						return 1
					return RESUME_REQUIRED
			except (DataPreparationError, OSError, RuntimeError) as error:
				prepared.clear()
				failures.append(task)
				print(f"Failed {mode} for {task}: {error}", flush=True)
		print(
			f"Completed {len(selected) - len(failures)}/{len(selected)} tasks.",
			flush=True,
		)
		if failures:
			print(f"Failed tasks: {', '.join(failures)}", flush=True)
			return 1
		queue.finish()
		return 0


def batch_main(
	project: Path,
	config_dir: str,
	tasks: dict[str, list[str]],
	mode: str,
	arguments: Sequence[str] | None = None,
) -> int:
	parser = argparse.ArgumentParser(description=f"Run the selected {mode} queue.")
	parser.add_argument(
		"--data-source-root",
		type=Path,
		help="Project mirror used to fill missing processed data.",
	)
	args = parser.parse_args(arguments)
	os.chdir(project)
	load_dotenv(dotenv_path=project / ".env", override=False)
	return run_batch(
		project, config_dir, tasks, mode=mode, data_source_root=args.data_source_root
	)


if __name__ == "__main__":
	# Drive scripts own the operator's task selection. Use the checkout's runner
	# even when the mirrored script predates the planned-exit protocol.
	parser = argparse.ArgumentParser()
	parser.add_argument("mode", choices=("validate", "build"))
	parser.add_argument("--data-source-root", type=Path)
	args = parser.parse_args()
	project = Path.cwd()
	load_dotenv(dotenv_path=project / ".env", override=False)
	settings = runpy.run_path(str(project / "scripts" / f"{args.mode}.py"))
	raise SystemExit(
		run_batch(
			project,
			settings["CONFIG_DIR"],
			settings["MODEL_CONFIGS"],
			mode=args.mode,
			data_source_root=args.data_source_root,
		)
	)

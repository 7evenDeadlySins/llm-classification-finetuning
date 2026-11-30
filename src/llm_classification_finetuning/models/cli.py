"""Command-line interface for frozen/LoRA Skywork models and head warmup."""

from __future__ import annotations

import argparse
import re
import sys
import traceback
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from time import perf_counter
from typing import NoReturn

from ..cli_config import add_config_argument
from ..config import AppConfig
from ..errors import ConfigurationError, DataPreparationError
from ..run_session import JOINT_COMPLETED, RESUME_REQUIRED, BatchProgress
from ..timing import format_duration
from . import MODEL_REGISTRY, ModelRegistration
from .common import (
	GPUMemoryMonitor,
	GPUMemoryPeak,
	ModelBuildResult,
	ModelExecutionResult,
	ModelMode,
	ModelResultPublisher,
	ModelRunResult,
	WarmupBuildResult,
)
from .common.contracts import JointSessionResult
from .warmup import WarmupModelPipeline

ALL_MODELS = "ALL"
WARMUP_MODEL = "warmup"


def _checkpoint_tag(value: str) -> str:
	if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
		raise argparse.ArgumentTypeError(
			"checkpoint tag must contain only letters, digits, underscores, or hyphens"
		)
	return value


def build_parser() -> argparse.ArgumentParser:
	"""Create the shared model command-line parser."""
	parser = argparse.ArgumentParser(
		prog="model",
		description="Validate on a fixed holdout or build a Qwen comparison model.",
	)
	add_config_argument(parser)
	parser.add_argument(
		"model",
		choices=(*MODEL_REGISTRY, WARMUP_MODEL, ALL_MODELS),
		help="Model profile to execute, warmup (--build only), or ALL for configured model profiles.",
	)
	parser.add_argument(
		"--build",
		action="store_true",
		help="Build a full-data head checkpoint (plus a merged backbone for LoRA), or a train-partition head-warmup cache for warmup.",
	)
	parser.add_argument(
		"--refresh-cache",
		action="store_true",
		help="Rebuild shared token caches and model-specific embedding, batch, or head-warmup caches.",
	)
	parser.add_argument(
		"--checkpoint-tag",
		type=_checkpoint_tag,
		metavar="TAG",
		help="Select head_TAG.pt or adapter_TAG.pt and LoRA merged_TAG/ (build only).",
	)
	return parser


def run(arguments: Sequence[str] | None = None) -> int:
	"""Run the selected model mode and return a process exit code."""
	parsed_arguments = build_parser().parse_args(arguments)
	if parsed_arguments.model == WARMUP_MODEL:
		if not parsed_arguments.build:
			raise SystemExit("warmup requires --build; validation is unsupported")
		if parsed_arguments.checkpoint_tag:
			raise SystemExit("warmup does not support --checkpoint-tag")
	if parsed_arguments.checkpoint_tag and not parsed_arguments.build:
		raise SystemExit("--checkpoint-tag requires --build")
	try:
		config = AppConfig.load(parsed_arguments.config)
		project_root = Path.cwd()
		mode = _selected_mode(parsed_arguments)
		if parsed_arguments.model == WARMUP_MODEL:
			started = perf_counter()
			gpu_monitor = GPUMemoryMonitor(config.gpu)
			with _report_gpu_memory_failure(WARMUP_MODEL, gpu_monitor):
				result = WarmupModelPipeline(config).run(
					refresh_cache=parsed_arguments.refresh_cache,
					gpu_memory_monitor=gpu_monitor,
				)
				gpu_memory = gpu_monitor.snapshot()
			elapsed_seconds = perf_counter() - started
			_print_gpu_memory_report(
				WARMUP_MODEL, gpu_memory, gpu_monitor.stage_peaks()
			)
			print(f"Model total time (warmup): {format_duration(elapsed_seconds)}")
			_print_result(WARMUP_MODEL, result)
			return 0
		if parsed_arguments.model == ALL_MODELS:
			return _run_all_models(
				config=config,
				project_root=project_root,
				mode=mode,
				refresh_cache=parsed_arguments.refresh_cache,
				checkpoint_tag=parsed_arguments.checkpoint_tag,
				config_path=Path(parsed_arguments.config),
			)

		registration = MODEL_REGISTRY[parsed_arguments.model]
		result = _run_registered_model(
			registration=registration,
			config=config,
			project_root=project_root,
			mode=mode,
			refresh_cache=parsed_arguments.refresh_cache,
			checkpoint_tag=parsed_arguments.checkpoint_tag,
		)
		_print_result(registration.profile.selector, result)
		if isinstance(result, JointSessionResult) and result.result is None:
			return RESUME_REQUIRED
		return 0
	except DataPreparationError as error:
		print(f"Error: {error}", file=sys.stderr)
		return 1


def _run_registered_model(
	*,
	registration: ModelRegistration,
	config: AppConfig,
	project_root: Path,
	mode: ModelMode,
	refresh_cache: bool,
	checkpoint_tag: str | None,
) -> ModelExecutionResult:
	model_started = perf_counter()
	gpu_monitor = GPUMemoryMonitor(config.gpu)
	with _report_gpu_memory_failure(registration.profile.selector, gpu_monitor):
		result = registration.pipeline_type(
			config=config,
			project_root=project_root,
			profile=registration.profile,
			checkpoint_tag=checkpoint_tag,
		).run(
			mode=mode,
			refresh_cache=refresh_cache,
			gpu_memory_monitor=gpu_monitor,
		)
		gpu_memory = gpu_monitor.snapshot() if gpu_monitor.started else None
		gpu_memory_stages = gpu_monitor.stage_peaks()
		elapsed_seconds = perf_counter() - model_started
		if isinstance(result, ModelRunResult):
			ModelResultPublisher.record_model_time(
				result.output_dir,
				elapsed_seconds,
				gpu_memory=gpu_memory,
				gpu_memory_stages=gpu_memory_stages,
			)
	_print_gpu_memory_report(
		registration.profile.selector, gpu_memory, gpu_memory_stages
	)
	print(
		f"Model total time ({registration.profile.selector}): "
		f"{format_duration(elapsed_seconds)}"
	)
	return result


@contextmanager
def _report_gpu_memory_failure(
	selector: str, monitor: GPUMemoryMonitor | None
) -> Iterator[None]:
	"""Best-effort terminal reporting shared by all monitored CLI entry points."""
	try:
		yield
	except BaseException:
		if monitor is not None and monitor.started:
			peak = None
			with suppress(Exception):
				peak = monitor.snapshot(synchronize=False)
			with suppress(Exception):
				_print_gpu_memory_report(
					selector, peak, monitor.stage_peaks(), failed=True
				)
		raise


def _print_gpu_memory_report(
	selector: str,
	peak: GPUMemoryPeak | None,
	stages: Mapping[str, GPUMemoryPeak],
	*,
	failed: bool = False,
) -> None:
	"""Print each executed phase once, followed by the whole-run peak."""
	for stage in ("training", "validation"):
		if stage in stages:
			_print_gpu_memory(selector, stages[stage], stage=stage, failed=failed)
	if peak is not None:
		_print_gpu_memory(selector, peak, stage="global", failed=failed)


def _print_gpu_memory(
	selector: str,
	peak: GPUMemoryPeak,
	*,
	stage: str = "global",
	failed: bool = False,
) -> None:
	"""Print absolute peaks in GiB, labeling observations from failed runs."""
	gib = 1024**3
	status = " before failure" if failed else ""
	print(
		f"GPU memory peak{status} ({selector}, {peak.device}, {stage}): "
		f"allocated={peak.peak_allocated_bytes / gib:.2f} GiB "
		f"reserved={peak.peak_reserved_bytes / gib:.2f} GiB",
		file=sys.stderr if failed else sys.stdout,
		flush=True,
	)


def _run_all_models(
	*,
	config: AppConfig,
	project_root: Path,
	mode: ModelMode,
	refresh_cache: bool,
	checkpoint_tag: str | None,
	config_path: Path,
) -> int:
	"""Run configured models, preserving registry order after failures."""
	registrations = {
		selector: registration
		for selector, registration in MODEL_REGISTRY.items()
		if registration.profile.is_configured(config)
	}
	if not registrations:
		raise ConfigurationError(
			f"The selected configuration contains no model sections supporting {mode.value}."
		)
	failed_models: list[str] = []
	queue = BatchProgress(
		config.cache_dir,
		f"ALL-{mode.value}-{checkpoint_tag or ''}",
		{selector: [config_path.name] for selector in registrations},
		config_path.parent,
	)
	with queue.open():
		for index, (selector, registration) in enumerate(registrations.items()):
			if selector in queue.done:
				print(f"Previously completed model: {selector}", flush=True)
				continue
			print(f"Running model: {selector}", flush=True)
			try:
				result = _run_registered_model(
					registration=registration,
					config=config,
					project_root=project_root,
					mode=mode,
					refresh_cache=refresh_cache,
					checkpoint_tag=checkpoint_tag,
				)
				_print_result(selector, result)
				if isinstance(result, JointSessionResult):
					if result.result is None:
						return 1 if failed_models else RESUME_REQUIRED
					queue.record(selector)
					if result.worked and index + 1 < len(registrations):
						return 1 if failed_models else RESUME_REQUIRED
				else:
					queue.record(selector)
			except DataPreparationError as error:
				print(f"Error running {selector}: {error}", file=sys.stderr)
				failed_models.append(selector)
			except Exception as error:  # noqa: BLE001 - continue after unexpected model failures
				print(f"Error running {selector}:", file=sys.stderr)
				traceback.print_exception(error)
				failed_models.append(selector)

		completed = len(registrations) - len(failed_models)
		print(f"Completed {completed}/{len(registrations)} models.")
		if failed_models:
			print(f"Failed models: {', '.join(failed_models)}", file=sys.stderr)
		else:
			queue.finish()
		return int(bool(failed_models))


def _selected_mode(arguments: argparse.Namespace) -> ModelMode:
	if arguments.build:
		return ModelMode.BUILD
	return ModelMode.VALIDATION


def _print_result(selector: str, result: ModelExecutionResult) -> None:
	if isinstance(result, JointSessionResult):
		if result.result is None:
			print(
				f"Epoch {result.epoch} saved. Waiting for resume. Checkpoint: {result.checkpoint_id}",
				flush=True,
			)
			print("joint_status=resume_required", flush=True)
			return
		_print_result(selector, result.result)
		print(JOINT_COMPLETED if result.worked else "joint_status=reused", flush=True)
		return
	if isinstance(result, WarmupBuildResult):
		status = (
			("Resumed" if result.epochs else "Reused")
			if result.cache_reused
			else "Created"
		)
		print(f"{status} head-warmup cache: {result.cache_path}")
		print(
			f"Warmup train partition: {result.training_rows:,} rows; executed {result.epochs} epochs."
		)
		print(f"Final training loss: {result.final_training_loss:.6f}")
		print(f"Validation log loss: {result.validation_loss:.6f}")
		return
	if result.cache_path is not None:
		cache_status = "Reused" if result.cache_reused else "Created"
		print(f"{cache_status} embedding cache: {result.cache_path}")
	if isinstance(result, ModelBuildResult):
		print(
			f"Trained {selector} on {result.training_rows:,} rows for "
			f"{result.epochs} epochs."
		)
		if result.executed_warmup_epochs is not None:
			print(f"Executed head warmup epochs: {result.executed_warmup_epochs}")
		if result.executed_joint_epochs is not None:
			print(f"Executed joint training epochs: {result.executed_joint_epochs}")
		print(f"Final training loss: {result.final_training_loss:.6f}")
		print(f"Wrote model checkpoint: {result.checkpoint_path}")
		if result.merged_backbone_path is not None:
			print(f"Wrote merged backbone: {result.merged_backbone_path}")
	elif isinstance(result, ModelRunResult):
		print(
			f"Validation log loss: {result.validation_loss:.6f} "
			f"({result.predictions:,} predictions)"
		)
		if result.best_validation_epoch is not None:
			print(f"Best validation epoch: {result.best_validation_epoch}")
	else:
		raise TypeError(f"Unsupported model result: {type(result).__name__}")


def main() -> NoReturn:
	"""Console-script entry point."""
	raise SystemExit(run())

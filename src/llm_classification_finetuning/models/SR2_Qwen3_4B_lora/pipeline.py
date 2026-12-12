"""Coordinate live LoRA holdout validation and production builds."""

from __future__ import annotations

import gc
import json
import os
from contextlib import ExitStack, suppress
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from ...config import AppConfig, LoRAModelConfig
from ...errors import ModelExecutionError
from ...run_session import RunSession, file_digest, verified_output
from ...timing import format_duration
from ..common import (
	CacheStorage,
	GPUEnvironment,
	GPUMemoryMonitor,
	ModelBuildResult,
	ModelExecutionResult,
	ModelMode,
	ModelResultPublisher,
	ModelRunResult,
	ValidationTrainingResult,
)
from ..common.contracts import JointSessionResult
from ..profile import ModelProfile
from .batching import LoRATrainingBatchRepository
from .checkpoint import (
	LoRACheckpointCompatibility,
	LoRACheckpointStore,
	MergedBackboneStore,
)
from .joint_checkpoint import JointCheckpoint
from .trainer import LoRATrainer


class LoRAModelPipeline:
	"""Run single-GPU validation and full-data builds with portable adapters."""

	def __init__(
		self,
		config: AppConfig,
		project_root: Path,
		profile: ModelProfile,
		checkpoint_tag: str | None = None,
	) -> None:
		self._config = config
		self._profile = profile
		self._model_label = "QLoRA" if profile.quantize_training else "LoRA"
		model_config = profile.resolve_config(config)
		if not isinstance(model_config, LoRAModelConfig):
			raise TypeError(
				f"{self._model_label} execution requires a LoRAModelConfig."
			)
		self._model_config = model_config
		self._tag = checkpoint_tag
		project_root = project_root.resolve()
		checkpoint_name = (
			f"adapter_{checkpoint_tag}.pt" if checkpoint_tag else "adapter.pt"
		)
		build_command = f"uv run model {profile.selector} --build"
		if checkpoint_tag:
			build_command += f" --checkpoint-tag {checkpoint_tag}"
		self._checkpoint_store = LoRACheckpointStore(
			project_root / "models" / profile.artifact_stem / checkpoint_name,
			build_command,
			model_label=self._model_label,
		)
		self._merged_backbone_store = MergedBackboneStore(
			self._checkpoint_store.path.parent
			/ (f"merged_{checkpoint_tag}" if checkpoint_tag else "merged")
		)
		self._result_publisher = ModelResultPublisher(
			config.result_dir, profile.result_prefix
		)

	def run(
		self,
		*,
		mode: ModelMode = ModelMode.VALIDATION,
		refresh_cache: bool = False,
		gpu_memory_monitor: GPUMemoryMonitor | None = None,
	) -> ModelExecutionResult:
		"""Reuse training tokens, batch plans and head warmup before live joint training."""
		try:
			if mode not in (ModelMode.VALIDATION, ModelMode.BUILD):
				raise ModelExecutionError(f"Unsupported model mode: {mode!r}")
			started = perf_counter()
			build = mode is ModelMode.BUILD
			batches = LoRATrainingBatchRepository.from_config(
				self._config,
				refresh_cache=refresh_cache,
				profile=self._profile,
				include_build_supplement=build,
				defer_joint_tokens=True,
			)
			if batches.data.has_external_training or batches.data.validation_stages:
				return self._joint_run(
					batches, mode, refresh_cache, gpu_memory_monitor, started
				)
			if build:
				target = self._checkpoint_store.path
				with CacheStorage.writer_lock(target.with_name(f".{target.name}.lock")):
					return self._run_build(
						batches,
						refresh_cache=refresh_cache,
						gpu_memory_monitor=gpu_memory_monitor,
					)
			if mode is ModelMode.VALIDATION and gpu_memory_monitor is not None:
				gpu_memory_monitor.start()
			environment = GPUEnvironment(self._config.gpu)
			device = environment.configure()
			trainer = self._create_trainer(
				device,
				refresh_cache=refresh_cache,
				gpu_memory_monitor=gpu_memory_monitor,
			)
			validation_result = trainer.validate(batches)
			output_dir, validation_loss, predictions = self._result_publisher.publish(
				validation_result,
				self._config,
				self._profile,
				prediction_aggregation=(
					"original_only"
					if self._model_config.ab_swap == "none"
					else "ab_swap_average"
				),
			)
			best = min(
				validation_result.epochs, key=lambda epoch: epoch.validation_loss
			)
			return ModelRunResult(
				output_dir,
				predictions,
				validation_loss,
				best_validation_epoch=best.epoch,
				best_validation_t=best.t,
			)
		except torch.cuda.OutOfMemoryError as error:
			raise ModelExecutionError(
				f"CUDA ran out of memory during {self._model_label} execution. Lower "
				f"{self._profile.config_key}.gradient_checkpointing_threshold when positive, "
				"or lower gradient_checkpointing_budget (0 disables singleton merging), "
				"or lower warmup.extraction_budget for warmup extraction, "
				"warmup.warmup_training_batch_size for warmup head training, "
				f"{self._profile.config_key}.extraction_budget for "
				"joint-validation extraction, or training_batch_size "
				"or head_inference_batch_size for the affected stage. "
				"Keep max_length at least "
				"as large as the longest required input; inputs are never truncated. "
				"Gradient checkpointing is automatic above the threshold, or for all "
				"joint-training batches when the threshold is 0. Singletons above the "
				"checkpointing budget still run alone without truncation. "
				"Use fp16/bf16 instead of fp32. "
				"Increase gradient_accumulation_steps "
				"to preserve the effective training batch when lowering the micro-batch."
			) from error
		except ModelExecutionError:
			raise
		except Exception as error:
			raise ModelExecutionError(
				f"Could not execute {self._profile.selector}: {error}"
			) from error
		finally:
			# Cleanup must not replace an error raised by preparation, training or saving.
			with suppress(Exception):
				gc.collect()
			with suppress(Exception):
				if torch.cuda.is_initialized():
					torch.cuda.empty_cache()

	def _joint_run(
		self, batches, mode, refresh_cache, monitor, started
	) -> JointSessionResult:
		build = mode is ModelMode.BUILD
		identity = {
			"schema": 1,
			"model": self._profile.artifact_stem,
			"mode": mode.value,
			"head": self._profile.head_architecture,
			"quantized": self._profile.quantize_training,
			"backbone": batches.backbone_identity,
			"tokenizer": batches.token_cache.tokenizer_key,
			"serializer": batches.serializer_version,
			"batch_schema": batches.PLAN_SCHEMA_VERSION,
			"packing_version": batches.PACKING_VERSION,
			"data": batches.data.fingerprint,
			"supplement": batches.data.supplement_fingerprint,
			"training": asdict(self._model_config),
			"gpu": asdict(self._config.gpu),
			"validation": asdict(self._config.validation),
			"tag": self._tag,
		}
		stages = batches.data.validation_stages
		if stages:
			identity["validation_stages"] = [
				{
					"stage": "lmsys" if index == len(stages) - 1 else "all_external",
					"epochs": 1
					if index == len(stages) - 1
					else self._model_config.epochs - 1,
					"ids_sha256": batches.training_ids_key(stage["id"].sort_values()),
					"rows": len(stage),
					"ties": int(stage["label"].eq(2).sum()),
					"sources": {
						str(source): int(count)
						for source, count in stage["source"].value_counts().items()
					},
				}
				for index, stage in enumerate(stages)
			]
		joint = JointCheckpoint(self._config.cache_dir, identity, monitor)
		with (
			RunSession.open(self._config.result_dir, mode.value) as session,
			joint.open(session, started),
			ExitStack() as locks,
		):
			state = joint.state
			model = None
			if build:
				self._joint_build_destinations(joint)
				target = self._checkpoint_store.path
				locks.enter_context(
					CacheStorage.writer_lock(target.with_name(f".{target.name}.lock"))
				)
			if joint.phase not in {"publishing", "complete"}:
				stage = None
				if stages:
					epoch = state["epoch"] + int(
						joint.phase in {"warmup", "epoch_complete"}
					)
					stage = (
						stages[-1] if epoch == self._model_config.epochs else stages[0]
					)
				training = batches.get_training(full_data=build, stage=stage)
				if build:
					self._checkpoint_store.check_writable()
					self._merged_backbone_store.check_writable()
				if monitor:
					monitor.start()
				device = GPUEnvironment(self._config.gpu).configure()
				trainer = self._create_trainer(
					device, refresh_cache=refresh_cache, gpu_memory_monitor=monitor
				)
				model = trainer.create_model(
					seed=self._model_config.random_state, revision=batches.base_revision
				)
				reference = batches.data.reference
				validation = (
					None
					if build
					else reference.loc[
						reference["split"].eq("validation") & ~reference["is_swapped"]
					]
				)
				state["training_rows"] = len(training.reference)
				state["source_training_rows"] = int(
					training.reference["id"].nunique()
					if stages
					else reference.loc[reference["split"].eq("train"), "id"].nunique()
				)
				trainer.fit(
					model,
					training,
					batches.data.canonical_texts,
					seed=self._model_config.random_state,
					validation=validation,
					joint=joint,
					warmup_reference=reference.loc[
						reference["split"].eq("train") & ~reference["is_swapped"]
					]
					if stages
					else None,
					description="Build" if build else "Validation run",
				)
			if joint.phase == "epoch_complete":
				print(
					f"Epoch {state['epoch']} saved. Resume with the same command. Checkpoint: {joint.key}",
					flush=True,
				)
				return JointSessionResult(joint.key, state["epoch"], True, None)
			joint.worked |= joint.phase == "publishing"
			if build:
				result = self._publish_joint_build(joint, batches, model, monitor)
			else:
				result = self._publish_joint_validation(joint)
			state["phase"] = "complete"
			joint.session["outputs"] = state["outputs"].copy()
			joint.action(
				"completed" if joint.worked else "reused",
				state["epoch"] if joint.worked else None,
			)
			joint.commit()
			print(
				f"Completed joint checkpoint {joint.key}. Outputs: {state['outputs']}",
				flush=True,
			)
			return JointSessionResult(joint.key, state["epoch"], joint.worked, result)

	def _publish_joint_validation(self, joint: JointCheckpoint) -> ModelRunResult:
		state = joint.state
		if "result_dir" not in state:
			stamp = datetime.fromisoformat(state["sessions"][0]["started_at"]).strftime(
				"%Y%m%d-%H%M%S-%f"
			)
			state["result_dir"] = str(
				self._config.result_dir
				/ f"{self._profile.result_prefix}-{stamp}-{joint.key[:12]}"
			)
			joint.commit()
		output_dir = Path(state["result_dir"])
		metrics = LoRATrainer.joint_metrics(joint)
		if not verified_output(output_dir, joint.key):
			joint.action("publish_validation", state["epoch"])
			joint.worked = True
			joint.commit()
			saved = joint.load_blob(state["epochs"][-1]["validation"])
			seconds = sum(item["elapsed_seconds"] for item in state["sessions"])
			run_metrics = {
				"joint_checkpoint_id": joint.key,
				"origin_run_id": state["origin_run_id"],
				"config_total_time": format_duration(seconds),
			}
			if stages := joint.identity.get("validation_stages"):
				run_metrics["validation_stages"] = stages
			if peaks := state.get("gpu_peaks"):
				run_metrics["gpu_memory"] = {
					**peaks["global"],
					"stages": {k: v for k, v in peaks.items() if k != "global"},
				}
			validation = ValidationTrainingResult(
				ids=saved["ids"].numpy(),
				probabilities=saved["probabilities"].numpy(),
				epochs=tuple(metrics),
				total_time_seconds=seconds,
				training_rows=state["training_rows"],
				source_training_rows=state["source_training_rows"],
			)
			self._result_publisher.publish(
				validation,
				self._config,
				self._profile,
				prediction_aggregation="original_only",
				output_dir=output_dir,
				checkpoint_id=joint.key,
				run_metrics=run_metrics,
			)
		published = json.loads((output_dir / "metrics.json").read_text("utf-8"))
		state["outputs"]["results"] = str(output_dir)
		best = min(metrics, key=lambda item: item.validation_loss)
		return ModelRunResult(
			output_dir,
			published["predictions"],
			published["validation_loss"],
			best_validation_epoch=best.epoch,
			best_validation_t=best.t,
		)

	def _joint_build_destinations(self, joint: JointCheckpoint) -> None:
		state = joint.state
		if "build_dir" not in state:
			target = self._checkpoint_store.path.parent
			if persistent := os.environ.get("LLM_JOINT_BUILD_ROOT"):
				target = (
					Path(persistent).resolve()
					/ f"build-{state['origin_run_id']}"
					/ self._profile.artifact_stem
				)
			state["build_dir"] = str(target)
			joint.commit()
		target = Path(state["build_dir"])
		self._checkpoint_store = LoRACheckpointStore(
			target / self._checkpoint_store.path.name,
			f"uv run model {self._profile.selector} --build",
			model_label=self._model_label,
		)
		self._merged_backbone_store = MergedBackboneStore(
			target / self._merged_backbone_store.path.name
		)

	def _publish_joint_build(self, joint, batches, model, monitor) -> ModelBuildResult:
		state = joint.state
		adapter = self._checkpoint_store.path
		merged = self._merged_backbone_store.path

		def trained_model():
			nonlocal model
			if model is None:
				if monitor and not monitor.started:
					monitor.start()
				device = GPUEnvironment(self._config.gpu).configure()
				trainer = self._create_trainer(
					device, refresh_cache=False, gpu_memory_monitor=monitor
				)
				model = trainer.create_model(
					seed=self._model_config.random_state, revision=batches.base_revision
				)
				joint.load_weights(model, joint.load_blob(state["weights"]))
			return model

		# Keep the exact portable adapter bytes. A new runtime can restore a
		# missing exported file without invalidating an already merged backbone.
		expected = state.get("adapter_sha256")
		if not expected or not adapter.is_file() or file_digest(adapter) != expected:
			self._checkpoint_store.check_writable()
			joint.action("export_adapter", state["epoch"])
			joint.worked = True
			joint.commit()
			cached = CacheStorage(joint.root / "production-adapter.pt")
			if not cached.exists():
				with cached.open("w") as blob:
					LoRACheckpointStore(blob.path, "resume joint build").save(
						trained_model(),
						self._compatibility(batches.serializer_version),
						training_source_sha256=batches.data.fingerprint,
						gpu=self._config.gpu,
						joint_id=joint.key,
					)
			with cached.open("r") as blob:
				digest = file_digest(blob.path)
				if expected and digest != expected:
					raise ModelExecutionError(
						"Cached production adapter checksum mismatch."
					)
				state["adapter_sha256"] = digest
				joint.commit()
				if not adapter.is_file() or file_digest(adapter) != digest:
					CacheStorage._replace_file(blob.path, adapter)
		if (
			state["outputs"].get("adapter") != str(adapter)
			or "export_adapter" in joint.session["actions"]
		):
			state["outputs"]["adapter"] = str(adapter)
			joint.session.setdefault("outputs", {})["adapter"] = str(adapter)
			joint.commit()
		# Tie the merged export to the exact adapter, including its creation metadata.
		receipt = f"{joint.key}/{state['adapter_sha256']}"
		if not verified_output(merged, receipt):
			self._merged_backbone_store.check_writable()
			joint.action("export_merged", state["epoch"])
			joint.worked = True
			joint.commit()
			self._merged_backbone_store.save(
				trained_model(),
				batches.token_cache.tokenizer,
				model_name=self._model_config.model_name,
				training_source_sha256=batches.data.fingerprint,
				checkpoint_path=adapter,
				joint_id=receipt,
			)
		state["outputs"]["merged"] = str(merged)
		warmup = len(state["warmup_losses"])
		epochs = len(state["epochs"])
		last = state["epochs"][-1]
		return ModelBuildResult(
			adapter,
			state["training_rows"],
			warmup + epochs,
			last["training_loss"],
			executed_warmup_epochs=warmup,
			executed_joint_epochs=epochs,
			merged_backbone_path=merged,
			final_t=last["t"],
		)

	def _create_trainer(
		self,
		device: torch.device,
		*,
		refresh_cache: bool,
		gpu_memory_monitor: GPUMemoryMonitor | None = None,
	) -> LoRATrainer:
		return LoRATrainer(
			self._model_config,
			self._config.gpu,
			device,
			token_cache_dir=self._config.cache_dir / "token_cache",
			refresh_cache=refresh_cache,
			profile=self._profile,
			gpu_memory_monitor=gpu_memory_monitor,
		)

	def _run_build(
		self,
		batches: LoRATrainingBatchRepository,
		*,
		refresh_cache: bool,
		gpu_memory_monitor: GPUMemoryMonitor | None = None,
	) -> ModelBuildResult:
		"""Prepare full-data inputs and both output paths before configuring CUDA."""
		training = batches.get_training(full_data=True)
		self._checkpoint_store.check_writable()
		self._merged_backbone_store.check_writable()
		if gpu_memory_monitor is not None:
			gpu_memory_monitor.start()
		device = GPUEnvironment(self._config.gpu).configure()
		trainer = self._create_trainer(
			device,
			refresh_cache=refresh_cache,
			gpu_memory_monitor=gpu_memory_monitor,
		)
		model = trainer.create_model(
			seed=self._model_config.random_state, revision=batches.base_revision
		)
		try:
			history = trainer.fit(
				model,
				training,
				batches.data.canonical_texts,
				seed=self._model_config.random_state,
			)
			self._checkpoint_store.save(
				model,
				self._compatibility(batches.serializer_version),
				training_source_sha256=batches.data.fingerprint,
				gpu=self._config.gpu,
			)
			merged_backbone_path = self._merged_backbone_store.save(
				model,
				batches.token_cache.tokenizer,
				model_name=self._model_config.model_name,
				training_source_sha256=batches.data.fingerprint,
				checkpoint_path=self._checkpoint_store.path,
			)
			return ModelBuildResult(
				checkpoint_path=self._checkpoint_store.path,
				training_rows=history.training_rows,
				epochs=len(history.training_losses),
				final_training_loss=history.training_losses[-1],
				executed_warmup_epochs=history.executed_warmup_epochs,
				executed_joint_epochs=history.executed_joint_epochs,
				merged_backbone_path=merged_backbone_path,
				final_t=model.t,
			)
		finally:
			del model

	def _compatibility(self, serializer_version: str) -> LoRACheckpointCompatibility:
		return LoRACheckpointCompatibility.from_config(
			self._model_config,
			serializer_version,
			quantize_training=self._profile.quantize_training,
			head_architecture=self._profile.head_architecture,
		)

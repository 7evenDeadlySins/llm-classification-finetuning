"""Train independent LoRA adapters and heads, then infer over temporary features."""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import asdict, dataclass, replace
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from transformers import set_seed

from ...config import GPUConfig, LoRAModelConfig, WarmupModelConfig
from ...errors import ModelExecutionError
from ...timing import format_duration
from ..common import (
	ABSwapAverager,
	ClassificationLoss,
	EpochMetrics,
	ExtractionBatchSampler,
	FinalEvaluationMetrics,
	GPUMemoryMonitor,
	PairwiseText,
	PairwiseTokenStore,
	TokenizationCache,
	TrainingProgress,
	ValidationTrainingResult,
	WarmupBuildResult,
)
from ..profile import ModelProfile
from .batching import (
	LoRATrainingBatchRepository,
	OptimizerGroupLayout,
	PreparedTrainingSplit,
)
from .data import (
	BranchBatch,
	BranchCollator,
	BranchTokenDataset,
	PairwiseBatch,
	PairwiseFeatureStore,
)
from .extractor import LoRAEmbeddingExtractor
from .joint_checkpoint import JointCheckpoint
from .model import LoRAQwenClassifier
from .profile import PROFILE
from .warmup_cache import (
	HeadWarmupCache,
	WarmupCacheContext,
	WarmupCacheEntry,
	restore_rng,
)
from .warmup_feature_cache import WarmupFeatureCache


@dataclass(frozen=True, slots=True)
class LoRATrainingHistory:
	"""Executed epochs, selected predictions, and the latest warmup evaluation."""

	training_losses: tuple[float, ...]
	epochs: tuple[EpochMetrics, ...]
	validation_probabilities: np.ndarray | None
	training_rows: int
	warmup_training_loss: float | None = None
	warmup_validation_loss: float | None = None
	executed_warmup_epochs: int = 0
	executed_joint_epochs: int = 0
	final_evaluation: FinalEvaluationMetrics | None = None
	best_epoch: int | None = None
	lr_reduction_count: int | None = None


@dataclass(frozen=True, slots=True)
class _EpochTrainingLosses:
	"""Row-weighted losses for an epoch and its last consumed optimizer group."""

	training_loss: float
	last_step_training_loss: float


def _set_group_learning_rates(
	parameter_groups: Sequence[dict[str, Any]], learning_rate: float
) -> None:
	"""Apply one rate to all optimizer parameter groups."""
	if not math.isfinite(learning_rate) or learning_rate < 0.0:
		raise ModelExecutionError(
			"The optimizer learning rate must be finite and non-negative."
		)
	for group in parameter_groups:
		group["lr"] = learning_rate


class _CosineLearningRateSchedule:
	"""Hold then cosine-decay the shared rate, including FP16 skips."""

	def __init__(
		self,
		optimizer: AdamW,
		*,
		learning_rate: float,
		min_lr_ratio: float,
		total_steps: int,
		delay_steps: int = 0,
	) -> None:
		if total_steps <= 0:
			raise ValueError("Cosine decay requires at least one optimizer update.")
		if not 0 <= delay_steps <= total_steps:
			raise ValueError("Cosine decay delay must be between 0 and total_steps.")
		self._optimizer = optimizer
		self._learning_rate = learning_rate
		self._min_lr_ratio = min_lr_ratio
		self._total_steps = total_steps
		self._delay_steps = delay_steps
		self._step_index = 0

	@property
	def consumed(self) -> int:
		return self._step_index

	def restore(self, consumed: int) -> None:
		if not 0 <= consumed <= self._total_steps:
			raise ModelExecutionError("Invalid joint learning rate cursor.")
		self._step_index = consumed

	def step(self) -> None:
		"""Apply the current update's rate before the optimizer attempts its step."""
		if self._step_index >= self._total_steps:
			raise RuntimeError("Cosine decay exceeded the planned optimizer updates.")
		decay_steps = self._total_steps - self._delay_steps
		if self._step_index < self._delay_steps or decay_steps <= 1:
			learning_rate = self._learning_rate
		else:
			progress = (self._step_index - self._delay_steps) / (decay_steps - 1)
			multiplier = (
				self._min_lr_ratio
				+ (1.0 - self._min_lr_ratio)
				* (1.0 + math.cos(math.pi * progress))
				/ 2.0
			)
			learning_rate = self._learning_rate * multiplier
		_set_group_learning_rates(self._optimizer.param_groups, learning_rate)
		self._step_index += 1


class _ExponentialLearningRateSchedule:
	"""Exponentially connect the initial and final head rates across epochs."""

	def __init__(
		self,
		optimizer: AdamW,
		*,
		learning_rate: float,
		min_lr: float,
		total_epochs: int,
	) -> None:
		if type(total_epochs) is not int or total_epochs <= 0:
			raise ValueError("Exponential decay requires at least one epoch.")
		if not (
			math.isfinite(learning_rate)
			and math.isfinite(min_lr)
			and 0.0 < min_lr <= learning_rate
		):
			raise ValueError("Exponential decay requires 0 < min_lr <= learning_rate.")
		self._optimizer = optimizer
		self._learning_rate = learning_rate
		self._min_lr = min_lr
		self._total_epochs = total_epochs
		self._decay_rate = (
			(math.log(learning_rate) - math.log(min_lr)) / (total_epochs - 1)
			if total_epochs > 1
			else 0.0
		)

	def set_epoch(self, epoch_index: int) -> None:
		"""Apply the epoch's rate before training, independently of update counts."""
		if not 0 <= epoch_index < self._total_epochs:
			raise ValueError(
				"Exponential decay epoch index is outside the planned range."
			)
		if epoch_index == 0 or self._min_lr == self._learning_rate:
			learning_rate = self._learning_rate
		elif epoch_index == self._total_epochs - 1:
			learning_rate = self._min_lr
		else:
			# Compute in log space so extreme finite rate ratios do not underflow.
			learning_rate = math.exp(
				math.log(self._learning_rate) - self._decay_rate * epoch_index
			)
		_set_group_learning_rates(self._optimizer.param_groups, learning_rate)


class LoRATrainer:
	"""Run adapter or frozen-head optimization on one configured CUDA device."""

	def __init__(
		self,
		config: WarmupModelConfig,
		gpu: GPUConfig,
		device: torch.device,
		*,
		token_cache_dir: Path,
		refresh_cache: bool = False,
		profile: ModelProfile | None = None,
		warmup_only: bool = False,
		config_key: str | None = None,
		warmup_cache_stem: str | None = None,
		gpu_memory_monitor: GPUMemoryMonitor | None = None,
	) -> None:
		profile = profile or PROFILE
		if profile.ab_swap_override is not None:
			config = replace(config, ab_swap=profile.ab_swap_override)
		if not warmup_only and not isinstance(config, LoRAModelConfig):
			raise TypeError("Joint training requires a LoRAModelConfig.")
		if config.warmup_build_epochs is None and (
			not warmup_only or config_key is None
		):
			raise ModelExecutionError(
				"Unbounded head training requires a frozen-head validation profile."
			)
		if (
			warmup_only
			and config.warmup_build_epochs is not None
			and config.warmup_build_epochs <= 0
		):
			raise ModelExecutionError(
				"Standalone warmup requires warmup.build_epochs > 0."
			)
		if warmup_only and profile.quantize_training:
			raise ValueError("Standalone warmup cannot use a quantized profile.")
		self._config = config
		self._criterion = ClassificationLoss(
			label_smoothing=config.label_smoothing, reduction="sum"
		)
		self._warmup_criterion = ClassificationLoss(
			label_smoothing=config.warmup_label_smoothing
			if isinstance(config, LoRAModelConfig)
			else config.label_smoothing,
			reduction="sum",
		)
		self._warmup_only = warmup_only
		self._standalone_warmup = warmup_only and config_key is None
		self._gpu = gpu
		self._device = device
		self._gpu_memory_monitor = gpu_memory_monitor
		self._token_cache_dir = token_cache_dir
		self._refresh_cache = refresh_cache
		self._config_key = config_key or (
			"warmup" if warmup_only else profile.config_key
		)
		self._model_key = "warmup" if self._standalone_warmup else profile.artifact_stem
		self._quantize_training = profile.quantize_training
		self._head_architecture = profile.head_architecture
		self._model_label = (
			profile.selector
			if warmup_only and not self._standalone_warmup
			else "QLoRA"
			if self._quantize_training
			else "LoRA"
		)
		self._head_stage = (
			"head training"
			if warmup_only and not self._standalone_warmup
			else "head warmup"
		)
		self._warmup_feature_cache = WarmupFeatureCache(
			token_cache_dir.parent / "embedding_cache", model_label=self._model_label
		)
		artifact_stem = warmup_cache_stem or profile.artifact_stem
		self._warmup_cache = HeadWarmupCache(
			token_cache_dir.parent / f"{artifact_stem}_warmup",
			config,
			gpu,
			device,
			quantize_training=self._quantize_training,
			model_label=self._model_label,
			head_architecture=self._head_architecture,
		)
		self._lora_warmup_cache = (
			HeadWarmupCache(
				token_cache_dir.parent / "qwen3_4b_lora_warmup",
				config,
				gpu,
				device,
				head_architecture=self._head_architecture,
			)
			if self._quantize_training
			else None
		)
		self._tokens: PairwiseTokenStore | None = None
		self._base_revision: str | None = None
		self._model_initialized = False

	def create_model(
		self,
		*,
		seed: int,
		revision: str | None = None,
	) -> LoRAQwenClassifier:
		"""Initialize joint training eagerly or a head with deferred frozen extraction."""
		set_seed(seed)
		model = LoRAQwenClassifier(
			self._config,
			self._gpu,
			self._device,
			revision=revision if revision is not None else self._base_revision,
			quantize_backbone=self._quantize_training,
			warmup_only=self._warmup_only,
			head_architecture=self._head_architecture,
		)
		self._base_revision = model.base_revision
		self._model_initialized = True
		trainable = sum(
			parameter.numel()
			for parameter in model.parameters()
			if parameter.requires_grad
		)
		print(
			f"Initialized {self._model_label} {self._config.model_name} "
			f"with {trainable:,} trainable parameters.",
			flush=True,
		)
		return model

	def build_warmup(self, batches: LoRATrainingBatchRepository) -> WarmupBuildResult:
		"""Build or restore train-partition warmup and evaluate current holdout data."""
		if not self._warmup_only:
			raise ModelExecutionError("Warmup cache builds require warmup_only=True.")
		training = batches.get_training()
		validation = batches.data.reference.loc[
			batches.data.reference["split"].eq("validation")
			& ~batches.data.reference["is_swapped"]
		]
		if validation.empty:
			raise ModelExecutionError("The holdout validation set is empty.")
		seed = self._config.random_state
		entry = self._prepare_warmup(training.warmup_context, seed=seed)
		if entry is None:
			raise ModelExecutionError("Standalone warmup requires a cache identity.")
		path = self._warmup_cache.path(entry)
		cache_reused = entry.state is not None
		model = self.create_model(seed=seed, revision=batches.base_revision)
		try:
			history = self.fit(
				model,
				training,
				batches.data.canonical_texts,
				seed=seed,
				validation=validation,
				description="Warmup cache build",
				warmup_cache_entry=entry,
			)
			if (
				history.warmup_training_loss is None
				or history.warmup_validation_loss is None
			):
				raise ModelExecutionError(
					"Standalone warmup did not produce both train and validation losses."
				)
			return WarmupBuildResult(
				cache_path=path,
				cache_reused=cache_reused,
				training_rows=history.training_rows,
				epochs=len(history.training_losses),
				final_training_loss=history.warmup_training_loss,
				validation_loss=history.warmup_validation_loss,
			)
		finally:
			del model

	def validate(
		self,
		batches: LoRATrainingBatchRepository,
		*,
		early_stopping: int | None = None,
		plateau_factor: float = 0.95,
		plateau_patience: int = 2,
	) -> ValidationTrainingResult:
		"""Train against the saved holdout and align the selected epoch's predictions."""
		if self._standalone_warmup:
			raise ModelExecutionError(
				"Standalone warmup must use build_warmup for head-only evaluation."
			)
		run_started = self._timestamp()
		data = batches.data
		training = batches.get_training()
		validation = data.reference.loc[data.reference["split"].eq("validation")]
		originals = validation.loc[~validation["is_swapped"]]
		if originals.empty:
			raise ModelExecutionError("The holdout validation set is empty.")
		seed = self._config.random_state
		model = self.create_model(seed=seed, revision=batches.base_revision)
		try:
			history = self.fit(
				model,
				training,
				data.canonical_texts,
				seed=seed,
				validation=originals,
				description="Validation run",
				early_stopping=early_stopping,
				plateau_factor=plateau_factor,
				plateau_patience=plateau_patience,
			)
			if history.validation_probabilities is None:
				raise ModelExecutionError(
					"The holdout run did not produce validation predictions."
				)
			if self._config.ab_swap == "none":
				ids = originals["id"].to_numpy(dtype=np.int64, copy=True)
				probabilities = history.validation_probabilities
			else:
				ids = validation["id"].to_numpy(dtype=np.int64, copy=True)
				probabilities = ABSwapAverager.align_rows(
					ids,
					validation["is_swapped"].to_numpy(dtype=np.bool_),
					originals["id"].to_numpy(dtype=np.int64),
					history.validation_probabilities,
				)
		finally:
			del model
			with suppress(Exception):
				gc.collect()
			with suppress(Exception):
				torch.cuda.empty_cache()
		return ValidationTrainingResult(
			ids=ids,
			probabilities=probabilities,
			epochs=history.epochs,
			total_time_seconds=self._timestamp() - run_started,
			training_rows=history.training_rows,
			source_training_rows=int(
				data.reference.loc[data.reference["split"].eq("train"), "id"].nunique()
			),
			final_evaluation=history.final_evaluation,
			best_epoch=history.best_epoch,
			lr_reduction_count=history.lr_reduction_count,
		)

	def fit(
		self,
		model: LoRAQwenClassifier,
		training: PreparedTrainingSplit,
		records: tuple[PairwiseText, ...],
		*,
		seed: int,
		validation: pd.DataFrame | None = None,
		description: str = "Build",
		progress: TrainingProgress | None = None,
		warmup_cache_entry: WarmupCacheEntry | None = None,
		joint: JointCheckpoint | None = None,
		warmup_reference: pd.DataFrame | None = None,
		early_stopping: int | None = None,
		plateau_factor: float = 0.95,
		plateau_patience: int = 2,
	) -> LoRATrainingHistory:
		"""Train heads with plateau or exponential decay, then adapters with cosine decay."""
		if early_stopping is not None:
			if type(early_stopping) is not int or early_stopping <= 0:
				raise ModelExecutionError("early_stopping must be a positive integer.")
			if (
				not self._warmup_only
				or self._standalone_warmup
				or validation is None
				or warmup_cache_entry is not None
			):
				raise ModelExecutionError(
					"Early stopping requires frozen-head validation without a head-state cache."
				)
			if (
				isinstance(plateau_factor, bool)
				or not isinstance(plateau_factor, (int, float))
				or not math.isfinite(plateau_factor)
				or not 0.0 < plateau_factor < 1.0
			):
				raise ModelExecutionError(
					"plateau_factor must be a finite number in (0, 1)."
				)
			if type(plateau_patience) is not int or plateau_patience < 0:
				raise ModelExecutionError(
					"plateau_patience must be a non-negative integer."
				)
		elif self._config.warmup_build_epochs is None:
			raise ModelExecutionError(
				"Unbounded head training requires early_stopping."
			)
		warmup_epochs = self._config.warmup_build_epochs or 0
		if self._warmup_only != model.warmup_only:
			raise ModelExecutionError("Model and trainer warmup_only modes must match.")
		reference = training.reference if warmup_reference is None else warmup_reference
		if reference.empty:
			raise ModelExecutionError(f"{self._model_label} training received no rows.")
		if validation is not None and validation.empty:
			raise ModelExecutionError(
				f"{self._model_label} inference received no rows."
			)
		if not training.tokens.matches(records, model.base_revision):
			raise ModelExecutionError(
				f"Prepared {self._model_label} tokens do not match the model's base revision or data."
			)
		self._tokens = training.tokens
		# Cached tokens have already been checked, including every validation branch.
		self._tokens_for(records)
		context = training.warmup_context
		if context is not None and (
			context.base_revision != model.base_revision
			or context.backbone_hidden_size != model.backbone_hidden_size
		):
			raise ModelExecutionError(
				"Warmup cache context does not match the model backbone."
			)
		entry = None
		resume_joint = joint is not None and joint.phase != "warmup"
		if (
			not resume_joint
			and early_stopping is None
			and warmup_epochs
			and context is not None
		):
			entry = warmup_cache_entry or self._prepare_warmup(context, seed=seed)
		warmup_cache_entry = None
		reused_warmup = entry is not None and entry.state is not None
		completed_warmup_epochs = entry.completed_epochs if entry is not None else 0
		if resume_joint:
			completed_warmup_epochs = warmup_epochs
		remaining_warmup_epochs = warmup_epochs - completed_warmup_epochs
		mode = (
			"validation"
			if validation is not None and not self._standalone_warmup
			else "build"
		)
		if progress is None:
			progress = TrainingProgress(model=self._model_key, mode=mode)
		training_evaluation_steps = math.ceil(
			len(reference) / self._head_inference_batch_size
		)
		validation_steps = (
			0
			if validation is None
			else math.ceil(len(validation) / self._head_inference_batch_size)
		)
		loader: DataLoader[PairwiseBatch] | DataLoader[list[torch.Tensor]] | None = None
		warmup_training: DataLoader[list[torch.Tensor]] | None = None
		warmup_validation: DataLoader[list[torch.Tensor]] | None = None
		joint_validation_loader: DataLoader[BranchBatch] | None = None
		lr_schedule: _CosineLearningRateSchedule | None = None
		head_only_initial = self._warmup_only or bool(warmup_epochs)
		head_learning_rate = (
			self._config.warmup_learning_rate
			if head_only_initial
			else self._config.learning_rate
		)
		parameter_groups: list[dict[str, Any]] = [
			{"params": list(model.classifier.parameters()), "lr": head_learning_rate}
		]
		if not self._warmup_only:
			parameter_groups.insert(
				0,
				{
					"params": [
						parameter
						for parameter in model.backbone.parameters()
						if parameter.requires_grad
					],
					"lr": self._config.learning_rate,
				},
			)
		optimizer = AdamW(parameter_groups, weight_decay=self._config.weight_decay)
		head_lr_schedule = (
			_ExponentialLearningRateSchedule(
				optimizer,
				learning_rate=self._config.warmup_learning_rate,
				min_lr=self._config.warmup_build_min_lr,
				total_epochs=warmup_epochs,
			)
			if early_stopping is None and warmup_epochs
			else None
		)
		plateau_lr_schedule = (
			ReduceLROnPlateau(
				optimizer,
				mode="min",
				factor=plateau_factor,
				patience=plateau_patience,
				threshold=0,
				min_lr=0,
			)
			if early_stopping is not None
			else None
		)
		scaler = torch.amp.GradScaler("cuda", enabled=self._gpu.precision == "fp16")
		if reused_warmup:
			status = "Resuming" if remaining_warmup_epochs else "Reused"
			print(
				f"{status} {self._model_label} {self._head_stage} ({description}): "
				f"completed_epochs={completed_warmup_epochs}, "
				f"target_epochs={self._config.warmup_build_epochs}, "
				f"remaining_epochs={remaining_warmup_epochs}; "
				f"source_precision={entry.state['source_precision']}, "
				f"source_quantization={entry.state['metadata']['training_quantization']}, "
				f"precision={self._gpu.precision}; "
				f"source={entry.source_cache_path or self._warmup_cache.path(entry)}; "
				f"target={self._warmup_cache.path(entry)}",
				flush=True,
			)
		elif entry is not None:
			print(
				f"Rebuilding {self._model_label} {self._head_stage} ({description}): "
				f"completed_epochs=0, target_epochs={self._config.warmup_build_epochs}, "
				f"remaining_epochs={remaining_warmup_epochs}; "
				f"precision={self._gpu.precision}; {self._warmup_cache.path(entry)}",
				flush=True,
			)
		losses: list[float] = []
		executed_warmup_epochs = 0
		executed_joint_epochs = 0
		metrics: list[EpochMetrics] = []
		probabilities: np.ndarray | None = None
		warmup_training_loss: float | None = None
		warmup_validation_loss: float | None = None
		final_evaluation: FinalEvaluationMetrics | None = None
		best_epoch: int | None = None
		best_validation_loss = math.inf
		best_probabilities: np.ndarray | None = None
		unimproved_epochs = 0
		lr_reduction_count = 0
		total_epochs = warmup_epochs + (0 if self._warmup_only else self._config.epochs)
		first_epoch = completed_warmup_epochs + 1
		if (
			early_stopping is not None
			or warmup_epochs
			and (remaining_warmup_epochs or self._warmup_only)
		):
			# Extraction has its own stage, outside every warmup epoch timer.
			loader, warmup_training, warmup_validation = self._create_warmup_loaders(
				model,
				reference,
				records,
				context=context,
				validation=validation,
				seed=seed,
				progress=progress,
				description=description,
			)
		if reused_warmup:
			if remaining_warmup_epochs:
				self._advance_warmup_shuffle(
					loader, seed=seed, completed_epochs=completed_warmup_epochs
				)
			# Extraction and loader preparation must not advance the cached training RNG.
			self._warmup_cache.restore(entry, model.classifier, optimizer, scaler)
			# Retain only the target identity when a resumed run still needs publication.
			entry = (
				replace(entry, state=None, source_cache_path=None)
				if remaining_warmup_epochs
				else None
			)
		if self._warmup_only and reused_warmup and not remaining_warmup_epochs:
			evaluation_started = self._timestamp()
			progress.start_stage(
				stage="Cached head evaluation",
				total_steps=training_evaluation_steps + validation_steps,
			)
			with self._memory_stage("training"):
				warmup_training_loss, _ = self.evaluate(
					model,
					reference,
					records,
					feature_loader=warmup_training,
					head_only=True,
					criterion=self._warmup_criterion,
					stage="training evaluation",
					progress=progress,
					description=f"{description} cached head",
				)
			training_evaluated = self._timestamp()
			if validation is not None:
				with self._memory_stage("validation"):
					warmup_validation_loss, probabilities = self.evaluate(
						model,
						validation,
						records,
						feature_loader=warmup_validation,
						head_only=True,
						stage="validation",
						progress=progress,
						description=f"{description} cached head",
					)
			validation_evaluated = self._timestamp()
			final_evaluation = FinalEvaluationMetrics(
				training_loss=warmup_training_loss,
				validation_loss=warmup_validation_loss,
				training_time_seconds=training_evaluated - evaluation_started,
				validation_time_seconds=validation_evaluated - training_evaluated,
			)
			progress.finish_stage(f"{description} cached head")
		elif early_stopping is None and remaining_warmup_epochs:
			warmup_steps = OptimizerGroupLayout(
				len(reference), self._config.warmup_training_batch_size
			).update_count
			self._timestamp()
			progress.start_stage(
				stage=self._head_stage.capitalize(),
				total_steps=remaining_warmup_epochs
				* (warmup_steps + training_evaluation_steps + validation_steps),
			)
		epochs = (
			count(first_epoch)
			if early_stopping is not None
			else range(first_epoch, (warmup_epochs if joint else total_epochs) + 1)
		)
		for epoch in epochs:
			epoch_started = self._timestamp()
			head_only = self._warmup_only or epoch <= warmup_epochs
			stage = self._head_stage if head_only else "joint training"
			stage_epoch = epoch if head_only else epoch - warmup_epochs
			stage_epochs = warmup_epochs if head_only else self._config.epochs
			epoch_description = (
				f"{description} epoch {stage_epoch}"
				if early_stopping is not None
				else (
					f"{description} epoch {stage_epoch}/{stage_epochs} "
					f"(total {epoch}/{total_epochs})"
				)
			)
			if early_stopping is not None:
				epoch_steps = (
					OptimizerGroupLayout(
						len(reference), self._config.warmup_training_batch_size
					).update_count
					+ training_evaluation_steps
					+ validation_steps
				)
				progress.start_stage(
					stage=self._head_stage.capitalize(),
					total_steps=epoch_steps,
					# Epoch summaries below own the early-stopping logging cadence.
					milestone_percent=100,
				)
			if head_only:
				if head_lr_schedule is not None:
					head_lr_schedule.set_epoch(stage_epoch - 1)
			elif epoch == warmup_epochs + 1:
				# Drop all views of the shared CPU feature store before joint training.
				loader = None
				warmup_training = None
				warmup_validation = None
				loader = training.loader
				# Joint training starts with fresh AdamW moments and step counters.
				_set_group_learning_rates(
					optimizer.param_groups, self._config.learning_rate
				)
				optimizer.state.clear()
				joint_layout = OptimizerGroupLayout(
					len(reference),
					self._config.training_batch_size
					* self._config.gradient_accumulation_steps,
				)
				lr_schedule = self._joint_schedule(
					optimizer, (joint_layout.update_count,) * self._config.epochs
				)
				if validation is not None:
					joint_validation_loader = self._create_extraction_loader(
						validation["id"].drop_duplicates(),
						records,
						seed=self._config.random_state,
						extraction_budget=self._config.extraction_budget,
					)
				validation_extraction_steps = (
					0
					if joint_validation_loader is None
					else len(joint_validation_loader)
				)
				self._timestamp()
				progress.start_stage(
					stage="Joint training",
					total_steps=self._config.epochs
					* (
						joint_layout.update_count
						+ validation_extraction_steps
						+ validation_steps
					),
					milestone_percent=10,
				)
			training_started = self._timestamp()
			with self._memory_stage("training"):
				if not head_only:
					training.set_epoch(epoch - warmup_epochs - 1)
				epoch_losses = self._train_epoch(
					model,
					loader,
					optimizer,
					scaler,
					head_only=head_only,
					optimizer_group_rows=None
					if head_only
					else training.optimizer_group_rows,
					lr_schedule=lr_schedule,
					progress=progress,
					description=epoch_description,
					progress_stage="training" if early_stopping is not None else None,
				)
				if early_stopping is not None:
					optimization_finished = self._timestamp()
				loss = epoch_losses.training_loss
				last_step_training_loss = (
					None if head_only else epoch_losses.last_step_training_loss
				)
				if head_only:
					loss, _ = self.evaluate(
						model,
						reference,
						records,
						feature_loader=warmup_training,
						head_only=True,
						criterion=self._warmup_criterion,
						stage="training evaluation"
						if early_stopping is not None
						else f"{self._head_stage} training evaluation",
						progress=progress,
						description=epoch_description,
					)
					warmup_training_loss = loss
			training_finished = self._timestamp()
			if validation is not None:
				with self._memory_stage("validation"):
					validation_loss, probabilities = self.evaluate(
						model,
						validation,
						records,
						feature_loader=warmup_validation,
						extraction_loader=joint_validation_loader,
						head_only=head_only,
						stage="validation" if early_stopping is not None else None,
						progress=progress,
						description=epoch_description,
					)
				if head_only:
					warmup_validation_loss = validation_loss
				validation_finished = self._timestamp()
				metrics.append(
					EpochMetrics(
						epoch=epoch,
						training_loss=loss,
						validation_loss=validation_loss,
						training_time_seconds=training_finished - training_started,
						validation_time_seconds=validation_finished - training_finished,
						total_time_seconds=validation_finished - epoch_started,
						last_step_training_loss=last_step_training_loss,
						t=model.t,
					)
				)
				if plateau_lr_schedule is not None:
					previous_lrs = tuple(
						group["lr"] for group in optimizer.param_groups
					)
					plateau_lr_schedule.step(validation_loss)
					if any(
						group["lr"] < previous_lr
						for group, previous_lr in zip(
							optimizer.param_groups, previous_lrs
						)
					):
						lr_reduction_count += 1
				if early_stopping is not None:
					if validation_loss < best_validation_loss:
						best_validation_loss = validation_loss
						best_epoch = epoch
						best_probabilities = probabilities.copy()
						unimproved_epochs = 0
					else:
						unimproved_epochs += 1
						if (
							unimproved_epochs >= early_stopping
							and plateau_lr_schedule is not None
							and plateau_lr_schedule.patience > 0
						):
							# Step down patience across stages, keeping optimizer and scheduler state.
							plateau_lr_schedule.patience -= 1
							unimproved_epochs = 0
			losses.append(loss)
			if head_only:
				executed_warmup_epochs += 1
			else:
				executed_joint_epochs += 1
			if early_stopping is not None or stage_epoch == stage_epochs:
				epoch_finished = self._timestamp()
				progress.finish_stage(epoch_description, emit=early_stopping is None)
			message = (
				f"{self._model_label} validation epoch {epoch}: "
				f"time={format_duration(epoch_finished - epoch_started, milliseconds=True)} "
				f"train_loss={loss:.6f}"
				if early_stopping is not None
				else (
					f"{description} {stage} epoch {stage_epoch}/{stage_epochs} "
					f"(total {epoch}/{total_epochs}): train_loss={loss:.6f}"
				)
			)
			if last_step_training_loss is not None:
				message += f" last_step_training_loss={last_step_training_loss:.6f}"
			if validation is not None:
				message += f" validation_loss={validation_loss:.6f}"
			if early_stopping is not None:
				optimization_time = format_duration(
					optimization_finished - training_started, milliseconds=True
				)
				training_evaluation_time = format_duration(
					training_finished - optimization_finished, milliseconds=True
				)
				validation_time = format_duration(
					validation_finished - training_finished, milliseconds=True
				)
				message += (
					f" best_validation_loss={best_validation_loss:.6f}"
					f" best_epoch={best_epoch}"
					f" unimproved_epochs={unimproved_epochs}/{early_stopping}"
					f" optimization_time={optimization_time}"
					f" training_evaluation_time={training_evaluation_time}"
					f" validation_time={validation_time}"
				)
			should_stop = (
				early_stopping is not None and unimproved_epochs >= early_stopping
			)
			if should_stop:
				message = f"Early stopping {message}"
			if early_stopping is None or epoch % early_stopping == 0 or should_stop:
				print(message, flush=True)
			if should_stop:
				break
			if head_only and epoch == warmup_epochs and entry is not None:
				self._warmup_cache.save(entry, model.classifier, optimizer, scaler)
				print(
					f"Saved {self._model_label} {self._head_stage} ({description}): "
					f"source_precision={self._gpu.precision}; {self._warmup_cache.path(entry)}",
					flush=True,
				)
		if joint is not None:
			del loader, warmup_training, warmup_validation, probabilities
			if not resume_joint:
				joint.state["warmup_metrics"] = [asdict(item) for item in metrics]
				joint.state["warmup_losses"] = losses.copy()
			probabilities = self._joint_session(
				model, training, records, validation, optimizer, scaler, joint, progress
			)
			losses = joint.state["warmup_losses"] + [
				item["training_loss"] for item in joint.state["epochs"]
			]
			executed_warmup_epochs = len(joint.state["warmup_losses"])
			executed_joint_epochs = len(joint.state["epochs"])
			metrics = self.joint_metrics(joint)
		return LoRATrainingHistory(
			training_losses=tuple(losses),
			epochs=tuple(metrics),
			validation_probabilities=best_probabilities
			if early_stopping is not None
			else probabilities,
			training_rows=len(training.reference),
			warmup_training_loss=warmup_training_loss,
			warmup_validation_loss=warmup_validation_loss,
			executed_warmup_epochs=executed_warmup_epochs,
			executed_joint_epochs=executed_joint_epochs,
			final_evaluation=final_evaluation,
			best_epoch=best_epoch,
			lr_reduction_count=lr_reduction_count
			if plateau_lr_schedule is not None
			else None,
		)

	@staticmethod
	def joint_metrics(joint: JointCheckpoint) -> list[EpochMetrics]:
		metrics = [EpochMetrics(**item) for item in joint.state["warmup_metrics"]]
		for item in joint.state["epochs"]:
			if "validation_loss" in item:
				metrics.append(
					EpochMetrics(
						epoch=item["epoch"]
						+ joint.identity["training"]["warmup_build_epochs"],
						training_loss=item["training_loss"],
						last_step_training_loss=item["last_step_training_loss"],
						validation_loss=item["validation_loss"],
						training_time_seconds=item["training_time_seconds"],
						validation_time_seconds=item["validation_time_seconds"],
						total_time_seconds=item["training_time_seconds"]
						+ item["validation_time_seconds"],
						t=item["t"],
					)
				)
		return metrics

	def _joint_schedule(
		self, optimizer: AdamW, epoch_updates: tuple[int, ...]
	) -> _CosineLearningRateSchedule:
		config = self._config
		return _CosineLearningRateSchedule(
			optimizer,
			learning_rate=config.learning_rate,
			min_lr_ratio=config.min_lr_ratio,
			total_steps=sum(epoch_updates),
			delay_steps=sum(epoch_updates[: config.lr_decay_delay_epochs]),
		)

	def _joint_session(
		self,
		model: LoRAQwenClassifier,
		training: PreparedTrainingSplit,
		records: tuple[PairwiseText, ...],
		validation: pd.DataFrame | None,
		optimizer: AdamW,
		scaler: torch.amp.GradScaler,
		joint: JointCheckpoint,
		progress: TrainingProgress,
	) -> np.ndarray | None:
		config = self._config
		layout = OptimizerGroupLayout(
			len(training.reference),
			config.training_batch_size * config.gradient_accumulation_steps,
		)
		epoch_updates = (layout.update_count,) * config.epochs
		stages = joint.identity.get("validation_stages", ())
		if stages:
			group_size = config.training_batch_size * config.gradient_accumulation_steps
			epoch_updates = tuple(
				OptimizerGroupLayout(stage["rows"], group_size).update_count
				for stage in stages
				for _ in range(stage["epochs"])
			)
		schedule = self._joint_schedule(optimizer, epoch_updates)
		state = joint.state
		names = {id(parameter): name for name, parameter in model.named_parameters()}
		groups = [
			[names[id(parameter)] for parameter in group["params"]]
			for group in optimizer.param_groups
		]
		if joint.phase == "warmup":
			optimizer.state.clear()
			_set_group_learning_rates(optimizer.param_groups, config.learning_rate)
			state["optimizer_parameters"] = groups
		else:
			if groups != state["optimizer_parameters"]:
				raise ModelExecutionError(
					"Joint optimizer parameter order has changed."
				)
			payload = joint.load_blob(state["weights"])
			joint.load_weights(model, payload)
			if joint.phase != "pending_validation":
				optimizer.load_state_dict(payload["optimizer"])
				scaler.load_state_dict(payload["scaler"])
				schedule.restore(payload["step"])
			restore_rng(payload["rng"], model.device)
			del payload
		if joint.phase in {"warmup", "epoch_complete"}:
			epoch = state["epoch"] + 1
			previous_generator = None
			if epoch > 1:
				previous_generator = joint.load_blob(state["order"])["generator"]
				if validation is not None:
					restore_rng(
						joint.load_blob(state["epochs"][-1]["validation"])["rng"],
						model.device,
					)
			order = training.epoch_order(epoch - 1, layout, previous_generator)
			state["order"] = joint.save_blob(f"epoch-{epoch:04d}-order.pt", order)
			joint.save_update(
				model,
				optimizer,
				scaler,
				schedule.consumed,
				epoch=epoch,
				update=0,
				rows=0,
				loss_sum=0.0,
				last_loss=0.0,
				elapsed=0.0,
				final=False,
			)
		else:
			epoch = state["epoch"]
			order = (
				joint.load_blob(state["order"]) if joint.phase == "training" else None
			)
		label = f"Joint epoch {epoch}/{config.epochs}"
		if stages:
			stage = stages[-1] if epoch == config.epochs else stages[0]
			print(
				f"{label} ({stage['stage']}): {stage['sources']}, ties={stage['ties']:,}, updates={layout.update_count:,}",
				flush=True,
			)
		if joint.phase == "training":
			cursor = state["update"]
			if schedule.consumed != sum(epoch_updates[: epoch - 1]) + cursor:
				raise ModelExecutionError("Joint schedule and update cursors disagree.")
			loader = training.remaining_loader(order["groups"], cursor)
			progress.start_stage(stage=label, total_steps=layout.update_count - cursor)
			prior_seconds = state["training_seconds"]
			start = self._timestamp()

			def commit_group(update, rows, loss_sum, last_loss):
				joint.save_update(
					model,
					optimizer,
					scaler,
					schedule.consumed,
					epoch=epoch,
					update=update,
					rows=rows,
					loss_sum=loss_sum,
					last_loss=last_loss,
					elapsed=prior_seconds + self._timestamp() - start,
					final=update == layout.update_count,
				)

			with self._memory_stage("training"):
				self._train_epoch(
					model,
					loader,
					optimizer,
					scaler,
					lr_schedule=schedule,
					progress=progress,
					description=label,
					start_group=cursor,
					initial_rows=state["rows"],
					initial_loss=state["loss_sum"],
					on_group=commit_group,
				)
			progress.finish_stage(label)
		probabilities = None
		if joint.phase == "pending_validation":
			if validation is None:
				raise ModelExecutionError(
					"A pending joint validation requires holdout rows."
				)
			joint.action("validation", epoch)
			joint.commit()
			start = self._timestamp()
			extraction = self._create_extraction_loader(
				validation["id"].drop_duplicates(),
				records,
				seed=config.random_state,
				extraction_budget=config.extraction_budget,
			)
			progress.start_stage(
				stage=f"{label} validation",
				total_steps=len(extraction)
				+ math.ceil(len(validation) / self._head_inference_batch_size),
			)
			with self._memory_stage("validation"):
				loss, probabilities = self.evaluate(
					model,
					validation,
					records,
					extraction_loader=extraction,
					progress=progress,
					description=label,
				)
			joint.finish_validation(
				model,
				validation["id"].to_numpy(dtype=np.int64, copy=True),
				probabilities,
				loss,
				self._timestamp() - start,
			)
			progress.finish_stage(label)
		last = state["epochs"][-1]
		message = f"{label}: train_loss={last['training_loss']:.6f} last_step_training_loss={last['last_step_training_loss']:.6f}"
		if "validation_loss" in last:
			message += f" validation_loss={last['validation_loss']:.6f}"
		print(message, flush=True)
		return probabilities

	def _prepare_warmup(
		self, context: WarmupCacheContext | None, *, seed: int
	) -> WarmupCacheEntry | None:
		"""Leave manually constructed splits and disabled warmup uncached."""
		if not self._config.warmup_build_epochs or context is None:
			return None
		if self._lora_warmup_cache is not None and not self._refresh_cache:
			entry = self._lora_warmup_cache.prepare(context, seed=seed)
			if entry.state is not None:
				return entry
		return self._warmup_cache.prepare(
			context, seed=seed, refresh=self._refresh_cache
		)

	def _memory_stage(
		self, name: Literal["training", "validation"]
	) -> AbstractContextManager[None]:
		"""Keep memory monitoring independent of progress and optional for callers."""
		if self._gpu_memory_monitor is None:
			return nullcontext()
		return self._gpu_memory_monitor.stage(name)

	def _timestamp(self) -> float:
		"""Wait for this device's GPU work before reading the monotonic clock."""
		if self._device.type == "cuda":
			torch.cuda.synchronize(self._device)
		return perf_counter()

	def _train_epoch(
		self,
		model: LoRAQwenClassifier,
		loader: DataLoader[PairwiseBatch] | DataLoader[list[torch.Tensor]],
		optimizer: AdamW,
		scaler: torch.amp.GradScaler,
		*,
		head_only: bool = False,
		optimizer_group_rows: tuple[int, ...] | None = None,
		lr_schedule: _CosineLearningRateSchedule | None = None,
		progress: TrainingProgress | None = None,
		description: str = "Build",
		progress_stage: str | None = None,
		start_group: int = 0,
		initial_rows: int = 0,
		initial_loss: float = 0.0,
		on_group: Callable[[int, int, float, float], None] | None = None,
	) -> _EpochTrainingLosses:
		"""Optimize one epoch and report its average and last optimizer-group loss."""
		criterion = self._warmup_criterion if head_only else self._criterion
		model.train()
		if head_only and model.backbone is not None:
			model.backbone.eval()
		optimizer.zero_grad(set_to_none=True)
		effective_batch_size = (
			self._config.warmup_training_batch_size
			if head_only
			else self._config.training_batch_size
			* self._config.gradient_accumulation_steps
		)
		total_rows = len(loader.dataset)
		loss_total = torch.full(
			(), initial_loss, device=self._device, dtype=torch.float64
		)
		group_loss_total = torch.zeros_like(loss_total)
		finite_losses = torch.ones((), device=self._device, dtype=torch.bool)
		trainable_parameters = [
			parameter for parameter in model.parameters() if parameter.requires_grad
		]
		rows_total = initial_rows
		group_rows = 0
		group_processed = 0
		layout = OptimizerGroupLayout(total_rows, effective_batch_size)
		expected_groups = layout.row_counts
		if optimizer_group_rows is None:
			optimizer_group_rows = expected_groups
		elif optimizer_group_rows != expected_groups:
			raise RuntimeError(
				f"A {self._model_label} batch plan has invalid optimizer-group sizes."
			)
		if sum(optimizer_group_rows[:start_group]) != initial_rows:
			raise ModelExecutionError(
				"Committed row count disagrees with joint batch order."
			)
		planned_groups = iter(optimizer_group_rows[start_group:])
		consumed = start_group
		for batch in loader:
			if group_processed == 0:
				group_rows = next(planned_groups, 0)
				if not 0 < group_rows <= total_rows - rows_total:
					raise RuntimeError(
						f"A {self._model_label} batch plan has an invalid optimizer group."
					)
				group_loss_total.zero_()
			if head_only:
				features, labels = batch
				features = features.to(self._device, non_blocking=True)
				labels = labels.to(self._device, non_blocking=True)
				encoding_context = nullcontext((features[:, 0], features[:, 1]))
			else:
				labels = batch.labels.to(self._device, non_blocking=True)
				encoding_context = model.batch_encodings(
					batch,
					accumulating=group_processed > 0,
					monitor=self._gpu_memory_monitor,
				)
			with encoding_context as encodings:
				if self._config.ab_swap == "inf":
					log_probabilities = ABSwapAverager.log_probabilities(
						model.classifier, *encodings
					)
					loss_sum = criterion.from_log_probabilities(
						log_probabilities, labels
					)
				else:
					logits = model.classifier(*encodings)
					loss_sum = criterion(logits, labels)
				finite_losses.logical_and_(torch.isfinite(loss_sum.detach()))
				scaler.scale(loss_sum / group_rows).backward()
			loss_total.add_(loss_sum.detach())
			group_loss_total.add_(loss_sum.detach())
			rows_total += int(labels.shape[0])
			group_processed += int(labels.shape[0])
			if group_processed > group_rows:
				raise RuntimeError(
					f"A {self._model_label} micro-batch crossed an optimizer update boundary."
				)
			if group_processed == group_rows:
				if not bool(finite_losses):
					raise ModelExecutionError(
						f"{self._model_label} training produced a non-finite loss."
					)
				scaler.unscale_(optimizer)
				torch.nn.utils.clip_grad_norm_(
					trainable_parameters,
					self._config.max_grad_norm,
				)
				if lr_schedule is not None:
					lr_schedule.step()
				scaler.step(optimizer)
				scaler.update()
				optimizer.zero_grad(set_to_none=True)
				group_processed = 0
				consumed += 1
				if on_group is not None:
					on_group(
						consumed,
						rows_total,
						loss_total.item(),
						group_loss_total.item() / group_rows,
					)
				if progress is not None:
					# A consumed group advances progress even if FP16 skips its update.
					progress.advance(
						description,
						stage=progress_stage
						or (self._head_stage if head_only else "joint training"),
					)
		if (
			group_processed
			or rows_total != total_rows
			or next(planned_groups, None) is not None
		):
			raise RuntimeError(
				f"{self._model_label} training did not consume the complete optimizer-group plan."
			)
		return _EpochTrainingLosses(
			training_loss=loss_total.item() / rows_total,
			last_step_training_loss=group_loss_total.item() / group_rows,
		)

	@staticmethod
	def _advance_warmup_shuffle(
		loader: DataLoader[list[torch.Tensor]], *, seed: int, completed_epochs: int
	) -> None:
		"""Replay only index batches to recover the legacy loader's shuffle state."""
		generator = torch.Generator().manual_seed(seed)
		# Replay DataLoader iteration as well as sampling: each epoch draws a base seed.
		index_loader = DataLoader(
			range(len(loader.dataset)),
			batch_size=loader.batch_size,
			shuffle=True,
			drop_last=loader.drop_last,
			generator=generator,
		)
		for _ in range(completed_epochs):
			for _ in index_loader:
				pass
		loader.generator.set_state(generator.get_state())

	def _create_warmup_loaders(
		self,
		model: LoRAQwenClassifier,
		reference: pd.DataFrame,
		records: tuple[PairwiseText, ...],
		*,
		context: WarmupCacheContext | None,
		validation: pd.DataFrame | None,
		seed: int,
		progress: TrainingProgress,
		description: str,
	) -> tuple[
		DataLoader[list[torch.Tensor]],
		DataLoader[list[torch.Tensor]],
		DataLoader[list[torch.Tensor]] | None,
	]:
		"""Reuse frozen branch features, extracting only missing unique warmup inputs."""
		ids = reference["id"]
		if validation is not None:
			ids = pd.concat((ids, validation["id"]), ignore_index=True)
		canonical_ids = ids.drop_duplicates()
		row_ids = tuple(int(row_id) for row_id in canonical_ids)
		cache_entry = None
		if context is not None and not self._quantize_training:
			cache_entry = self._warmup_feature_cache.prepare(
				BranchTokenDataset(canonical_ids, self._tokens_for(records)),
				context,
				model_name=self._config.model_name,
				precision=self._gpu.precision,
				feature_dtype=model.feature_dtype,
				refresh_cache=self._refresh_cache,
			)
		extraction_budget = (
			self._config.extraction_budget
			if self._warmup_only
			else self._config.warmup_extraction_budget
		)
		with nullcontext() if model.warmup_only else model.backbone.disable_adapter():
			model.eval()
			if cache_entry is not None and not cache_entry.rows.missing:
				embeddings = PairwiseFeatureStore(
					row_ids,
					cache_entry.rows.features.view(
						len(row_ids), 2, model.backbone_hidden_size
					),
				)
			else:
				if model.warmup_only:
					# Loading is needed only on misses, outside extraction-stage timing.
					model.load_frozen_backbone()
				extraction_loader = self._create_extraction_loader(
					canonical_ids,
					records,
					seed=seed,
					extraction_budget=extraction_budget,
					indices=cache_entry.missing_indices
					if cache_entry is not None
					else None,
				)
				self._timestamp()
				progress.start_stage(
					stage=(
						"Frozen feature extraction"
						if self._warmup_only and not self._standalone_warmup
						else "Warmup feature extraction"
					),
					total_steps=len(extraction_loader),
				)
				embeddings = self._extract_features(
					model,
					canonical_ids,
					records,
					extraction_budget=extraction_budget,
					seed=seed,
					stage=(
						"frozen"
						if self._warmup_only and not self._standalone_warmup
						else "warmup"
					),
					extraction_loader=extraction_loader,
					target=cache_entry.rows.features
					if cache_entry is not None
					else None,
					progress=progress,
					description=description,
				)
				self._timestamp()
				progress.finish_stage(description)
		if cache_entry is not None and cache_entry.rows.missing:
			self._warmup_feature_cache.save(cache_entry)
		training_loader = DataLoader(
			embeddings.dataset(reference),
			batch_size=self._config.warmup_training_batch_size,
			shuffle=True,
			pin_memory=True,
			generator=torch.Generator().manual_seed(seed),
		)
		training_evaluation_loader = self._create_feature_loader(embeddings, reference)
		validation_loader = (
			self._create_feature_loader(embeddings, validation)
			if validation is not None
			else None
		)
		return training_loader, training_evaluation_loader, validation_loader

	def _extract_features(
		self,
		model: LoRAQwenClassifier,
		row_ids: pd.Series,
		records: tuple[PairwiseText, ...],
		*,
		extraction_budget: int,
		seed: int,
		stage: str,
		extraction_loader: DataLoader[BranchBatch] | None = None,
		target: torch.Tensor | None = None,
		progress: TrainingProgress | None = None,
		description: str = "",
	) -> PairwiseFeatureStore:
		"""Encode each requested ID once in canonical orientation with current weights."""
		canonical_ids = row_ids.drop_duplicates()
		if extraction_loader is None:
			extraction_loader = self._create_extraction_loader(
				canonical_ids,
				records,
				seed=seed,
				extraction_budget=extraction_budget,
			)
		return LoRAEmbeddingExtractor(self._model_label).extract(
			model,
			extraction_loader,
			tuple(int(row_id) for row_id in canonical_ids),
			stage=stage,
			target=target,
			progress=progress,
			description=description,
		)

	@property
	def _head_inference_batch_size(self) -> int:
		"""Reuse the standalone warmup batch size without requiring LoRA settings."""
		return (
			self._config.warmup_training_batch_size
			if self._warmup_only
			else self._config.head_inference_batch_size
		)

	def _create_feature_loader(
		self, embeddings: PairwiseFeatureStore, reference: pd.DataFrame
	) -> DataLoader[list[torch.Tensor]]:
		"""Select reference-ordered feature views for head-only inference."""
		return DataLoader(
			embeddings.dataset(reference),
			batch_size=self._head_inference_batch_size,
			shuffle=False,
			pin_memory=True,
			generator=torch.Generator().manual_seed(self._config.random_state),
		)

	@torch.no_grad()
	def evaluate(
		self,
		model: LoRAQwenClassifier,
		reference: pd.DataFrame,
		records: tuple[PairwiseText, ...],
		*,
		feature_loader: DataLoader[list[torch.Tensor]] | None = None,
		extraction_loader: DataLoader[BranchBatch] | None = None,
		head_only: bool = False,
		criterion: ClassificationLoss | None = None,
		stage: str | None = None,
		progress: TrainingProgress | None = None,
		description: str = "",
	) -> tuple[float, np.ndarray]:
		"""Extract current features or reuse warmup views, then run head inference."""
		if reference.empty:
			raise ModelExecutionError(
				f"{self._model_label} inference received no rows."
			)
		model.eval()
		progress_stage = stage or (
			f"{self._head_stage} validation" if head_only else "joint validation"
		)
		if feature_loader is None:
			embeddings = self._extract_features(
				model,
				reference["id"],
				records,
				extraction_budget=self._config.extraction_budget,
				seed=self._config.random_state,
				stage=progress_stage,
				extraction_loader=extraction_loader,
				progress=progress,
				description=description,
			)
			feature_loader = self._create_feature_loader(embeddings, reference)
		if len(feature_loader.dataset) != len(reference):
			raise ModelExecutionError(
				f"{self._model_label} inference features do not match the reference row count."
			)
		probabilities = torch.empty(
			(len(reference), 3), device=self._device, dtype=torch.float32
		)
		loss_total = torch.zeros((), device=self._device, dtype=torch.float64)
		finite_probabilities = torch.ones((), device=self._device, dtype=torch.bool)
		start = 0
		for features, labels in feature_loader:
			features = features.to(self._device, non_blocking=True)
			if self._config.ab_swap == "none":
				log_probabilities = F.log_softmax(
					model.classifier(features[:, 0], features[:, 1]), dim=-1
				)
			else:
				log_probabilities = ABSwapAverager.log_probabilities(
					model.classifier, features[:, 0], features[:, 1]
				)
			finite_probabilities.logical_and_(torch.isfinite(log_probabilities).all())
			labels = labels.to(self._device, non_blocking=True)
			loss_total.add_(
				F.nll_loss(log_probabilities, labels, reduction="sum")
				if criterion is None
				else criterion.from_log_probabilities(log_probabilities, labels)
			)
			stop = start + log_probabilities.shape[0]
			if stop > len(reference):
				raise ModelExecutionError(
					f"{self._model_label} inference exceeded the reference row count."
				)
			probabilities[start:stop].copy_(log_probabilities.exp())
			start = stop
			if progress is not None and stop < len(reference):
				progress.advance(
					description,
					stage=progress_stage,
				)
		if start != len(reference):
			raise ModelExecutionError(
				f"{self._model_label} inference did not consume every reference row."
			)
		if not bool(finite_probabilities):
			raise ModelExecutionError(
				f"{self._model_label} inference produced non-finite probabilities."
			)
		loss = loss_total.item() / start
		if not math.isfinite(loss):
			raise ModelExecutionError(
				f"{self._model_label} inference produced a non-finite loss."
			)
		result = loss, probabilities.cpu().numpy()
		if progress is not None:
			# Complete the last batch only after the existing result checks succeed.
			progress.advance(description, stage=progress_stage)
		return result

	def prepare_tokens(
		self,
		records: tuple[PairwiseText, ...],
		*,
		token_cache: TokenizationCache,
		revision: str | None,
	) -> PairwiseTokenStore:
		"""Prepare full inputs on CPU using the tokenizer that rendered their template."""
		if self._model_initialized and revision != self._base_revision:
			raise ModelExecutionError(
				f"Prepared {self._model_label} tokens do not match the model's base revision."
			)
		self._tokens = PairwiseTokenStore(
			records,
			token_cache,
			revision=revision,
			max_length=self._config.max_length,
			refresh_cache=self._refresh_cache,
			max_length_field=f"{self._config_key}.max_length",
		)
		return self._tokens

	def _tokens_for(self, records: tuple[PairwiseText, ...]) -> PairwiseTokenStore:
		"""Reuse token storage across stages while keeping tokenizer revisions aligned."""
		if not self._model_initialized:
			raise RuntimeError(
				f"Initialize a {self._model_label} model before creating its loaders."
			)
		if self._tokens is None or not self._tokens.matches(
			records, self._base_revision
		):
			cache = TokenizationCache.from_pretrained(
				self._token_cache_dir,
				self._config.model_name,
				revision=self._base_revision,
			)
			self.prepare_tokens(
				records,
				token_cache=cache,
				revision=self._base_revision,
			)
		return self._tokens

	def _create_extraction_loader(
		self,
		row_ids: pd.Series,
		records: tuple[PairwiseText, ...],
		*,
		seed: int,
		extraction_budget: int,
		indices: Sequence[int] | None = None,
	) -> DataLoader[BranchBatch]:
		"""Batch individual A/B branches with the frozen model's extraction semantics."""
		tokens = self._tokens_for(records)
		dataset = BranchTokenDataset(row_ids, tokens)
		sampler = ExtractionBatchSampler(
			[dataset.branch_length(index) for index in range(len(dataset))],
			extraction_budget,
			indices=indices,
		)
		workers = self._config.dataloader_workers
		generator = torch.Generator().manual_seed(seed)
		options = {
			"collate_fn": BranchCollator(tokens.pad_token_id),
			"num_workers": workers,
			"pin_memory": True,
			"persistent_workers": workers > 0,
			"generator": generator,
		}
		return DataLoader(
			dataset,
			batch_sampler=sampler,
			**options,
		)

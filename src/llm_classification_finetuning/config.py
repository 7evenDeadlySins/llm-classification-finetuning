"""Load and validate application configuration."""

from __future__ import annotations

import ast
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .errors import ConfigurationError

MAX_VALIDATION_ROW_DEVIATION = 0.005

MAX_VALIDATION_ROW_DEVIATION = 0.005

DEFAULT_T = 5**0.5

LORA_WARMUP_FIELDS = (
	"warmup_build_epochs",
	"warmup_training_batch_size",
	"warmup_learning_rate",
	"warmup_build_min_lr",
)


@dataclass(frozen=True, slots=True)
class DataConfig:
	"""Locations and competition identity used by the data pipeline."""

	competition: str
	raw_dir: Path
	processed_path: Path
	build_supplement_path: Path | None = None
	train_supplement_path: Path | None = None
	external_rank_path: Path | None = None
	joint_validation_rank_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ValidationConfig:
	"""Parameters controlling a deterministic grouped holdout split."""

	validation_fraction: float
	random_state: int
	tokenizer_name: str = "Skywork/Skywork-Reward-V2-Qwen3-4B"
	tokenizer_revision: str | None = None
	max_token_deviation: float = 0.005


@dataclass(frozen=True, slots=True)
class GPUConfig:
	"""Single-GPU model execution settings."""

	device: str
	precision: str
	attention_implementation: str
	allow_tf32: bool


@dataclass(frozen=True, slots=True)
class ModelConfig:
	"""Hyperparameters for one frozen-backbone comparison model."""

	model_name: str
	max_length: int
	extraction_budget: int
	training_batch_size: int
	hidden_size: int
	dropout: float
	epochs: int
	learning_rate: float
	weight_decay: float
	random_state: int
	dataloader_workers: int
	ab_swap: str
	label_smoothing: float = 0.0


@dataclass(frozen=True, slots=True)
class WarmupModelConfig:
	"""Shared model, head, and optimization settings for head warmup."""

	model_name: str
	max_length: int
	hidden_size: int
	dropout: float
	weight_decay: float
	warmup_build_epochs: int | None
	extraction_budget: int
	warmup_training_batch_size: int
	warmup_learning_rate: float
	max_grad_norm: float
	random_state: int
	dataloader_workers: int
	ab_swap: str
	label_smoothing: float = field(default=0.0, kw_only=True)
	t: float = field(default=DEFAULT_T, kw_only=True)
	warmup_build_min_lr: float = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class SR2ModelConfig:
	"""Frozen-Skywork validation and warmup-compatible build settings."""

	model_name: str
	max_length: int
	extraction_budget: int
	training_batch_size: int
	hidden_size: int
	dropout: float
	learning_rate: float
	weight_decay: float
	random_state: int
	dataloader_workers: int
	ab_swap: str
	label_smoothing: float = 0.0
	t: float = field(default=DEFAULT_T, kw_only=True)
	build_epochs: int | None = field(default=None, kw_only=True)
	max_grad_norm: float = field(kw_only=True)
	build_min_lr: float = field(kw_only=True)
	factor: float = field(default=0.95, kw_only=True)
	patience: int = field(default=2, kw_only=True)
	early_stopping: int = field(default=7, kw_only=True)

	def as_warmup_config(self, *, validation: bool = False) -> WarmupModelConfig:
		"""Translate head settings, leaving validation's epoch count unbounded."""
		values = asdict(self)
		for name in ("early_stopping", "factor", "patience"):
			values.pop(name)
		if validation:
			values["build_epochs"] = None
		for name in LORA_WARMUP_FIELDS:
			values[name] = values.pop(name.removeprefix("warmup_"))
		return WarmupModelConfig(**values)


@dataclass(frozen=True, slots=True)
class LoRAModelConfig(WarmupModelConfig):
	"""Effective adapter settings, with warmup optimization and extraction resolved."""

	warmup_extraction_budget: int
	training_batch_size: int
	head_inference_batch_size: int
	gradient_accumulation_steps: int
	epochs: int
	learning_rate: float
	lora_rank: int
	lora_alpha: int
	lora_dropout: float
	lora_target_modules: tuple[str, ...]
	min_lr_ratio: float = field(default=0.125, kw_only=True)
	lr_decay_delay_epochs: int = field(default=0, kw_only=True)
	warmup_label_smoothing: float = field(default=0.0, kw_only=True)
	gradient_checkpointing_threshold: int = 0
	gradient_checkpointing_budget: int = 0


@dataclass(frozen=True, slots=True)
class AppConfig:
	"""Validated application configuration."""

	data: DataConfig
	validation: ValidationConfig
	gpu: GPUConfig
	cache_dir: Path
	result_dir: Path
	warmup: WarmupModelConfig | None = None
	SR2_Qwen3_4B_lora: LoRAModelConfig | None = None
	SR2_Qwen3_4B: SR2ModelConfig | None = None

	@classmethod
	def load(cls, config_path: Path) -> AppConfig:
		"""Read YAML and .env, resolving data, cache, and result paths from the cwd."""
		working_dir = Path.cwd()
		load_dotenv(dotenv_path=working_dir / ".env", override=False)
		resolved_config_path = config_path.expanduser().resolve()
		if not resolved_config_path.is_file():
			raise ConfigurationError(
				f"Configuration file not found: {resolved_config_path}"
			)

		try:
			with resolved_config_path.open(encoding="utf-8") as config_file:
				raw_config = yaml.safe_load(config_file)
		except yaml.YAMLError as error:
			raise ConfigurationError(
				f"Invalid YAML in {resolved_config_path}: {error}"
			) from error
		except OSError as error:
			raise ConfigurationError(
				f"Could not read configuration {resolved_config_path}: {error}"
			) from error

		root = _require_mapping(raw_config, "configuration root")
		if "cross_validation" in root:
			raise ConfigurationError(
				"Legacy cross_validation settings are no longer supported. Replace "
				"them with validation (validation_fraction: 0.2, "
				"max_token_deviation: 0.005), remove n_splits, set data.processed_path "
				"to data/processed/train_validation.parquet, and run 'uv run preprocess'."
			)
		_reject_unknown_keys(
			root,
			{
				"data",
				"validation",
				"gpu",
				"t",
				"SR2_Qwen3_4B_lora",
				"SR2_Qwen3_4B",
				"warmup",
			},
			"configuration root",
		)

		data_section = _require_mapping(root.get("data"), "data")
		_reject_unknown_keys(
			data_section,
			{
				"competition",
				"raw_dir",
				"processed_path",
				"build_supplement_path",
				"train_supplement_path",
				"external_rank_path",
				"joint_validation_rank_path",
			},
			"data",
		)
		validation_section = _require_mapping(root.get("validation"), "validation")
		_reject_unknown_keys(
			validation_section,
			{
				"validation_fraction",
				"random_state",
				"tokenizer_name",
				"tokenizer_revision",
				"max_token_deviation",
			},
			"validation",
		)
		gpu_section = _require_mapping(root.get("gpu"), "gpu")
		_reject_unknown_keys(
			gpu_section,
			{
				"device",
				"precision",
				"attention_implementation",
				"allow_tf32",
			},
			"gpu",
		)
		t = _require_float(root.get("t", DEFAULT_T), "t")
		if abs(t) > float.fromhex("0x1.fffffep127"):
			raise ConfigurationError("t must be within the finite FP32 range.")
		warmup = _load_warmup_model_config(root, t=t) if "warmup" in root else None
		SR2_Qwen3_4B = (
			_load_sr2_model_config(root, t=t) if "SR2_Qwen3_4B" in root else None
		)
		SR2_Qwen3_4B_lora = (
			_load_lora_model_config(root, warmup)
			if "SR2_Qwen3_4B_lora" in root
			else None
		)

		competition = _require_non_empty_string(
			data_section.get("competition"), "data.competition"
		)
		raw_dir = _resolve_path(
			working_dir,
			_require_non_empty_string(data_section.get("raw_dir"), "data.raw_dir"),
		)
		processed_path = _resolve_path(
			working_dir,
			_require_non_empty_string(
				data_section.get("processed_path"), "data.processed_path"
			),
		)
		if processed_path.suffix.lower() != ".parquet":
			raise ConfigurationError(
				"data.processed_path must point to a .parquet file."
			)

		def rank_path(field: str) -> Path | None:
			value = data_section.get(field)
			if value is None:
				return None
			path = _resolve_path(
				working_dir, _require_non_empty_string(value, f"data.{field}")
			)
			if path.suffix.lower() != ".csv":
				raise ConfigurationError(f"data.{field} must point to a .csv file.")
			return path

		build_supplement_value = data_section.get("build_supplement_path")
		build_supplement_path = (
			None
			if build_supplement_value is None
			else _resolve_path(
				working_dir,
				_require_non_empty_string(
					build_supplement_value, "data.build_supplement_path"
				),
			)
		)
		if build_supplement_path is not None and (
			build_supplement_path.suffix.lower() != ".parquet"
			or build_supplement_path == processed_path
		):
			raise ConfigurationError(
				"data.build_supplement_path must be a separate .parquet path."
			)
		train_supplement_value = data_section.get("train_supplement_path")
		train_supplement_path = (
			None
			if train_supplement_value is None
			else _resolve_path(
				working_dir,
				_require_non_empty_string(
					train_supplement_value, "data.train_supplement_path"
				),
			)
		)
		if train_supplement_path is not None and (
			train_supplement_path.suffix.lower() != ".parquet"
			or train_supplement_path in {processed_path, build_supplement_path}
		):
			raise ConfigurationError(
				"data.train_supplement_path must be a separate .parquet path."
			)
		if train_supplement_path is not None and build_supplement_path is not None:
			train_dir, build_dir = (
				train_supplement_path.parent,
				build_supplement_path.parent,
			)
			if train_dir.is_relative_to(build_dir) or build_dir.is_relative_to(
				train_dir
			):
				raise ConfigurationError(
					"Train and build supplements must use separate, non-nested directories."
				)

		validation_fraction = _require_float(
			validation_section.get("validation_fraction", 0.2),
			"validation.validation_fraction",
		)
		if not 0.0 < validation_fraction < 1.0:
			raise ConfigurationError(
				"validation.validation_fraction must be in (0, 1)."
			)

		random_state = _require_integer(
			validation_section.get("random_state"),
			"validation.random_state",
		)
		tokenizer_name = _require_non_empty_string(
			validation_section.get(
				"tokenizer_name", "Skywork/Skywork-Reward-V2-Qwen3-4B"
			),
			"validation.tokenizer_name",
		)
		tokenizer_revision = validation_section.get("tokenizer_revision")
		if tokenizer_revision is not None:
			tokenizer_revision = _require_non_empty_string(
				tokenizer_revision, "validation.tokenizer_revision"
			)
		max_token_deviation = _require_float(
			validation_section.get("max_token_deviation", 0.005),
			"validation.max_token_deviation",
		)
		if not 0.0 < max_token_deviation < 1.0:
			raise ConfigurationError(
				"validation.max_token_deviation must be in (0, 1)."
			)

		device = _require_cuda_device(gpu_section.get("device"), "gpu.device")
		precision = _require_choice(
			gpu_section.get("precision"),
			"gpu.precision",
			{"bf16", "fp16", "fp32"},
		)
		attention_implementation = _require_choice(
			gpu_section.get("attention_implementation"),
			"gpu.attention_implementation",
			{"sdpa", "eager"},
		)
		allow_tf32 = _require_boolean(gpu_section.get("allow_tf32"), "gpu.allow_tf32")

		return cls(
			cache_dir=resolve_cache_dir(working_dir),
			result_dir=resolve_result_dir(working_dir),
			data=DataConfig(
				competition=competition,
				raw_dir=raw_dir,
				processed_path=processed_path,
				build_supplement_path=build_supplement_path,
				train_supplement_path=train_supplement_path,
				external_rank_path=rank_path("external_rank_path"),
				joint_validation_rank_path=rank_path("joint_validation_rank_path"),
			),
			validation=ValidationConfig(
				validation_fraction=validation_fraction,
				random_state=random_state,
				tokenizer_name=tokenizer_name,
				tokenizer_revision=tokenizer_revision,
				max_token_deviation=max_token_deviation,
			),
			gpu=GPUConfig(
				device=device,
				precision=precision,
				attention_implementation=attention_implementation,
				allow_tf32=allow_tf32,
			),
			warmup=warmup,
			SR2_Qwen3_4B_lora=SR2_Qwen3_4B_lora,
			SR2_Qwen3_4B=SR2_Qwen3_4B,
		)


def resolve_cache_dir(base_dir: Path) -> Path:
	return _resolve_path(base_dir, os.environ.get("CACHE_PATH", "").strip() or "cache")


def resolve_result_dir(base_dir: Path) -> Path:
	"""Resolve RESULT_PATH after the caller loads its working-directory .env."""
	return _resolve_path(
		base_dir, os.environ.get("RESULT_PATH", "").strip() or "results"
	)


def _load_sr2_model_config(root: Mapping[str, Any], *, t: float) -> SR2ModelConfig:
	section_name = "SR2_Qwen3_4B"
	section = dict(_require_mapping(root.get(section_name), section_name))
	early_stopping = _require_positive_integer(
		section.pop("early_stopping", 7), f"{section_name}.early_stopping"
	)
	factor = _require_float(section.pop("factor", 0.95), f"{section_name}.factor")
	if not 0.0 < factor < 1.0:
		raise ConfigurationError(f"{section_name}.factor must be in (0, 1).")
	patience = _require_integer(section.pop("patience", 2), f"{section_name}.patience")
	if patience < 0:
		raise ConfigurationError(f"{section_name}.patience cannot be negative.")
	shared = _load_warmup_model_config(
		{section_name: section}, section_name, t=t, allow_unbounded_epochs=True
	)
	aliases = {name: name.removeprefix("warmup_") for name in LORA_WARMUP_FIELDS}
	if shared.warmup_build_epochs is not None and shared.warmup_build_epochs <= 0:
		raise ConfigurationError(f"{section_name}.build_epochs must be greater than 0.")
	values = asdict(shared)
	for internal, public in aliases.items():
		values[public] = values.pop(internal)
	return SR2ModelConfig(
		**values, factor=factor, patience=patience, early_stopping=early_stopping
	)


def _load_warmup_model_config(
	root: Mapping[str, Any],
	section_name: str = "warmup",
	*,
	t: float,
	allow_unbounded_epochs: bool = False,
) -> WarmupModelConfig:
	"""Map public head-training fields to the shared internal warmup settings."""
	section = _require_mapping(root.get(section_name), section_name)
	aliases = {name: name.removeprefix("warmup_") for name in LORA_WARMUP_FIELDS}
	keys = {
		aliases.get(name, name) for name in WarmupModelConfig.__dataclass_fields__
	} - {"ab_swap", "t"}
	_reject_unknown_keys(section, keys, section_name)
	values = dict(section)
	for internal, public in aliases.items():
		if public in values:
			values[internal] = values.pop(public)
	return _load_warmup_fields(
		values,
		section_name,
		t=t,
		field_aliases=aliases,
		allow_unbounded_epochs=allow_unbounded_epochs,
	)


def _load_warmup_fields(
	section: Mapping[str, Any],
	section_name: str,
	*,
	t: float,
	field_aliases: Mapping[str, str] | None = None,
	allow_unbounded_epochs: bool = False,
) -> WarmupModelConfig:
	"""Validate the same head-warmup fields for standalone and adapter training."""

	def field(name: str) -> str:
		return f"{section_name}.{(field_aliases or {}).get(name, name)}"

	def positive_integer(name: str) -> int:
		return _require_positive_integer(section.get(name), field(name))

	def positive_float(name: str) -> float:
		value = _require_float(section.get(name), field(name))
		if value <= 0.0:
			raise ConfigurationError(f"{field(name)} must be greater than 0.")
		return value

	dropout = _require_float(section.get("dropout"), field("dropout"))
	if not 0.0 <= dropout < 1.0:
		raise ConfigurationError(f"{field('dropout')} must be in [0, 1).")
	weight_decay = _require_float(section.get("weight_decay"), field("weight_decay"))
	if weight_decay < 0.0:
		raise ConfigurationError(f"{field('weight_decay')} cannot be negative.")
	warmup_epochs = section.get("warmup_build_epochs")
	if warmup_epochs is not None or not allow_unbounded_epochs:
		warmup_epochs = _require_integer(warmup_epochs, field("warmup_build_epochs"))
	if warmup_epochs is not None and warmup_epochs < 0:
		raise ConfigurationError(f"{field('warmup_build_epochs')} cannot be negative.")
	warmup_learning_rate = _require_learning_rate(
		section.get("warmup_learning_rate"), field("warmup_learning_rate")
	)
	warmup_build_min_lr = _require_learning_rate(
		section.get("warmup_build_min_lr", warmup_learning_rate / 5.0),
		field("warmup_build_min_lr"),
	)
	if not 0.0 < warmup_build_min_lr <= warmup_learning_rate:
		raise ConfigurationError(
			f"{field('warmup_build_min_lr')} must be greater than 0 and at most "
			f"{field('warmup_learning_rate')}."
		)
	workers = _require_integer(
		section.get("dataloader_workers"), field("dataloader_workers")
	)
	if workers < 0:
		raise ConfigurationError(f"{field('dataloader_workers')} cannot be negative.")
	return WarmupModelConfig(
		model_name=_require_non_empty_string(
			section.get("model_name"), field("model_name")
		),
		max_length=positive_integer("max_length"),
		hidden_size=positive_integer("hidden_size"),
		dropout=dropout,
		weight_decay=weight_decay,
		warmup_build_epochs=warmup_epochs,
		extraction_budget=positive_integer("extraction_budget"),
		warmup_training_batch_size=positive_integer("warmup_training_batch_size"),
		warmup_learning_rate=warmup_learning_rate,
		warmup_build_min_lr=warmup_build_min_lr,
		t=t,
		max_grad_norm=positive_float("max_grad_norm"),
		random_state=_require_integer(
			section.get("random_state"), field("random_state")
		),
		dataloader_workers=workers,
		ab_swap="none",
		label_smoothing=_load_label_smoothing(section, section_name),
	)


def _load_lora_model_config(
	root: Mapping[str, Any],
	warmup: WarmupModelConfig | None,
	section_name: str = "SR2_Qwen3_4B_lora",
) -> LoRAModelConfig:
	section = _require_mapping(root.get(section_name), section_name)
	keys = set(LoRAModelConfig.__dataclass_fields__) - {
		"ab_swap",
		"t",
		"warmup_extraction_budget",
		"warmup_label_smoothing",
		*LORA_WARMUP_FIELDS,
	}
	_reject_unknown_keys(section, keys, section_name)
	if warmup is None:
		raise ConfigurationError(
			f"{section_name} requires a 'warmup' section with build_epochs, "
			"training_batch_size, learning_rate, and other head-warmup settings; "
			"set warmup.build_epochs to 0 to disable head warmup."
		)

	def field(name: str) -> str:
		return f"{section_name}.{name}"

	def positive_integer(name: str) -> int:
		return _require_positive_integer(section.get(name), field(name))

	def fraction(name: str) -> float:
		value = _require_float(section.get(name), field(name))
		if not 0.0 <= value < 1.0:
			raise ConfigurationError(f"{field(name)} must be in [0, 1).")
		return value

	shared = _load_warmup_fields(
		{**section, **{name: getattr(warmup, name) for name in LORA_WARMUP_FIELDS}},
		section_name,
		t=warmup.t,
	)
	min_lr_ratio = _require_float(
		section.get("min_lr_ratio", 0.125), field("min_lr_ratio")
	)
	if not 0.0 <= min_lr_ratio <= 1.0:
		raise ConfigurationError(f"{field('min_lr_ratio')} must be in [0, 1].")
	lr_decay_delay_epochs = _require_integer(
		section.get("lr_decay_delay_epochs", 0), field("lr_decay_delay_epochs")
	)
	if lr_decay_delay_epochs < 0:
		raise ConfigurationError(
			f"{field('lr_decay_delay_epochs')} cannot be negative."
		)
	checkpointing_threshold = _require_integer(
		section.get("gradient_checkpointing_threshold", 0),
		field("gradient_checkpointing_threshold"),
	)
	if checkpointing_threshold < 0:
		raise ConfigurationError(
			f"{field('gradient_checkpointing_threshold')} cannot be negative."
		)
	token_budget = _require_integer(
		section.get("gradient_checkpointing_budget", 0),
		field("gradient_checkpointing_budget"),
	)
	if token_budget < 0:
		raise ConfigurationError(
			f"{field('gradient_checkpointing_budget')} cannot be negative."
		)
	targets = section.get("lora_target_modules")
	if not isinstance(targets, list) or not targets:
		raise ConfigurationError(
			f"{field('lora_target_modules')} must be a non-empty list."
		)
	target_modules = tuple(
		_require_non_empty_string(value, field(f"lora_target_modules[{index}]"))
		for index, value in enumerate(targets)
	)
	if len(set(target_modules)) != len(target_modules):
		raise ConfigurationError(
			f"{field('lora_target_modules')} cannot contain duplicates."
		)

	return LoRAModelConfig(
		**asdict(shared),
		warmup_extraction_budget=warmup.extraction_budget,
		warmup_label_smoothing=warmup.label_smoothing,
		training_batch_size=positive_integer("training_batch_size"),
		head_inference_batch_size=positive_integer("head_inference_batch_size"),
		gradient_accumulation_steps=positive_integer("gradient_accumulation_steps"),
		epochs=positive_integer("epochs"),
		learning_rate=_require_learning_rate(
			section.get("learning_rate"), field("learning_rate")
		),
		min_lr_ratio=min_lr_ratio,
		lr_decay_delay_epochs=lr_decay_delay_epochs,
		lora_rank=positive_integer("lora_rank"),
		lora_alpha=positive_integer("lora_alpha"),
		lora_dropout=fraction("lora_dropout"),
		lora_target_modules=target_modules,
		gradient_checkpointing_threshold=checkpointing_threshold,
		gradient_checkpointing_budget=token_budget,
	)


def _load_model_config(root: Mapping[str, Any], section_name: str) -> ModelConfig:
	section = _require_mapping(root.get(section_name), section_name)
	allowed_keys = {
		"model_name",
		"max_length",
		"extraction_budget",
		"training_batch_size",
		"hidden_size",
		"dropout",
		"epochs",
		"learning_rate",
		"weight_decay",
		"random_state",
		"dataloader_workers",
		"A/B_swap",
		"label_smoothing",
	}
	_reject_unknown_keys(section, allowed_keys, section_name)

	def field(name: str) -> str:
		return f"{section_name}.{name}"

	dropout = _require_float(section.get("dropout"), field("dropout"))
	if not 0.0 <= dropout < 1.0:
		raise ConfigurationError(f"{field('dropout')} must be in [0, 1).")
	learning_rate = _require_learning_rate(
		section.get("learning_rate"), field("learning_rate")
	)
	weight_decay = _require_float(section.get("weight_decay"), field("weight_decay"))
	if weight_decay < 0.0:
		raise ConfigurationError(f"{field('weight_decay')} cannot be negative.")
	dataloader_workers = _require_integer(
		section.get("dataloader_workers"), field("dataloader_workers")
	)
	if dataloader_workers < 0:
		raise ConfigurationError(f"{field('dataloader_workers')} cannot be negative.")

	return ModelConfig(
		model_name=_require_non_empty_string(
			section.get("model_name"), field("model_name")
		),
		max_length=_require_positive_integer(
			section.get("max_length"), field("max_length")
		),
		extraction_budget=_require_positive_integer(
			section.get("extraction_budget"), field("extraction_budget")
		),
		training_batch_size=_require_positive_integer(
			section.get("training_batch_size"), field("training_batch_size")
		),
		hidden_size=_require_positive_integer(
			section.get("hidden_size"), field("hidden_size")
		),
		dropout=dropout,
		epochs=_require_positive_integer(section.get("epochs"), field("epochs")),
		learning_rate=learning_rate,
		weight_decay=weight_decay,
		random_state=_require_integer(
			section.get("random_state"), field("random_state")
		),
		dataloader_workers=dataloader_workers,
		ab_swap=_require_choice(
			section.get("A/B_swap", "aug"), field("A/B_swap"), {"aug", "inf"}
		),
		label_smoothing=_load_label_smoothing(section, section_name),
	)


def _load_label_smoothing(section: Mapping[str, Any], section_name: str) -> float:
	field_name = f"{section_name}.label_smoothing"
	value = _require_float(section.get("label_smoothing", 0.0), field_name)
	if not 0.0 <= value <= 1.0:
		raise ConfigurationError(f"{field_name} must be in [0, 1].")
	return value


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
	if not isinstance(value, Mapping):
		raise ConfigurationError(f"{field_name} must be a YAML mapping.")
	return value


def _require_non_empty_string(value: Any, field_name: str) -> str:
	if not isinstance(value, str) or not value.strip():
		raise ConfigurationError(f"{field_name} must be a non-empty string.")
	return value.strip()


def _require_cuda_device(value: Any, field_name: str) -> str:
	device = _require_non_empty_string(value, field_name)
	index = device.removeprefix("cuda:")
	if not device.startswith("cuda:") or not index.isascii() or not index.isdigit():
		raise ConfigurationError(
			f"{field_name} must identify one CUDA device, for example 'cuda:0'."
		)
	return f"cuda:{int(index)}"


def _require_integer(value: Any, field_name: str) -> int:
	if isinstance(value, bool) or not isinstance(value, int):
		raise ConfigurationError(f"{field_name} must be an integer.")
	return value


def _require_positive_integer(value: Any, field_name: str) -> int:
	integer = _require_integer(value, field_name)
	if integer <= 0:
		raise ConfigurationError(f"{field_name} must be greater than 0.")
	return integer


def _require_float(value: Any, field_name: str) -> float:
	if isinstance(value, bool) or not isinstance(value, (int, float)):
		raise ConfigurationError(f"{field_name} must be a number.")
	number = float(value)
	if not math.isfinite(number):
		raise ConfigurationError(f"{field_name} must be finite.")
	return number


def _require_learning_rate(value: Any, field_name: str) -> float:
	"""Resolve a positive rate from a number or a restricted power expression."""

	def evaluate(node: ast.AST) -> float:
		if isinstance(node, ast.Constant):
			return _require_float(node.value, field_name)
		if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
			operand = evaluate(node.operand)
			number = operand if isinstance(node.op, ast.UAdd) else -operand
		elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
			number = math.pow(evaluate(node.left), evaluate(node.right))
		else:
			raise ConfigurationError(
				f"{field_name} must contain only real numbers, unary +/-, "
				"parentheses, and **."
			)
		return _require_float(number, field_name)

	try:
		if isinstance(value, str):
			number = evaluate(ast.parse(value.strip(), mode="eval").body)
		else:
			number = _require_float(value, field_name)
	except (SyntaxError, ValueError, OverflowError, RecursionError) as error:
		raise ConfigurationError(
			f"{field_name} must be a finite real number or a valid power "
			"expression with finite real values."
		) from error
	if number <= 0.0:
		raise ConfigurationError(f"{field_name} must be greater than 0.")
	return number


def _require_boolean(value: Any, field_name: str) -> bool:
	if not isinstance(value, bool):
		raise ConfigurationError(f"{field_name} must be a boolean.")
	return value


def _require_choice(value: Any, field_name: str, choices: set[str]) -> str:
	choice = _require_non_empty_string(value, field_name).lower()
	if choice not in choices:
		allowed = ", ".join(sorted(choices))
		raise ConfigurationError(f"{field_name} must be one of: {allowed}.")
	return choice


def _resolve_path(base_dir: Path, configured_path: str) -> Path:
	path = Path(configured_path).expanduser()
	if not path.is_absolute():
		path = base_dir / path
	return path.resolve()


def _reject_unknown_keys(
	section: Mapping[str, Any], allowed_keys: set[str], section_name: str
) -> None:
	unknown_keys = sorted(set(section) - allowed_keys)
	if unknown_keys:
		keys = ", ".join(unknown_keys)
		raise ConfigurationError(f"Unknown key(s) in {section_name}: {keys}")

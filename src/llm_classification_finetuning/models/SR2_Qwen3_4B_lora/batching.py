"""Prepare reusable global LoRA batches over independently cached text encodings."""

from __future__ import annotations

import hashlib
import json
import pickle
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler
from transformers import AutoConfig

from ...config import AppConfig, LoRAModelConfig, WarmupModelConfig
from ...errors import ModelExecutionError
from ...model_storage import load_pretrained
from ..common import (
	CacheStorage,
	ConversationSerializer,
	LocalBackboneFingerprint,
	ModelData,
	ModelDataRepository,
	PairwiseTokenStore,
	TokenizationCache,
)
from ..profile import ModelProfile
from .data import (
	PairwiseBatch,
	PairwiseCollator,
	PairwiseTokenDataset,
)
from .profile import PROFILE
from .warmup_cache import WarmupCacheContext


@dataclass(frozen=True, slots=True)
class OptimizerGroupLayout:
	"""Merge a short tail into the last full update, retaining all training rows."""

	rows: int
	group_size: int

	def __post_init__(self) -> None:
		if self.rows <= 0 or self.group_size <= 0:
			raise ValueError("Optimizer groups require positive row and group sizes.")

	@property
	def update_count(self) -> int:
		return max(1, self.rows // self.group_size)

	@property
	def row_counts(self) -> tuple[int, ...]:
		full_groups = self.update_count - 1
		return (self.group_size,) * full_groups + (
			self.rows - full_groups * self.group_size,
		)


@dataclass(frozen=True, slots=True)
class TrainingBatchPlan:
	"""Cached packing groups containing independently padded micro-batches."""

	groups: tuple[tuple[tuple[int, ...], ...], ...]
	padded_tokens: int

	@property
	def batch_count(self) -> int:
		return sum(len(group) for group in self.groups)

	def validate(
		self, dataset: PairwiseTokenDataset, group_size: int, threshold: int
	) -> None:
		"""Reject missing, repeated, out-of-range, oversized, or misgrouped rows."""
		rows = len(dataset)
		if not rows or len(self.groups) != (rows + group_size - 1) // group_size:
			raise ValueError("Adapter batch plan has an invalid packing-group count.")
		seen = np.zeros(rows, dtype=np.bool_)
		padded_tokens = 0
		for group_index, group in enumerate(self.groups):
			if not group:
				raise ValueError("Adapter packing groups cannot be empty.")
			group_rows = 0
			for batch in group:
				if not batch:
					raise ValueError("Adapter micro-batches cannot be empty.")
				max_a = max_b = 0
				for index in batch:
					if (
						isinstance(index, bool)
						or not isinstance(index, int)
						or not 0 <= index < rows
						or seen[index]
					):
						raise ValueError(
							"Adapter batch plan has invalid or repeated rows."
						)
					seen[index] = True
					a, b = dataset.branch_lengths(index)
					max_a, max_b = max(max_a, a), max(max_b, b)
				cost = len(batch) * (max_a + max_b)
				if len(batch) > 1 and cost > threshold:
					raise ValueError("Adapter micro-batch exceeds the token threshold.")
				group_rows += len(batch)
				padded_tokens += cost
			if group_rows != min(group_size, rows - group_index * group_size):
				raise ValueError(
					"Adapter batch plan has an invalid packing-group size."
				)
		if (
			not bool(seen.all())
			or isinstance(self.padded_tokens, bool)
			or not isinstance(self.padded_tokens, int)
			or self.padded_tokens != padded_tokens
		):
			raise ValueError(
				"Adapter batch plan coverage or padded token count is invalid."
			)


class _TokenBudgetPacker:
	"""Choose optimal contiguous cuts or best-fit, retaining oversized singletons."""

	def __init__(
		self,
		lengths: list[tuple[int, int]],
		identities: list[tuple[int, bool]],
		budget: int,
	) -> None:
		self._lengths = lengths
		self._sort_keys = [
			(-a - b, *identity)
			for (a, b), identity in zip(lengths, identities, strict=True)
		]
		self._budget = budget

	def pack(
		self, indices: list[int], *, preserve_order: bool = False
	) -> tuple[tuple[int, ...], ...]:
		if len(indices) < 2:
			return tuple((index,) for index in indices)
		ordered = sorted(indices, key=self._sort_keys.__getitem__)
		eligible: list[int] = []
		oversized: list[tuple[int, ...]] = []
		max_a = max_b = 0
		for index in ordered:
			a, b = self._lengths[index]
			if a + b > self._budget:
				oversized.append((index,))
			else:
				eligible.append(index)
				max_a, max_b = max(max_a, a), max(max_b, b)
		if not eligible:
			return tuple(oversized)
		if len(eligible) * (max_a + max_b) <= self._budget:
			# This is also the exact best-fit result, including its row order.
			return (*oversized, tuple(eligible))

		# Oversized singletons add the same fixed count and cost to both candidates.
		best_fit, padded_tokens = self._best_fit(eligible)
		dp_order = eligible
		if preserve_order:
			dp_order = (
				[
					index
					for index in indices
					if sum(self._lengths[index]) <= self._budget
				]
				if oversized
				else indices
			)
		candidate = self._pack_contiguous(dp_order, (len(best_fit), padded_tokens))
		if candidate is None:
			candidate = tuple(tuple(batch) for batch in best_fit)
		return tuple(oversized) + candidate

	def _best_fit(self, ordered: list[int]) -> tuple[list[list[int]], int]:
		"""Pack descending rows, scanning only batches that can still grow."""
		batches: list[list[int]] = []
		open_batches: dict[int, tuple[int, int]] = {}
		padded_tokens = 0
		budget = self._budget
		lengths = self._lengths
		for index in ordered:
			a, b = lengths[index]
			best_batch = -1
			best_cost = -1
			# Dictionary order retains creation-order ties when maximizing cost.
			for batch_index, (max_a, max_b) in open_batches.items():
				cost = (len(batches[batch_index]) + 1) * (max(a, max_a) + max(b, max_b))
				if best_cost < cost <= budget:
					best_batch, best_cost = batch_index, cost
			if best_batch >= 0:
				batch = batches[best_batch]
				max_a, max_b = open_batches[best_batch]
				padded_tokens += best_cost - len(batch) * (max_a + max_b)
				batch.append(index)
				max_a, max_b = max(a, max_a), max(b, max_b)
			else:
				best_batch = len(batches)
				batch = [index]
				batches.append(batch)
				max_a, max_b = a, b
				padded_tokens += a + b
			# Adding rows cannot lower either maximum, so a closed batch stays closed.
			if (len(batch) + 1) * (max_a + max_b) <= budget:
				open_batches[best_batch] = max_a, max_b
			else:
				open_batches.pop(best_batch, None)
		return batches, padded_tokens

	def _pack_contiguous(
		self, indices: list[int], incumbent: tuple[int, int]
	) -> tuple[tuple[int, ...], ...] | None:
		"""Reconstruct the optimal feasible suffix cuts only if they beat best-fit."""
		lengths = [self._lengths[index] for index in indices]
		rows = len(indices)
		batch_counts = [0] * (rows + 1)
		padded_tokens = [0] * (rows + 1)
		next_cuts = [0] * rows
		budget = self._budget
		for start in range(rows - 1, -1, -1):
			# All supplied rows fit individually; enumerate the singleton cut first.
			max_a, max_b = lengths[start]
			best_count = 1 + batch_counts[start + 1]
			best_tokens = max_a + max_b + padded_tokens[start + 1]
			best_cut = start + 1
			for end in range(start + 1, rows):
				a, b = lengths[end]
				max_a, max_b = max(max_a, a), max(max_b, b)
				cost = (end - start + 1) * (max_a + max_b)
				if cost > budget:
					break
				count = 1 + batch_counts[end + 1]
				tokens = cost + padded_tokens[end + 1]
				if count < best_count or (count == best_count and tokens < best_tokens):
					best_count, best_tokens, best_cut = count, tokens, end + 1
			batch_counts[start] = best_count
			padded_tokens[start] = best_tokens
			next_cuts[start] = best_cut
		if (batch_counts[0], padded_tokens[0]) >= incumbent:
			return None
		batches: list[tuple[int, ...]] = []
		start = 0
		while start < rows:
			stop = next_cuts[start]
			batches.append(tuple(indices[start:stop]))
			start = stop
		return tuple(batches)


class _GlobalBatchPlanner:
	"""Compare three stable global sorts with contiguous DP and best-fit candidates."""

	VERSION = 3

	def __init__(
		self,
		dataset: PairwiseTokenDataset,
		reference: pd.DataFrame,
		group_size: int,
		threshold: int,
	) -> None:
		self._lengths = [dataset.branch_lengths(index) for index in range(len(dataset))]
		self._identities = [
			(int(row.id), bool(row.is_swapped))
			for row in reference.itertuples(index=False)
		]
		self._group_size = group_size
		self._packer = _TokenBudgetPacker(self._lengths, self._identities, threshold)

	def build(self) -> TrainingBatchPlan:
		best: TrainingBatchPlan | None = None
		for order in range(3):
			indices = sorted(
				range(len(self._lengths)),
				key=lambda index: self._sort_key(index, order),
			)
			groups = tuple(
				self._packer.pack(
					indices[start : start + self._group_size], preserve_order=True
				)
				for start in range(0, len(indices), self._group_size)
			)
			candidate = TrainingBatchPlan(
				groups,
				sum(
					len(batch)
					* sum(
						max(self._lengths[index][branch] for index in batch)
						for branch in (0, 1)
					)
					for group in groups
					for batch in group
				),
			)
			if best is None or (candidate.batch_count, candidate.padded_tokens) < (
				best.batch_count,
				best.padded_tokens,
			):
				best = candidate
		if best is None:
			raise ModelExecutionError("Cannot plan empty adapter training data.")
		return best

	def _sort_key(self, index: int, order: int) -> tuple[int, ...]:
		a, b = self._lengths[index]
		length_key = (a, b) if order == 0 else (b, a) if order == 1 else (a + b, a, b)
		return (*length_key, *self._identities[index])


class _TrainingBatchSampler(Sampler[list[int]]):
	"""Form final optimizer groups before repacking checkpointed singletons."""

	def __init__(
		self,
		plan: TrainingBatchPlan | None,
		dataset: PairwiseTokenDataset,
		reference: pd.DataFrame,
		config: LoRAModelConfig,
	) -> None:
		self._plan = plan
		self._layout = OptimizerGroupLayout(
			len(dataset),
			config.training_batch_size * config.gradient_accumulation_steps,
		)
		self._batch_size = config.training_batch_size
		self._threshold = config.gradient_checkpointing_threshold
		self._lengths = (
			[dataset.branch_lengths(index) for index in range(len(dataset))]
			if config.gradient_checkpointing_budget > 0
			else []
		)
		self._packer = (
			_TokenBudgetPacker(
				self._lengths,
				[
					(int(row.id), bool(row.is_swapped))
					for row in reference.itertuples(index=False)
				],
				config.gradient_checkpointing_budget,
			)
			if config.gradient_checkpointing_budget > 0
			else None
		)
		self._seed = config.random_state
		self._epoch = 0
		self._batches: tuple[tuple[int, ...], ...] | None = None

	def set_epoch(self, epoch: int) -> None:
		if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
			raise ValueError("The joint-training epoch must be a nonnegative integer.")
		self._epoch = epoch
		self._batches = None

	@property
	def group_row_counts(self) -> tuple[int, ...]:
		return self._layout.row_counts

	def _groups(
		self, generator: torch.Generator
	) -> Iterator[tuple[tuple[int, ...], ...]]:
		if self._plan is None:
			indices = torch.randperm(self._layout.rows, generator=generator).tolist()
			start = 0
			for rows in self._layout.row_counts:
				group = indices[start : start + rows]
				yield tuple(
					tuple(group[offset : offset + self._batch_size])
					for offset in range(0, rows, self._batch_size)
				)
				start += rows
			return
		order = torch.randperm(self._layout.update_count, generator=generator).tolist()
		for position, index in enumerate(order):
			group = self._plan.groups[index]
			if position == len(order) - 1 and len(self._plan.groups) > len(order):
				# Finalize step membership before merging any checkpointed singletons.
				group += self._plan.groups[-1]
			yield group

	def _repack_checkpointing(
		self, group: tuple[tuple[int, ...], ...]
	) -> tuple[tuple[int, ...], ...]:
		if self._packer is None:
			return group
		singletons = [
			batch[0]
			for batch in group
			if len(batch) == 1
			and (self._threshold == 0 or sum(self._lengths[batch[0]]) > self._threshold)
		]
		if len(singletons) < 2:
			return group
		selected = set(singletons)
		retained = tuple(
			batch for batch in group if len(batch) != 1 or batch[0] not in selected
		)
		return retained + self._packer.pack(singletons)

	def _epoch_batches(self) -> tuple[tuple[int, ...], ...]:
		if self._batches is None:
			generator = torch.Generator().manual_seed(self._seed + self._epoch)
			groups: list[tuple[tuple[int, ...], ...]] = []
			for group in self._groups(generator):
				group = self._repack_checkpointing(group)
				if self._plan is not None:
					group = tuple(
						group[index]
						for index in torch.randperm(
							len(group), generator=generator
						).tolist()
					)
				groups.append(group)
			self._batches = tuple(batch for group in groups for batch in group)
		return self._batches

	def __iter__(self) -> Iterator[list[int]]:
		for batch in self._epoch_batches():
			yield list(batch)

	def __len__(self) -> int:
		return len(self._epoch_batches())


@dataclass(frozen=True, slots=True)
class PreparedTrainingSplit:
	"""One selected training reference, shared tokens, and a ready-to-use loader."""

	reference: pd.DataFrame
	tokens: PairwiseTokenStore
	loader: DataLoader[PairwiseBatch]
	plan: TrainingBatchPlan | None
	_sampler: _TrainingBatchSampler | None = field(repr=False)
	warmup_context: WarmupCacheContext | None = None

	def set_epoch(self, epoch: int) -> None:
		"""Set the joint epoch; unmodified fixed batching keeps its original RNG stream."""
		if self._sampler is not None:
			self._sampler.set_epoch(epoch)

	@property
	def optimizer_group_rows(self) -> tuple[int, ...] | None:
		"""Report effective update sizes, with any merged group last."""
		return None if self._sampler is None else self._sampler.group_row_counts

	def epoch_order(
		self,
		epoch: int,
		layout: OptimizerGroupLayout,
		generator_state: torch.Tensor | None,
	) -> dict[str, Any]:
		"""Materialize the loader's exact index stream without fetching examples."""
		self.set_epoch(epoch)
		generator = self.loader.generator
		if generator_state is not None:
			generator.set_state(generator_state)
		# DataLoader draws its worker base seed on iterator construction. Persistent
		# workers reuse the iterator after epoch zero. RandomSampler shares this RNG.
		if epoch == 0 or not self.loader.persistent_workers:
			torch.empty((), dtype=torch.int64).random_(generator=generator)
		batches = iter(self.loader.batch_sampler)
		groups = []
		for expected in layout.row_counts:
			group = []
			rows = 0
			while rows < expected:
				batch = tuple(next(batches))
				if not batch:
					raise ModelExecutionError("Empty micro-batch in joint epoch order.")
				group.append(batch)
				rows += len(batch)
			if rows != expected:
				raise ModelExecutionError("A micro-batch crossed its optimizer group.")
			groups.append(tuple(group))
		if next(batches, None) is not None:
			raise ModelExecutionError("Joint epoch order exceeds the training set.")
		return {"groups": groups, "generator": generator.get_state()}

	def remaining_loader(self, groups: list, cursor: int) -> DataLoader:
		"""Prefetch only uncommitted groups using a private worker generator."""
		return DataLoader(
			self.loader.dataset,
			batch_sampler=[batch for group in groups[cursor:] for batch in group],
			collate_fn=self.loader.collate_fn,
			num_workers=self.loader.num_workers,
			pin_memory=self.loader.pin_memory,
			generator=torch.Generator().manual_seed(0),
		)


class _BatchCache:
	"""Read optional cache entries and atomically publish complete CPU payloads."""

	def __init__(self, root: Path, model_label: str = "LoRA") -> None:
		self.root = root
		self._model_label = model_label

	@staticmethod
	def key(metadata: dict[str, Any]) -> str:
		return hashlib.sha256(
			json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
		).hexdigest()

	def path(self, kind: str, metadata: dict[str, Any]) -> Path:
		return self.root / kind / f"{self.key(metadata)}.pt"

	def load(self, kind: str, metadata: dict[str, Any]) -> dict[str, Any] | None:
		path = self.path(kind, metadata)
		storage = CacheStorage(path)
		if not storage.exists():
			return None
		try:
			with storage.open("r") as session:
				payload = torch.load(
					session.path, map_location="cpu", weights_only=True
				)
			if isinstance(payload, dict) and payload.get("metadata") == metadata:
				return payload
		except (
			OSError,
			ValueError,
			TypeError,
			RuntimeError,
			EOFError,
			pickle.UnpicklingError,
			KeyError,
			IndexError,
			OverflowError,
		):
			# Optional cache files may be absent, stale, truncated, or invalid archives.
			return None
		return None

	def save(self, kind: str, metadata: dict[str, Any], values: dict[str, Any]) -> None:
		path = self.path(kind, metadata)
		try:
			with CacheStorage(path).open("w") as session:
				torch.save({"metadata": metadata, **values}, session.path)
		except Exception as error:
			raise ModelExecutionError(
				f"Could not write {self._model_label} batch cache {path}: {error}"
			) from error


class LoRATrainingBatchRepository:
	"""Prepare holdout/build loaders without model weights or CUDA setup."""

	PLAN_SCHEMA_VERSION = 4
	PACKING_VERSION = _GlobalBatchPlanner.VERSION

	def __init__(
		self,
		*,
		config: WarmupModelConfig,
		data: ModelData,
		serializer_version: str,
		base_revision: str | None,
		cache: _BatchCache,
		token_cache: TokenizationCache,
		refresh_cache: bool,
		model_key: str = "SR2_Qwen3_4B_lora",
		model_label: str = "LoRA",
		backbone_hidden_size: int | None = None,
		local_weights_sha256: str | None = None,
		defer_tokens: bool = False,
		warmup_only: bool = False,
		allow_full_data: bool = False,
	) -> None:
		if not warmup_only and not isinstance(config, LoRAModelConfig):
			raise TypeError("Joint training batches require a LoRAModelConfig.")
		self._config = config
		self._warmup_only = warmup_only
		self._allow_full_data = allow_full_data
		self._model_label = model_label
		self.data = data
		self.serializer_version = serializer_version
		self.base_revision = base_revision
		self._backbone_hidden_size = backbone_hidden_size
		self._local_weights_sha256 = local_weights_sha256
		self._warmup_ids: pd.DataFrame | None = None
		if (
			warmup_only or config.warmup_build_epochs
		) and backbone_hidden_size is not None:
			self._warmup_ids = data.reference.loc[
				~data.reference["is_swapped"], ["id", "split", "label"]
			].sort_values("id")
		self._cache = cache
		self.token_cache = token_cache
		self._refresh_cache = refresh_cache
		self._plans: dict[str, dict[str, Any]] = {}
		self._model_key = model_key
		if not defer_tokens:
			# Public CPU preparation populates the cache before returning.
			_ = self.tokens

	@cached_property
	def tokens(self) -> PairwiseTokenStore:
		return PairwiseTokenStore(
			self.data.canonical_texts,
			self.token_cache,
			revision=self.base_revision,
			max_length=self._config.max_length,
			refresh_cache=self._refresh_cache,
			max_length_field=f"{self._model_key}.max_length",
		)

	@classmethod
	def from_config(
		cls,
		config: AppConfig,
		refresh_cache: bool = False,
		*,
		profile: ModelProfile | None = None,
		warmup_only: bool = False,
		head_only_config: WarmupModelConfig | None = None,
		include_build_supplement: bool = False,
		defer_joint_tokens: bool = False,
	) -> LoRATrainingBatchRepository:
		"""Load data and canonical tokens once, preparing split plans on demand."""
		profile = profile or PROFILE
		if head_only_config is not None and not warmup_only:
			raise ValueError(
				"An explicit head-only configuration requires warmup_only=True."
			)
		if include_build_supplement and warmup_only and head_only_config is None:
			raise ValueError("Standalone warmup cannot include build supplements.")
		model_key = (
			"warmup" if warmup_only and head_only_config is None else profile.config_key
		)
		model_label = (
			profile.selector
			if head_only_config is not None
			else "Warmup"
			if warmup_only
			else ("QLoRA" if profile.quantize_training else "LoRA")
		)
		model = (
			head_only_config
			if head_only_config is not None
			else profile.resolve_config(config)
			if not warmup_only
			else getattr(config, model_key, None)
		)
		if model is None:
			raise ModelExecutionError(
				f"{model_label} batch preparation requires {model_key} configuration."
			)
		expected_type = WarmupModelConfig if warmup_only else LoRAModelConfig
		if not isinstance(model, expected_type):
			raise TypeError(f"{model_key} must be a {expected_type.__name__}.")
		if profile.ab_swap_override is not None:
			model = replace(model, ab_swap=profile.ab_swap_override)
		try:
			base_config = load_pretrained(AutoConfig.from_pretrained, model.model_name)
			revision = getattr(base_config, "_commit_hash", None)
			if revision is None and not Path(model.model_name).is_dir():
				raise ModelExecutionError(
					f"Could not resolve a fixed Hub revision for {model_label} token caching."
				)
			token_cache = TokenizationCache.from_pretrained(
				config.cache_dir / "token_cache", model.model_name, revision=revision
			)
			repository = ModelDataRepository(
				config.data.processed_path,
				serializer=ConversationSerializer(token_cache.tokenizer),
				validation_fraction=config.validation.validation_fraction,
				build_supplement_path=config.data.build_supplement_path,
				train_supplement_path=config.data.train_supplement_path,
				external_rank_path=config.data.external_rank_path,
				token_cache=token_cache,
			)
			data = repository.load(
				include_build_supplement=include_build_supplement,
				joint_rank_path=config.data.joint_validation_rank_path
				if not warmup_only and not include_build_supplement
				else None,
				epochs=model.epochs if isinstance(model, LoRAModelConfig) else 1,
			)
			return cls(
				config=model,
				data=data,
				serializer_version=repository.serializer_version,
				base_revision=revision,
				defer_tokens=defer_joint_tokens and data.has_external_training,
				backbone_hidden_size=int(base_config.hidden_size),
				local_weights_sha256=(
					LocalBackboneFingerprint.compute(Path(model.model_name))
					if (
						warmup_only
						or model.warmup_build_epochs
						or data.has_external_training
					)
					and Path(model.model_name).is_dir()
					else None
				),
				cache=_BatchCache(
					config.cache_dir / "adapter_batches",
					model_label,
				),
				token_cache=token_cache,
				refresh_cache=refresh_cache,
				model_key=model_key,
				model_label=model_label,
				warmup_only=warmup_only,
				allow_full_data=head_only_config is not None,
			)
		except ModelExecutionError:
			raise
		except Exception as error:
			raise ModelExecutionError(
				f"Could not prepare {model_label} training batches: {error}"
			) from error

	def _load_plan(
		self, reference: pd.DataFrame, dataset: PairwiseTokenDataset, *, full_data: bool
	) -> TrainingBatchPlan:
		config = self._config
		group_size = config.training_batch_size * config.gradient_accumulation_steps
		identities = [
			(int(row.id), bool(row.is_swapped))
			for row in reference.itertuples(index=False)
		]
		positions = {identity: index for index, identity in enumerate(identities)}
		row_data = np.ascontiguousarray(
			np.array(
				sorted(
					(*identity, *dataset.branch_lengths(index))
					for index, identity in enumerate(identities)
				),
				dtype="<i8",
			)
		)
		metadata = {
			"schema_version": self.PLAN_SCHEMA_VERSION,
			"algorithm_version": _GlobalBatchPlanner.VERSION,
			"rows_sha256": hashlib.sha256(memoryview(row_data)).hexdigest(),
			"threshold": config.gradient_checkpointing_threshold,
			"group_size": group_size,
		}
		if self.data.supplement_fingerprint is not None:
			metadata["training_supplement_sha256"] = self.data.supplement_fingerprint
		key = self._cache.key(metadata)
		payload = self._plans.get(key)
		if payload is None and not self._refresh_cache:
			payload = self._cache.load("plans", metadata)
		plan: TrainingBatchPlan | None = None
		if payload is not None:
			try:
				plan = TrainingBatchPlan(
					tuple(
						tuple(
							tuple(positions[tuple(identity)] for identity in batch)
							for batch in group
						)
						for group in payload["groups"]
					),
					payload["padded_tokens"],
				)
				plan.validate(
					dataset, group_size, config.gradient_checkpointing_threshold
				)
			except KeyError, TypeError, ValueError, OverflowError:
				plan = None
		if plan is None:
			plan = _GlobalBatchPlanner(
				dataset, reference, group_size, config.gradient_checkpointing_threshold
			).build()
			plan.validate(dataset, group_size, config.gradient_checkpointing_threshold)
			payload = {
				"groups": tuple(
					tuple(
						tuple(identities[index] for index in batch) for batch in group
					)
					for group in plan.groups
				),
				"padded_tokens": plan.padded_tokens,
			}
			self._cache.save("plans", metadata, payload)
			status = "Created"
		else:
			status = "Reused"
		self._plans[key] = payload
		updates = OptimizerGroupLayout(len(reference), group_size).update_count
		print(
			f"{status} {self._model_label} batch plan ({'build' if full_data else 'holdout'}): "
			f"{len(reference):,} rows, {updates:,} updates, {plan.batch_count:,} base micro-batches; "
			f"{self._cache.path('plans', metadata)}",
			flush=True,
		)
		return plan

	def warmup_context(self, *, full_data: bool = False) -> WarmupCacheContext | None:
		"""Identify actual training IDs and labels, excluding validation-only changes."""
		if (
			self._warmup_ids is None
			or self._backbone_hidden_size is None
			or (self.base_revision is None and self._local_weights_sha256 is None)
		):
			return None
		training = self._warmup_ids
		if not full_data:
			training = training.loc[training["split"].eq("train")]
		return WarmupCacheContext(
			training_ids_sha256=self.training_ids_key(training["id"]),
			training_labels_sha256=self._labels_key(training),
			serializer_version=self.serializer_version,
			base_revision=self.base_revision,
			local_weights_sha256=self._local_weights_sha256,
			backbone_hidden_size=self._backbone_hidden_size,
			tokenizer_key=self.token_cache.tokenizer_key,
			training_supplement_sha256=self.data.supplement_fingerprint,
		)

	@property
	def backbone_identity(self) -> str:
		identity = self.base_revision or self._local_weights_sha256
		if not identity:
			raise ModelExecutionError(
				"Cannot identify the backbone for joint training."
			)
		return identity

	@staticmethod
	def training_ids_key(ids: pd.Series) -> str:
		"""Hash an already sorted original-ID set in a stable binary representation."""
		values = np.ascontiguousarray(ids.to_numpy(dtype="<i8"))
		return hashlib.sha256(memoryview(values)).hexdigest()

	@staticmethod
	def _labels_key(training: pd.DataFrame) -> str:
		"""Hash sorted original (ID, label) pairs as contiguous little-endian int64."""
		values = np.ascontiguousarray(
			training.loc[:, ["id", "label"]].to_numpy(dtype="<i8")
		)
		return hashlib.sha256(memoryview(values)).hexdigest()

	def get_training(
		self, *, full_data: bool = False, stage: pd.DataFrame | None = None
	) -> PreparedTrainingSplit:
		"""Select holdout-training or full-data orientations and their cached batches."""
		if self._warmup_only and full_data and not self._allow_full_data:
			raise ModelExecutionError(
				"Standalone warmup only supports the train partition."
			)
		reference = self.data.reference if stage is None else stage
		if not full_data:
			reference = reference.loc[reference["split"].eq("train")]
		if self._config.ab_swap in {"inf", "none"}:
			reference = reference.loc[~reference["is_swapped"]]
		reference = reference.reset_index(drop=True).copy()
		if reference.empty or reference.duplicated(["id", "is_swapped"]).any():
			raise ModelExecutionError(
				f"{self._model_label} training must contain unique, nonempty oriented rows."
			)
		dataset = PairwiseTokenDataset(reference, self.tokens)
		seed = self._config.random_state
		options = {
			"collate_fn": PairwiseCollator(self.tokens.pad_token_id),
			"num_workers": self._config.dataloader_workers,
			"pin_memory": True,
			"persistent_workers": self._config.dataloader_workers > 0,
			"generator": torch.Generator().manual_seed(seed),
		}
		plan = None
		sampler = None
		if not self._warmup_only:
			if self._config.gradient_checkpointing_threshold > 0:
				plan = self._load_plan(reference, dataset, full_data=full_data)
			if plan is not None or self._config.gradient_checkpointing_budget > 0:
				sampler = _TrainingBatchSampler(plan, dataset, reference, self._config)
		if sampler is not None:
			loader = DataLoader(dataset, batch_sampler=sampler, **options)
		elif self._warmup_only:
			loader = DataLoader(
				dataset,
				batch_size=self._config.warmup_training_batch_size,
				shuffle=True,
				**options,
			)
		else:
			loader = DataLoader(
				dataset,
				batch_size=self._config.training_batch_size,
				shuffle=True,
				**options,
			)
		return PreparedTrainingSplit(
			reference,
			self.tokens,
			loader,
			plan,
			sampler,
			self.warmup_context(full_data=full_data),
		)

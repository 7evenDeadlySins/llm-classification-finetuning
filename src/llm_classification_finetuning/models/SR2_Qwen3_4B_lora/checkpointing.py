"""Choose a decoder prefix from measured joint forward/backward allocation peaks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from ..common import GPUMemoryMonitor


@dataclass(frozen=True, slots=True)
class _MemorySample:
	tokens: int
	ordinary_bytes_per_token_layer: float
	boundary_bytes_per_token_layer: float
	temporary_bytes_per_long_token: float
	nonoverlapping_bytes: int
	variable_peak_bytes: int

	def variable_threshold_peak(self, threshold: int) -> float:
		"""Scale the token-dependent part of the observed reference peak."""
		return self.variable_peak_bytes * threshold / self.tokens


class LayerCheckpointPolicy:
	"""Calibrate against ordinary batches closest to the no-checkpoint threshold."""

	def __init__(self, threshold: int, layers: int) -> None:
		self.threshold = threshold
		self.layers = layers
		# The first backward creates gradients. Subsequent backwards accumulate into them.
		self._ordinary: dict[bool, _MemorySample] = {}
		self._checkpointed: dict[bool, _MemorySample] = {}
		self._batches = 0

	def initial_count(self, tokens: int) -> int:
		if tokens <= self.threshold:
			return 0
		return (self.layers * (tokens - self.threshold) + tokens - 1) // tokens

	def count(self, tokens: int, longest: int, accumulating: bool) -> int:
		if tokens <= self.threshold or self.threshold == 0:
			return self.initial_count(tokens)
		reference = self._ordinary.get(accumulating)
		sample = self._checkpointed.get(accumulating)
		if reference is None or sample is None:
			return self.initial_count(tokens)
		# Both alternatives share the current baseline and persistent growth.
		# A cold reference may have created CUDA workspaces that are already live.
		budget = reference.variable_threshold_peak(self.threshold)
		overhead = (
			longest * sample.temporary_bytes_per_long_token
			- sample.nonoverlapping_bytes
		)
		# A partial-prefix observation measures ordinary layers at oversized shapes
		# too. A full-prefix sample has only the ordinary reference to draw on.
		ordinary = (
			sample.ordinary_bytes_per_token_layer
			or reference.ordinary_bytes_per_token_layer
		)
		for k in range(1, self.layers):
			retained = tokens * (
				(self.layers - k) * ordinary + k * sample.boundary_bytes_per_token_layer
			)
			if retained + overhead <= budget:
				return k
		return self.layers

	def should_sample(self, k: int, accumulating: bool) -> bool:
		self._batches += 1
		samples = self._checkpointed if k else self._ordinary
		return self.threshold > 0 and (
			accumulating not in samples or self._batches % 64 == 0
		)

	@contextmanager
	def sample(
		self,
		backbone: nn.Module,
		device: torch.device,
		monitor: GPUMemoryMonitor | None,
		*,
		tokens: int,
		longest: int,
		k: int,
		accumulating: bool,
	) -> Iterator[ExitStack]:
		"""Measure both branch forwards and the caller's backward, excluding AdamW."""
		if monitor is None:
			torch.cuda.synchronize(device)
			torch.cuda.reset_peak_memory_stats(device)
		else:
			monitor.begin_peak_interval()
		start = torch.cuda.memory_allocated(device)
		start_time = perf_counter()
		# Measure live allocation at the entrance, prefix split, and exit of the
		# decoder stack, before final RMSNorm. Both A and B visit these in order.
		readings: list[int] = []

		def record(_module, _inputs) -> None:
			readings.append(torch.cuda.memory_allocated(device))

		boundaries = [backbone.layers[0]]
		if 0 < k < self.layers:
			boundaries.append(backbone.layers[k])
		boundaries.append(backbone.norm)
		with ExitStack() as hooks:
			for layer in boundaries:
				hooks.callback(layer.register_forward_pre_hook(record).remove)
			# The caller closes the hook scope after encoding, before recomputation.
			yield hooks

		torch.cuda.synchronize(device)
		duration = perf_counter() - start_time
		peak = torch.cuda.max_memory_allocated(device)
		fixed = max(0, torch.cuda.memory_allocated(device) - start)
		ordinary = boundary = 0
		width = len(boundaries)
		if len(readings) != 2 * width:
			raise RuntimeError(
				"Expected one decoder prefix measurement per A/B branch."
			)
		for offset in (0, width):
			first, *split, last = readings[offset : offset + width]
			middle = split[0] if split else (last if k else first)
			boundary += middle - first
			ordinary += last - middle
		ordinary = max(0, ordinary)
		boundary = max(0, boundary)
		growth = peak - start
		# Some gradient buffers are created only after saved activations are
		# released. Anchor the prediction to the measured peak in that case.
		residual = growth - ordinary - boundary - fixed
		sample = _MemorySample(
			tokens=tokens,
			ordinary_bytes_per_token_layer=ordinary / (tokens * (self.layers - k))
			if k < self.layers
			else 0.0,
			boundary_bytes_per_token_layer=boundary / (tokens * k) if k else 0.0,
			temporary_bytes_per_long_token=max(0, residual) / longest,
			nonoverlapping_bytes=min(fixed, max(0, -residual)),
			variable_peak_bytes=growth - fixed,
		)
		if k:
			self._checkpointed[accumulating] = sample
		elif (
			accumulating not in self._ordinary
			or tokens >= self._ordinary[accumulating].tokens
		):
			self._ordinary[accumulating] = sample
		reference = self._ordinary.get(accumulating)
		target = (
			round(start + fixed + reference.variable_threshold_peak(self.threshold))
			if reference
			else None
		)
		print(
			f"Joint checkpoint sample: P={tokens} longest={longest} k0={self.initial_count(tokens)} "
			f"k={k}/{self.layers} accumulating={accumulating} peak_allocated_bytes={peak} "
			f"target_allocated_bytes={target} forward_backward_seconds={duration:.4f}",
			flush=True,
		)

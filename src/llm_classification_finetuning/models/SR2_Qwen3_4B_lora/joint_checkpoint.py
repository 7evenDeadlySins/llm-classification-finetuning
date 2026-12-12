"""Commit resumable joint optimizer updates, epoch history and output receipts."""

from __future__ import annotations

import json
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch

from ...errors import ModelExecutionError
from ...run_session import RunSession, file_digest, fingerprint, write_json
from ..common.cache_storage import CacheStorage
from ..common.hardware import GPUMemoryMonitor
from .warmup_cache import capture_rng


def _cpu_snapshot(value):
	"""Detach training tensors, including optimizer moments already on the CPU."""
	if isinstance(value, torch.Tensor):
		return value.detach().to(device="cpu", copy=True)
	if isinstance(value, dict):
		result = copy(value)
		for key, item in value.items():
			result[key] = _cpu_snapshot(item)
		return result
	if isinstance(value, list):
		return [_cpu_snapshot(item) for item in value]
	if isinstance(value, tuple):
		return tuple(_cpu_snapshot(item) for item in value)
	return deepcopy(value)


class JointCheckpoint:
	"""The atomically replaced manifest is the sole commit point for all blobs."""

	def __init__(self, root: Path, identity: dict, monitor: GPUMemoryMonitor | None):
		self.identity = json.loads(json.dumps(identity))
		self.key = fingerprint(self.identity)
		self.root = root / f"{identity['model']}_joint" / identity["mode"] / self.key
		self.path = self.root / "manifest.json"
		self.monitor = monitor
		self.state: dict = {}
		self.worked = False
		self._writer: ThreadPoolExecutor | None = None
		self._pending: deque[tuple[Future[dict], dict]] = deque()

	@contextmanager
	def open(self, session: RunSession, started: float):
		with CacheStorage.writer_lock(self.root / "writer.lock"):
			self.state = (
				json.loads(self.path.read_text("utf-8"))
				if self.path.exists()
				else {
					"checkpoint_id": self.key,
					"identity": self.identity,
					"origin_run_id": session.run_id,
					"sessions": [],
					"epochs": [],
					"phase": "warmup",
					"epoch": 0,
					"update": 0,
					"outputs": {},
				}
			)
			if (
				self.state["identity"] != self.identity
				or self.state["checkpoint_id"] != self.key
			):
				raise ModelExecutionError(f"Incompatible joint checkpoint: {self.path}")
			self.started = started
			self.session = {
				"run_id": session.run_id,
				"log_path": str(session.log_path),
				"started_at": datetime.now(UTC).isoformat(),
				"actions": [],
				"update_range": None,
				"epoch_range": None,
			}
			self.state["sessions"].append(self.session)
			self.commit()
			print(
				f"Joint checkpoint {self.key} at {self.path} origin_run_id={self.state['origin_run_id']} run_id={session.run_id} phase={self.phase} epoch={self.state['epoch']} update={self.state['update']}",
				flush=True,
			)
			if not self.root.resolve().is_relative_to(
				Path("/content/drive").absolute()
			):
				yield self
				return
			with ThreadPoolExecutor(
				max_workers=1, thread_name_prefix="joint-checkpoint"
			) as writer:
				self._writer = writer
				try:
					yield self
				finally:
					try:
						self._flush_updates()
					finally:
						self._writer = None
						self._pending.clear()

	@property
	def phase(self) -> str:
		return self.state["phase"]

	def action(self, name: str, epoch: int | None = None) -> None:
		if name not in self.session["actions"]:
			self.session["actions"].append(name)
		if epoch is not None:
			span = self.session["epoch_range"]
			self.session["epoch_range"] = [span[0] if span else epoch, epoch]

	def commit(self) -> None:
		self._flush_updates()
		self._record_commit_metadata()
		write_json(self.path, self.state)

	def _record_commit_metadata(self) -> None:
		self.session["elapsed_seconds"] = perf_counter() - self.started
		self.session["last_commit_at"] = datetime.now(UTC).isoformat()
		if self.monitor and self.monitor.started:
			global_peak = self.monitor.snapshot(synchronize=False)
			peaks = self.state.setdefault("gpu_peaks", {})
			for stage, peak in {
				"global": global_peak,
				**self.monitor.stage_peaks(),
			}.items():
				values = asdict(peak)
				for field in ("peak_allocated_bytes", "peak_reserved_bytes"):
					values[field] = max(
						values[field], peaks.get(stage, {}).get(field, 0)
					)
				peaks[stage] = values

	def _finish_oldest_update(self) -> None:
		future, ref = self._pending[0]
		ref.update(future.result())
		self._pending.popleft()

	def _flush_updates(self) -> None:
		while self._pending:
			self._finish_oldest_update()

	def _publish_update(
		self, previous: Future[dict] | None, payload: dict, manifest: dict
	) -> dict:
		# A failed predecessor must also prevent queued writes to its rolling slot.
		if previous is not None:
			previous.result()
		ref = manifest["weights"]
		ref.update(self.save_blob(ref["file"], payload))
		write_json(self.path, manifest)
		return ref

	def save_blob(self, name: str, payload: dict) -> dict:
		with CacheStorage(self.root / name).open("w") as blob:
			torch.save(payload, blob.path)
			# Check the archive and tensor metadata before exposing its name.
			torch.load(blob.path, map_location="cpu", weights_only=True, mmap=True)
			digest = file_digest(blob.path)
		return {"file": name, "sha256": digest}

	def load_blob(self, ref: dict) -> dict:
		self._flush_updates()
		with CacheStorage(self.root / ref["file"]).open("r") as blob:
			if file_digest(blob.path) != ref["sha256"]:
				raise ModelExecutionError(
					f"Joint checkpoint checksum mismatch: {ref['file']}"
				)
			return torch.load(blob.path, map_location="cpu", weights_only=True)

	def save_update(
		self,
		model,
		optimizer,
		scaler,
		step: int,
		*,
		epoch: int,
		update: int,
		rows: int,
		loss_sum: float,
		last_loss: float,
		elapsed: float,
		final: bool,
	) -> None:
		while self._pending and (len(self._pending) >= 2 or self._pending[0][0].done()):
			self._finish_oldest_update()
		previous = self.state.get("weights", {})
		name = f"epoch-{epoch:04d}-end.pt" if final else f"rolling-{update % 2}.pt"
		# On a new epoch its first rolling slot may match the last startup slot.
		if not final and name == previous.get("file"):
			name = "rolling-1.pt" if name == "rolling-0.pt" else "rolling-0.pt"
		ref = {"file": name}
		payload = {
			"adapter": {
				n: p.detach()
				for n, p in model.backbone.named_parameters()
				if p.requires_grad
			},
			"head": model.classifier.state_dict(),
			"optimizer": optimizer.state_dict(),
			"scaler": scaler.state_dict(),
			"step": step,
			"rng": capture_rng(model.device),
		}
		if self._writer is not None:
			payload = _cpu_snapshot(payload)
		self.state.update(
			weights=ref,
			epoch=epoch,
			update=update,
			rows=rows,
			loss_sum=loss_sum,
			last_step_training_loss=last_loss,
			training_seconds=elapsed,
			phase="training",
		)
		if update:
			self.action("training", epoch)
			span = self.session["update_range"]
			self.session["update_range"] = [span[0] if span else step, step]
			self.worked = True
		if final:
			self.state["phase"] = (
				"pending_validation"
				if self.identity["mode"] == "validation"
				else self.epoch_end_phase(epoch)
			)
			self.state["epochs"].append(
				{
					"epoch": epoch,
					"weights": ref,
					"order": self.state["order"],
					"updates": update,
					"training_loss": loss_sum / rows,
					"last_step_training_loss": last_loss,
					"training_time_seconds": elapsed,
					"t": model.t,
					"phase": "pending_validation"
					if self.phase == "pending_validation"
					else "epoch_complete",
				}
			)
		self._record_commit_metadata()
		if self._writer is None:
			self._publish_update(None, payload, self.state)
			return
		previous_write = self._pending[-1][0] if self._pending else None
		future = self._writer.submit(
			self._publish_update, previous_write, payload, deepcopy(self.state)
		)
		self._pending.append((future, ref))
		if final:
			self._flush_updates()

	def epoch_end_phase(self, epoch: int) -> str:
		return (
			"publishing"
			if epoch == self.identity["training"]["epochs"]
			else "epoch_complete"
		)

	def load_weights(self, model, payload: dict) -> None:
		params = {n: p for n, p in model.backbone.named_parameters() if p.requires_grad}
		if params.keys() != payload["adapter"].keys():
			raise ModelExecutionError(
				"Joint checkpoint adapter parameters do not match the model."
			)
		with torch.no_grad():
			for name, param in params.items():
				value = payload["adapter"][name]
				if param.shape != value.shape or param.dtype != value.dtype:
					raise ModelExecutionError(f"Incompatible adapter tensor: {name}")
				param.copy_(value)
		model.classifier.load_state_dict(payload["head"], strict=True)

	def finish_validation(
		self, model, ids, probabilities, loss: float, elapsed: float
	) -> None:
		epoch = self.state["epoch"]
		ref = self.save_blob(
			f"epoch-{epoch:04d}-validation.pt",
			{
				"ids": torch.as_tensor(ids),
				"probabilities": torch.from_numpy(probabilities),
				"rng": capture_rng(model.device),
			},
		)
		self.state["epochs"][-1].update(
			validation=ref,
			validation_loss=loss,
			validation_time_seconds=elapsed,
			phase="epoch_complete",
		)
		self.state["phase"] = self.epoch_end_phase(epoch)
		self.action("validation", epoch)
		self.worked = True
		self.commit()

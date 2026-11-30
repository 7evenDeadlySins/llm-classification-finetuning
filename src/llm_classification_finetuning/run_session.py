"""Process status, durable batch progress and logs shared by training entry points."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

RESUME_REQUIRED = 75
JOINT_COMPLETED = "joint_status=complete"


def fingerprint(value: object) -> str:
	data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
	return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: object) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temp = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=path.parent, delete=False
		) as stream:
			temp = Path(stream.name)
			json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
			stream.flush()
			os.fsync(stream.fileno())
		os.replace(temp, path)
	finally:
		if temp is not None:
			temp.unlink(missing_ok=True)


def file_digest(path: Path) -> str:
	with path.open("rb") as stream:
		return hashlib.file_digest(stream, "sha256").hexdigest()


def write_receipt(directory: Path, identity: str) -> None:
	files = {
		path.relative_to(directory).as_posix(): file_digest(path)
		for path in directory.rglob("*")
		if path.is_file() and path.name != "joint_receipt.json"
	}
	write_json(
		directory / "joint_receipt.json", {"checkpoint_id": identity, "files": files}
	)


def verified_output(directory: Path, identity: str) -> bool:
	try:
		receipt = json.loads((directory / "joint_receipt.json").read_text("utf-8"))
		return (
			receipt["checkpoint_id"] == identity
			and bool(receipt["files"])
			and all(
				(directory / name).resolve().is_relative_to(directory.resolve())
				and file_digest(directory / name) == digest
				for name, digest in receipt["files"].items()
			)
		)
	except (
		FileNotFoundError,
		IsADirectoryError,
		ValueError,
		AttributeError,
		KeyError,
		TypeError,
	):
		return False


class BatchProgress:
	"""Remember successful predecessors while a multi-task queue is outstanding."""

	def __init__(
		self, root: Path, mode: str, tasks: dict[str, list[str]], configs: Path
	):
		signature = [
			(
				model,
				name,
				hashlib.sha256((configs / name).read_bytes()).hexdigest()
				if (configs / name).is_file()
				else None,
			)
			for model, names in tasks.items()
			for name in names
		]
		self.path = root / "joint_batches" / (fingerprint([mode, signature]) + ".json")
		self.enabled = len(signature) > 1 and any(
			model == "ALL" or model.endswith("-lora") for model in tasks
		)
		self.done: set[str] = set()

	@contextmanager
	def open(self):
		if not self.enabled:
			yield
			return
		from .models.common.cache_storage import CacheStorage

		with CacheStorage.writer_lock(self.path.with_suffix(".lock")):
			if self.path.exists():
				self.done = set(json.loads(self.path.read_text("utf-8")))
			yield

	def record(self, task: str) -> None:
		if self.enabled:
			self.done.add(task)
			write_json(self.path, sorted(self.done))

	def finish(self) -> None:
		if self.enabled:
			self.path.unlink(missing_ok=True)


class TeeStream:
	def __init__(self, console, log):
		self.console = console
		self.log = log

	def write(self, text: str) -> int:
		self.log.write(text)
		self.log.flush()
		return self.console.write(text)

	def flush(self) -> None:
		self.log.flush()
		self.console.flush()

	def __getattr__(self, name):
		return getattr(self.console, name)


@dataclass(frozen=True)
class RunSession:
	run_id: str
	log_path: Path

	@classmethod
	@contextmanager
	def open(cls, result_dir: Path, mode: str):
		inherited = os.environ.get("LLM_TRAINING_LOG")
		if inherited:
			path = Path(inherited).resolve()
			yield cls(path.stem, path)
			return
		stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
		path = result_dir.resolve() / "logs" / f"{mode}-{stamp}-{os.getpid()}.log"
		path.parent.mkdir(parents=True, exist_ok=True)
		with (
			path.open("x", encoding="utf-8") as log,
			redirect_stdout(TeeStream(sys.stdout, log)),
			redirect_stderr(TeeStream(sys.stderr, log)),
		):
			action = "validation" if mode == "validate" else mode
			print(f"Saving {action} log to {path}", flush=True)
			try:
				yield cls(path.stem, path)
			except Exception as error:
				print(f"Error: {error}", file=sys.stderr, flush=True)
				raise

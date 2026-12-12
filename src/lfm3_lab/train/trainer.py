"""SFT trainer with --overfit-n wiring checks, atomic checkpoints, SIGTERM trap, and heartbeats."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import signal
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import FrameType
from typing import Any, Protocol

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.schemas import ManifestRow, TrainConfig

logger = logging.getLogger(__name__)

LATEST_POINTER_FILENAME = "latest.json"
MODEL_STATE_FILENAME = "model.pt"
TRAIN_STATE_FILENAME = "training_state.pt"


class TrainSplitLeakageError(ValueError):
    """Raised if test-split rows or test manifest paths are passed into training."""


class HeartbeatPayload(BaseModel):
    """Periodic liveness telemetry checked by the Barge supervisor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    step: int = Field(ge=0)
    loss: float
    vram_gb: float = Field(ge=0.0)
    audio_min_per_gpu_min: float = Field(ge=0.0)
    timestamp: str


@dataclass(frozen=True, slots=True)
class TrainRunMetrics:
    """Summary metrics emitted at the end of a training run."""

    global_step: int
    final_loss: float
    peak_vram_gb: float
    audio_min_per_gpu_min: float
    resumed_from: str | None
    stopped_by_signal: bool


def assert_train_only_rows(rows: Sequence[ManifestRow]) -> list[ManifestRow]:
    """Guarantee training never ingests test split rows."""
    test_ids = [row.id for row in rows if row.split == "test"]
    if test_ids:
        sample = ", ".join(test_ids[:5])
        raise TrainSplitLeakageError(
            f"Refusing to load {len(test_ids)} test-split row(s) into training (e.g. {sample})"
        )
    return [row for row in rows if row.split == "train"]


def load_train_manifest(path: Path | str) -> list[ManifestRow]:
    """Load a manifest for training while enforcing no test manifest path or test split rows."""
    manifest_path = Path(path)
    stem_tokens = set(manifest_path.stem.lower().replace("-", "_").split("_"))
    if "test" in stem_tokens:
        raise TrainSplitLeakageError(
            f"Refusing to load test manifest {manifest_path} in training pipeline"
        )
    rows = load_manifest_jsonl(manifest_path)
    train_rows = assert_train_only_rows(rows)
    if not train_rows:
        raise TrainSplitLeakageError(f"No train-split rows found in {manifest_path}")
    return train_rows


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def current_peak_vram_gb() -> float:
    """Return peak CUDA allocated memory in GiB, or 0.0 on CPU."""
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / float(1024**3)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_heartbeat(path: Path, payload: HeartbeatPayload) -> None:
    """Atomically write the liveness heartbeat JSON."""
    _atomic_write_text(path, payload.model_dump_json(indent=2) + "\n")


def _fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def save_checkpoint_atomic(
    output_dir: Path,
    *,
    step: int,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    loss: float,
    keep_last_k: int | None = 2,
) -> Path:
    """Save weights, optimizer, scheduler, and RNG states atomically via temp dir + rename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    final_name = f"checkpoint-{step:06d}"
    final_dir = output_dir / final_name
    tmp_dir = Path(tempfile.mkdtemp(dir=output_dir, prefix=f".{final_name}.tmp."))

    try:
        model_path = tmp_dir / MODEL_STATE_FILENAME
        train_state_path = tmp_dir / TRAIN_STATE_FILENAME

        torch.save(model.state_dict(), model_path)
        _fsync_file(model_path)

        rng_state: dict[str, Any] = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        training_state: dict[str, Any] = {
            "step": step,
            "loss": float(loss),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng": rng_state,
        }
        torch.save(training_state, train_state_path)
        _fsync_file(train_state_path)

        if final_dir.exists():
            backup_dir = output_dir / f".{final_name}.old.{os.getpid()}"
            os.replace(final_dir, backup_dir)
            os.replace(tmp_dir, final_dir)
            for child in backup_dir.iterdir():
                child.unlink()
            backup_dir.rmdir()
        else:
            os.replace(tmp_dir, final_dir)

        pointer = json.dumps({"step": step, "checkpoint": final_name}, indent=2) + "\n"
        _atomic_write_text(output_dir / LATEST_POINTER_FILENAME, pointer)

        if keep_last_k is not None and keep_last_k >= 1:
            complete_ckpts: list[tuple[int, Path]] = []
            for entry in output_dir.iterdir():
                if entry.name.startswith(".") or not entry.name.startswith("checkpoint-"):
                    continue
                suffix = entry.name.removeprefix("checkpoint-")
                if suffix.isdigit() and _is_complete_checkpoint(entry):
                    complete_ckpts.append((int(suffix), entry))
            complete_ckpts.sort(key=lambda item: item[0])
            for _, old_dir in complete_ckpts[:-keep_last_k]:
                for child in old_dir.iterdir():
                    child.unlink()
                old_dir.rmdir()

        return final_dir
    except Exception:
        if tmp_dir.exists():
            for child in tmp_dir.iterdir():
                child.unlink()
            tmp_dir.rmdir()
        raise


def _is_complete_checkpoint(ckpt_dir: Path) -> bool:
    return (
        ckpt_dir.is_dir()
        and (ckpt_dir / MODEL_STATE_FILENAME).is_file()
        and (ckpt_dir / TRAIN_STATE_FILENAME).is_file()
    )


def find_latest_complete_checkpoint(output_dir: Path) -> Path | None:
    """Return the newest complete checkpoint directory, ignoring partial temp directories."""
    if not output_dir.is_dir():
        return None

    pointer_path = output_dir / LATEST_POINTER_FILENAME
    if pointer_path.is_file():
        try:
            data = json.loads(pointer_path.read_text(encoding="utf-8"))
            ckpt_name = data.get("checkpoint")
            if isinstance(ckpt_name, str):
                candidate = output_dir / ckpt_name
                if _is_complete_checkpoint(candidate):
                    return candidate
        except (json.JSONDecodeError, OSError):
            pass

    candidates: list[tuple[int, Path]] = []
    for entry in output_dir.iterdir():
        if entry.name.startswith(".") or not entry.name.startswith("checkpoint-"):
            continue
        if not _is_complete_checkpoint(entry):
            continue
        suffix = entry.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            candidates.append((int(suffix), entry))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def load_checkpoint(
    checkpoint_dir: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
) -> int:
    """Restore model weights, optimizer, scheduler, and RNG state from a complete checkpoint."""
    if not _is_complete_checkpoint(checkpoint_dir):
        raise FileNotFoundError(f"Incomplete or missing checkpoint: {checkpoint_dir}")

    model_state = torch.load(
        checkpoint_dir / MODEL_STATE_FILENAME, map_location="cpu", weights_only=True
    )
    model.load_state_dict(model_state)

    train_state: dict[str, Any] = torch.load(
        checkpoint_dir / TRAIN_STATE_FILENAME, map_location="cpu", weights_only=False
    )
    optimizer.load_state_dict(train_state["optimizer"])
    if scheduler is not None and train_state.get("scheduler") is not None:
        scheduler.load_state_dict(train_state["scheduler"])

    rng = train_state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])

    return int(train_state["step"])


def verify_checkpoint_reload_parity(
    model: nn.Module,
    fresh_model_factory: Callable[[], nn.Module],
    checkpoint_dir: Path,
    sample_batch: Mapping[str, torch.Tensor],
    *,
    atol: float = 1e-4,
) -> float:
    """Assert reloaded checkpoint logits match in-memory weights within atol."""
    model.eval()
    reloaded = fresh_model_factory()
    reloaded_state = torch.load(
        checkpoint_dir / MODEL_STATE_FILENAME, map_location="cpu", weights_only=True
    )
    reloaded.load_state_dict(reloaded_state)
    reloaded.eval()

    with torch.no_grad():
        out_orig = model(**sample_batch)
        out_reloaded = reloaded(**sample_batch)

    orig_logits = out_orig.logits if hasattr(out_orig, "logits") else out_orig["logits"]
    reloaded_logits = (
        out_reloaded.logits if hasattr(out_reloaded, "logits") else out_reloaded["logits"]
    )
    max_diff = float(torch.max(torch.abs(orig_logits - reloaded_logits)).item())
    if max_diff > atol:
        raise RuntimeError(
            f"Checkpoint reload parity failed: max_diff={max_diff:.6g} > atol={atol:.6g}"
        )
    return max_diff


def linear_merge_state_dicts(
    base_state: Mapping[str, torch.Tensor],
    tuned_state: Mapping[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Compute linear weight merge (1 - alpha) * base + alpha * tuned for Stage 4 retention."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if set(base_state.keys()) != set(tuned_state.keys()):
        raise ValueError("Base and tuned state dicts have mismatched parameter keys")

    merged: dict[str, torch.Tensor] = {}
    for key, base_tensor in base_state.items():
        tuned_tensor = tuned_state[key]
        if base_tensor.shape != tuned_tensor.shape:
            raise ValueError(
                f"Shape mismatch for key {key!r}: {tuple(base_tensor.shape)} vs "
                f"{tuple(tuned_tensor.shape)}"
            )
        if torch.is_floating_point(base_tensor):
            merged[key] = (
                (1.0 - alpha) * base_tensor.to(torch.float32)
                + alpha * tuned_tensor.to(torch.float32)
            ).to(dtype=base_tensor.dtype)
        else:
            merged[key] = tuned_tensor.clone()
    return merged


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Collation output paired with total audio duration for throughput accounting."""

    tensors: dict[str, torch.Tensor]
    audio_duration_s: float


class BatchStream(Protocol):
    """Lazy deterministic micro-batch provider supporting O(1) reproducible resume."""

    def get_micro_batch(self, micro_step: int) -> PreparedBatch: ...


class DeterministicLazyBatchStream:
    """Streams 1 micro-batch at a time with deterministic (seed + epoch) shuffling."""

    def __init__(
        self,
        rows: Sequence[ManifestRow],
        *,
        micro_batch_size: int,
        seed: int,
        batch_builder: Callable[[Sequence[ManifestRow]], PreparedBatch],
        shuffle: bool = True,
    ) -> None:
        if not rows:
            raise ValueError("Cannot build a DeterministicLazyBatchStream from empty rows")
        if micro_batch_size < 1:
            raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
        self._rows = list(rows)
        self._micro_batch_size = micro_batch_size
        self._seed = seed
        self._batch_builder = batch_builder
        self._shuffle = shuffle
        self._batches_per_epoch = (len(self._rows) + micro_batch_size - 1) // micro_batch_size
        self._cached_epoch: int | None = None
        self._cached_order: list[int] = []

    @property
    def batches_per_epoch(self) -> int:
        return self._batches_per_epoch

    def epoch_order(self, epoch: int) -> list[int]:
        """Return deterministic index permutation for a given epoch (seeded by seed + epoch)."""
        if self._cached_epoch != epoch:
            order = list(range(len(self._rows)))
            if self._shuffle:
                random.Random(self._seed + epoch).shuffle(order)
            self._cached_epoch = epoch
            self._cached_order = order
        return self._cached_order

    def row_slice_for_micro_step(self, micro_step: int) -> list[ManifestRow]:
        """Return the exact rows for micro_step without decoding any prior batches."""
        if micro_step < 0:
            raise ValueError(f"micro_step must be >= 0, got {micro_step}")
        epoch = micro_step // self._batches_per_epoch
        batch_idx = micro_step % self._batches_per_epoch
        order = self.epoch_order(epoch)
        start = batch_idx * self._micro_batch_size
        end = min(start + self._micro_batch_size, len(order))
        return [self._rows[idx] for idx in order[start:end]]

    def get_micro_batch(self, micro_step: int) -> PreparedBatch:
        """Lazily decode, collate, and return only the single micro-batch for micro_step."""
        return self._batch_builder(self.row_slice_for_micro_step(micro_step))


class _SequenceBatchAdapter:
    """Adapts an in-memory Sequence[PreparedBatch] to BatchStream."""

    def __init__(self, batches: Sequence[PreparedBatch]) -> None:
        if not batches:
            raise ValueError("Cannot train on an empty batch sequence")
        self._batches = list(batches)

    def get_micro_batch(self, micro_step: int) -> PreparedBatch:
        return self._batches[micro_step % len(self._batches)]


class SFTTrainer:
    """Gradient-accumulating SFT trainer with atomic resume, SIGTERM trap, and heartbeat."""

    def __init__(
        self,
        *,
        config: TrainConfig,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        output_dir: Path,
        heartbeat_path: Path | None = None,
        heartbeat_interval_s: float = 60.0,
    ) -> None:
        self._config = config
        self._model = model
        self._optimizer = optimizer
        self._scheduler = scheduler
        self._output_dir = output_dir
        self._heartbeat_path = heartbeat_path or (output_dir / "heartbeat.json")
        self._heartbeat_interval_s = heartbeat_interval_s
        self._stop_requested = False

    def _handle_sigterm(self, signum: int, _frame: FrameType | None) -> None:
        logger.warning("Received signal %d; flushing atomic checkpoint after current step.", signum)
        self._stop_requested = True

    def train(
        self,
        batches: Sequence[PreparedBatch] | BatchStream,
        *,
        max_steps: int,
        overfit_n: int | None = None,
        resume: bool = False,
    ) -> TrainRunMetrics:
        """Run training for max_steps optimizer updates with atomic checkpointing and heartbeats."""
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")

        seed_everything(self._config.seed)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        stream: BatchStream
        if isinstance(batches, Sequence):
            active = list(batches[:overfit_n]) if overfit_n is not None else list(batches)
            if not active:
                raise ValueError("Cannot train on an empty batch sequence")
            stream = _SequenceBatchAdapter(active)
        else:
            stream = batches

        start_step = 0
        resumed_from: str | None = None
        if resume:
            latest = find_latest_complete_checkpoint(self._output_dir)
            if latest is not None:
                start_step = load_checkpoint(
                    latest,
                    model=self._model,
                    optimizer=self._optimizer,
                    scheduler=self._scheduler,
                )
                resumed_from = str(latest)

        self._stop_requested = False
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, self._handle_sigterm)

        self._model.train()
        start_time = time.monotonic()
        last_heartbeat = 0.0
        total_audio_s = 0.0
        global_step = start_step
        last_loss = 0.0
        micro_step = start_step * self._config.grad_accum

        try:
            while global_step < max_steps:
                self._optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                for _ in range(self._config.grad_accum):
                    prepared = stream.get_micro_batch(micro_step)
                    micro_step += 1
                    total_audio_s += prepared.audio_duration_s

                    outputs = self._model(**prepared.tensors)
                    raw_loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
                    if not torch.isfinite(raw_loss):
                        raise FloatingPointError(
                            f"Non-finite training loss ({raw_loss.item()}) at step {global_step}"
                        )
                    scaled_loss = raw_loss / float(self._config.grad_accum)
                    scaled_loss.backward()
                    accum_loss += float(raw_loss.item()) / float(self._config.grad_accum)
                    del prepared, outputs, raw_loss, scaled_loss

                self._optimizer.step()
                if self._scheduler is not None:
                    self._scheduler.step()

                global_step += 1
                last_loss = accum_loss

                elapsed_s = max(time.monotonic() - start_time, 1e-6)
                peak_vram = current_peak_vram_gb()
                audio_min_per_gpu_min = (total_audio_s / 60.0) / (elapsed_s / 60.0)

                if (
                    global_step == start_step + 1
                    or global_step % 10 == 0
                    or global_step == max_steps
                ):
                    logger.info(
                        "Train step %d/%d loss=%.4f peak_vram_gb=%.2f audio_min/gpu_min=%.2f",
                        global_step,
                        max_steps,
                        last_loss,
                        peak_vram,
                        audio_min_per_gpu_min,
                    )

                now = time.monotonic()
                if (
                    now - last_heartbeat >= self._heartbeat_interval_s
                    or global_step == max_steps
                    or global_step == start_step + 1
                ):
                    write_heartbeat(
                        self._heartbeat_path,
                        HeartbeatPayload(
                            step=global_step,
                            loss=last_loss,
                            vram_gb=peak_vram,
                            audio_min_per_gpu_min=audio_min_per_gpu_min,
                            timestamp=datetime.now(UTC).isoformat(),
                        ),
                    )
                    last_heartbeat = now

                should_save = (
                    global_step % self._config.save_steps == 0
                    or global_step == max_steps
                    or self._stop_requested
                )
                if should_save:
                    save_checkpoint_atomic(
                        self._output_dir,
                        step=global_step,
                        model=self._model,
                        optimizer=self._optimizer,
                        scheduler=self._scheduler,
                        loss=last_loss,
                    )

                if self._stop_requested:
                    break
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)

        elapsed_s = max(time.monotonic() - start_time, 1e-6)
        peak_vram = current_peak_vram_gb()
        audio_min_per_gpu_min = (total_audio_s / 60.0) / (elapsed_s / 60.0)
        logger.info(
            "Finished training at step=%d loss=%.4f peak_vram_gb=%.3f audio_min_per_gpu_min=%.2f",
            global_step,
            last_loss,
            peak_vram,
            audio_min_per_gpu_min,
        )
        return TrainRunMetrics(
            global_step=global_step,
            final_loss=last_loss,
            peak_vram_gb=peak_vram,
            audio_min_per_gpu_min=audio_min_per_gpu_min,
            resumed_from=resumed_from,
            stopped_by_signal=self._stop_requested,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the trainer CLI parser with zero unused flags."""
    parser = argparse.ArgumentParser(description="LFM3-Audio-2B text-only LoRA SFT trainer")
    parser.add_argument("--manifest", type=Path, required=True, help="Train JSONL manifest path")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Checkpoint output directory",
    )
    parser.add_argument("--max-steps", type=int, default=200, help="Total optimizer steps")
    parser.add_argument(
        "--overfit-n",
        type=int,
        default=None,
        help="Optional wiring check mode: overfit first N examples",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the latest complete checkpoint in --output-dir",
    )
    parser.add_argument(
        "--heartbeat-path",
        type=Path,
        default=None,
        help="Optional path for heartbeat JSON (defaults to <output-dir>/heartbeat.json)",
    )
    return parser


__all__ = [
    "LATEST_POINTER_FILENAME",
    "MODEL_STATE_FILENAME",
    "TRAIN_STATE_FILENAME",
    "BatchStream",
    "DeterministicLazyBatchStream",
    "HeartbeatPayload",
    "PreparedBatch",
    "SFTTrainer",
    "TrainRunMetrics",
    "TrainSplitLeakageError",
    "assert_train_only_rows",
    "build_arg_parser",
    "current_peak_vram_gb",
    "find_latest_complete_checkpoint",
    "linear_merge_state_dicts",
    "load_checkpoint",
    "load_train_manifest",
    "save_checkpoint_atomic",
    "seed_everything",
    "verify_checkpoint_reload_parity",
    "write_heartbeat",
]

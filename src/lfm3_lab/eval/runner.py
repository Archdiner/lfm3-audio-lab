"""Manifest evaluation runner with left-padded batched greedy ASR and 8-clip parity checks."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from lfm3_lab.data.audio import decode_and_validate_audio, sha256_file
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.eval.metrics import DualASRScores, evaluate_asr
from lfm3_lab.modeling import transcribe_audio_batch_greedy, transcribe_audio_greedy
from lfm3_lab.schemas import DecodingConfig, EvalReport, NormalizerVersion

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ManifestEvalOutput:
    """Complete evaluation outputs including frozen report, dual scores, and predictions."""

    report: EvalReport
    scores: DualASRScores
    predictions_by_id: dict[str, str]
    raw_samples: list[dict[str, str]]


@dataclass(frozen=True, slots=True)
class BatchParityResult:
    """Parity verification comparing left-padded batch_size=N vs batch_size=1 decoding."""

    batch_size: int
    checked_clips: int
    exact_matches: int
    passed: bool
    mismatches: list[dict[str, str]]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_eval_heartbeat(
    heartbeat_path: Path,
    *,
    step: int,
    audio_s: float,
    elapsed_s: float,
) -> None:
    vram_gb = (
        float(torch.cuda.max_memory_allocated()) / float(1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    payload = {
        "step": step,
        "loss": 0.0,
        "vram_gb": vram_gb,
        "audio_min_per_gpu_min": (audio_s / 60.0) / max(elapsed_s / 60.0, 1e-6),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    _atomic_write_text(heartbeat_path, json.dumps(payload, indent=2) + "\n")


def verify_batched_eval_parity(
    *,
    model: Any,
    processor: Any,
    manifest_path: Path,
    repo_root: Path,
    decoding_config: DecodingConfig,
    device: str,
    batch_size: int = 8,
    n_clips: int = 8,
    transcribe_single_fn: Callable[..., str] = transcribe_audio_greedy,
    transcribe_batch_fn: Callable[..., list[str]] = transcribe_audio_batch_greedy,
) -> BatchParityResult:
    """Compare batch_size=N left-padded decoding against batch_size=1 on N unsorted clips."""
    rows = load_manifest_jsonl(manifest_path)[:n_clips]
    if not rows:
        raise ValueError(f"Manifest {manifest_path} contains zero rows for parity check")

    model.eval()
    decoded_audios = []
    for row in rows:
        audio_path = Path(row.audio_path)
        if not audio_path.is_absolute():
            audio_path = repo_root / audio_path
        decoded_audios.append(decode_and_validate_audio(audio_path))

    single_preds = [
        transcribe_single_fn(
            model,
            processor,
            dec.samples,
            decoding_config=decoding_config,
            device=device,
            sample_rate=dec.sample_rate,
        )
        for dec in decoded_audios
    ]

    batched_preds: list[str] = []
    for start in range(0, len(decoded_audios), batch_size):
        chunk = decoded_audios[start : start + batch_size]
        batched_preds.extend(
            transcribe_batch_fn(
                model,
                processor,
                [dec.samples for dec in chunk],
                decoding_config=decoding_config,
                device=device,
                sample_rate=chunk[0].sample_rate,
            )
        )

    mismatches: list[dict[str, str]] = []
    exact_matches = 0
    for row, pred_1, pred_n in zip(rows, single_preds, batched_preds, strict=True):
        if pred_1 == pred_n:
            exact_matches += 1
        else:
            mismatches.append(
                {
                    "id": row.id,
                    "duration_s": f"{row.duration_s:.2f}",
                    "batch1": pred_1,
                    "batchN": pred_n,
                }
            )

    passed = len(mismatches) == 0
    if passed:
        logger.info(
            "Batch parity check PASSED (%d/%d exact match for batch_size=%d vs batch_size=1 on %s)",
            exact_matches,
            len(rows),
            batch_size,
            manifest_path.name,
        )
    else:
        logger.warning(
            "Batch parity check FAILED (%d/%d matched for batch_size=%d vs batch_size=1 on %s); "
            "first mismatch: %s",
            exact_matches,
            len(rows),
            batch_size,
            manifest_path.name,
            mismatches[0],
        )

    return BatchParityResult(
        batch_size=batch_size,
        checked_clips=len(rows),
        exact_matches=exact_matches,
        passed=passed,
        mismatches=mismatches,
    )


def evaluate_manifest_with_model(
    *,
    model: Any,
    processor: Any,
    manifest_path: Path,
    repo_root: Path,
    decoding_config: DecodingConfig,
    normalizer_version: NormalizerVersion,
    device: str,
    eval_batch_size: int = 8,
    heartbeat_path: Path | None = None,
    heartbeat_interval_s: float = 60.0,
    n_resamples: int = 1000,
    seed: int = 42,
    sample_count: int = 25,
    transcribe_fn: Callable[..., str] = transcribe_audio_greedy,
    transcribe_batch_fn: Callable[..., list[str]] = transcribe_audio_batch_greedy,
) -> ManifestEvalOutput:
    """Evaluate a manifest JSONL file with greedy text-only ASR and periodic 60s heartbeats."""
    rows = load_manifest_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)

    model.eval()
    predictions_by_id: dict[str, str] = {}
    start_t = time.monotonic()
    last_hb = 0.0
    total_audio_s = 0.0
    completed = 0
    last_logged = 0

    use_batched = eval_batch_size > 1 and transcribe_fn is transcribe_audio_greedy
    # Sort work order by duration when batching to minimize left-padding waste inside each batch.
    ordered_rows = sorted(rows, key=lambda r: r.duration_s) if use_batched else list(rows)
    step_size = eval_batch_size if use_batched else 1

    for start in range(0, len(ordered_rows), step_size):
        chunk_rows = ordered_rows[start : start + step_size]
        decoded_chunk = []
        for row in chunk_rows:
            audio_path = Path(row.audio_path)
            if not audio_path.is_absolute():
                audio_path = repo_root / audio_path
            decoded = decode_and_validate_audio(audio_path)
            total_audio_s += decoded.duration_s
            decoded_chunk.append(decoded)

        if use_batched:
            chunk_preds = transcribe_batch_fn(
                model,
                processor,
                [dec.samples for dec in decoded_chunk],
                decoding_config=decoding_config,
                device=device,
                sample_rate=decoded_chunk[0].sample_rate,
            )
        else:
            chunk_preds = [
                transcribe_fn(
                    model,
                    processor,
                    dec.samples,
                    decoding_config=decoding_config,
                    device=device,
                    sample_rate=dec.sample_rate,
                )
                for dec in decoded_chunk
            ]

        for row, pred in zip(chunk_rows, chunk_preds, strict=True):
            predictions_by_id[row.id] = pred
        completed += len(chunk_rows)

        now = time.monotonic()
        if completed == len(chunk_rows) or completed - last_logged >= 100 or completed == len(rows):
            rate = float(completed) / max(now - start_t, 1e-6)
            logger.info(
                "Eval %s progress: %d/%d utterances (%.2f utt/s, bs=%d)",
                manifest_path.name,
                completed,
                len(rows),
                rate,
                step_size,
            )
            last_logged = completed

        if heartbeat_path is not None and (
            now - last_hb >= heartbeat_interval_s
            or completed == len(chunk_rows)
            or completed == len(rows)
        ):
            _write_eval_heartbeat(
                heartbeat_path,
                step=completed,
                audio_s=total_audio_s,
                elapsed_s=now - start_t,
            )
            last_hb = now

    raw_samples = [
        {
            "id": row.id,
            "speaker_group": row.speaker_group,
            "raw_ref": row.raw_text,
            "raw_hyp": predictions_by_id[row.id],
        }
        for row in rows[:sample_count]
    ]

    report, scores = evaluate_asr(
        rows,
        predictions_by_id,
        manifest_sha256=manifest_sha,
        normalizer_version=normalizer_version,
        decoding_config=decoding_config,
        n_resamples=n_resamples,
        seed=seed,
    )
    return ManifestEvalOutput(
        report=report,
        scores=scores,
        predictions_by_id=predictions_by_id,
        raw_samples=raw_samples,
    )


def save_eval_outputs(output: ManifestEvalOutput, out_dir: Path, prefix: str) -> dict[str, str]:
    """Atomically save report JSON, raw predictions JSONL, and 25 raw samples JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{prefix}_report.json"
    preds_path = out_dir / f"{prefix}_predictions.jsonl"
    samples_path = out_dir / f"{prefix}_samples_25.json"

    _atomic_write_text(report_path, output.report.model_dump_json(indent=2) + "\n")
    pred_lines = [
        json.dumps({"id": utt_id, "prediction": text}, ensure_ascii=False)
        for utt_id, text in sorted(output.predictions_by_id.items())
    ]
    _atomic_write_text(preds_path, "\n".join(pred_lines) + "\n")
    _atomic_write_text(
        samples_path,
        json.dumps(output.raw_samples, ensure_ascii=False, indent=2) + "\n",
    )
    return {
        f"{prefix}_report": str(report_path),
        f"{prefix}_predictions": str(preds_path),
        f"{prefix}_samples_25": str(samples_path),
    }


def load_verified_eval_output(
    *,
    out_dir: Path,
    prefix: str,
    manifest_path: Path,
    decoding_config: DecodingConfig,
    normalizer_version: NormalizerVersion,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ManifestEvalOutput | None:
    """Load pre-existing split outputs ONLY if hashes, IDs, config, and WER/CER match strictly."""
    report_path = out_dir / f"{prefix}_report.json"
    preds_path = out_dir / f"{prefix}_predictions.jsonl"
    samples_path = out_dir / f"{prefix}_samples_25.json"
    if not (report_path.is_file() and preds_path.is_file() and samples_path.is_file()):
        return None

    try:
        stored_report = EvalReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        expected_sha = sha256_file(manifest_path)
        if stored_report.manifest_sha256 != expected_sha:
            logger.warning(
                "Ignoring cached %s: manifest_sha256 mismatch (%s != %s)",
                prefix,
                stored_report.manifest_sha256,
                expected_sha,
            )
            return None
        if stored_report.normalizer_version != normalizer_version:
            logger.warning(
                "Ignoring cached %s: normalizer_version mismatch (%s != %s)",
                prefix,
                stored_report.normalizer_version,
                normalizer_version,
            )
            return None
        if stored_report.decoding_config != decoding_config:
            logger.warning("Ignoring cached %s: decoding_config mismatch", prefix)
            return None

        rows = load_manifest_jsonl(manifest_path)
        predictions_by_id: dict[str, str] = {}
        with preds_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                predictions_by_id[str(item["id"])] = str(item["prediction"])

        expected_ids = {row.id for row in rows}
        if set(predictions_by_id.keys()) != expected_ids:
            logger.warning(
                "Ignoring cached %s: prediction IDs mismatch (%d != %d)",
                prefix,
                len(predictions_by_id),
                len(expected_ids),
            )
            return None

        raw_samples_loaded = json.loads(samples_path.read_text(encoding="utf-8"))
        if not isinstance(raw_samples_loaded, list):
            return None
        raw_samples: list[dict[str, str]] = [
            {str(k): str(v) for k, v in entry.items()}
            for entry in raw_samples_loaded
            if isinstance(entry, dict)
        ]

        recomputed_report, scores = evaluate_asr(
            rows,
            predictions_by_id,
            manifest_sha256=expected_sha,
            normalizer_version=normalizer_version,
            decoding_config=decoding_config,
            n_resamples=n_resamples,
            seed=seed,
        )
        if (
            abs(recomputed_report.wer - stored_report.wer) > 1e-9
            or abs(recomputed_report.cer - stored_report.cer) > 1e-9
            or recomputed_report.utterance_count != stored_report.utterance_count
            or recomputed_report.word_count != stored_report.word_count
        ):
            logger.warning(
                "Ignoring cached %s: recomputed metrics differ from stored report", prefix
            )
            return None
        return ManifestEvalOutput(
            report=recomputed_report,
            scores=scores,
            predictions_by_id=predictions_by_id,
            raw_samples=raw_samples,
        )
    except Exception as exc:
        logger.warning("Ignoring unreadable cached %s (%s)", prefix, exc)
        return None


__all__ = [
    "BatchParityResult",
    "ManifestEvalOutput",
    "evaluate_manifest_with_model",
    "load_verified_eval_output",
    "save_eval_outputs",
    "verify_batched_eval_parity",
]

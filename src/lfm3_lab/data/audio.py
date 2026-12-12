"""Deterministic mono 16 kHz audio decoding, quality gating, and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from numpy.typing import NDArray

TARGET_SAMPLE_RATE = 16_000
MIN_DURATION_S = 0.5
MAX_DURATION_S = 20.0
SILENCE_RMS_THRESHOLD = 1e-4
SILENCE_PEAK_THRESHOLD = 1e-3
CLIP_AMPLITUDE_THRESHOLD = 0.999
CLIP_FRACTION_THRESHOLD = 0.01


class AudioValidationError(ValueError):
    """Raised when an audio clip is corrupt, silent, clipped, or out of duration bounds."""


@dataclass(frozen=True, slots=True)
class DecodedAudio:
    """Validated mono 16 kHz float32 audio payload with deterministic content hash."""

    samples: NDArray[np.float32]
    sample_rate: int
    duration_s: float
    audio_sha256: str


def sha256_file(path: Path | str) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_waveform(samples: NDArray[np.float32]) -> str:
    """Compute SHA-256 over canonical little-endian float32 PCM samples."""
    canonical = np.ascontiguousarray(samples, dtype="<f4")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _validate_and_normalize_array(
    raw_audio: NDArray[np.float32],
    orig_sr: int,
    *,
    source_name: str,
    audio_sha256: str,
    min_duration_s: float,
    max_duration_s: float,
) -> DecodedAudio:
    raw_arr = np.asarray(raw_audio, dtype=np.float32)
    if raw_arr.size == 0 or raw_arr.shape[0] == 0:
        raise AudioValidationError(f"Empty audio file: {source_name}")
    if not np.all(np.isfinite(raw_arr)):
        raise AudioValidationError(f"Non-finite samples in audio file: {source_name}")

    mono: NDArray[np.float32] = (
        np.asarray(raw_arr.mean(axis=1), dtype=np.float32) if raw_arr.ndim > 1 else raw_arr
    )

    if int(orig_sr) != TARGET_SAMPLE_RATE:
        resampled = librosa.resample(
            mono,
            orig_sr=int(orig_sr),
            target_sr=TARGET_SAMPLE_RATE,
        )
        mono = np.asarray(resampled, dtype=np.float32)

    if not np.all(np.isfinite(mono)):
        raise AudioValidationError(f"Non-finite samples after resampling: {source_name}")

    duration_s = float(mono.shape[0]) / float(TARGET_SAMPLE_RATE)
    if duration_s < min_duration_s or duration_s > max_duration_s:
        raise AudioValidationError(
            f"Duration {duration_s:.3f}s outside "
            f"[{min_duration_s}, {max_duration_s}]s: {source_name}"
        )

    abs_mono = np.abs(mono)
    peak = float(np.max(abs_mono))
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    if peak < SILENCE_PEAK_THRESHOLD or rms < SILENCE_RMS_THRESHOLD:
        raise AudioValidationError(
            f"Silent audio clip (peak={peak:.6f}, rms={rms:.6f}): {source_name}"
        )

    clip_fraction = float(np.mean(abs_mono >= CLIP_AMPLITUDE_THRESHOLD))
    if clip_fraction >= CLIP_FRACTION_THRESHOLD:
        raise AudioValidationError(
            f"Clipped audio clip (clip_fraction={clip_fraction:.4f}): {source_name}"
        )

    return DecodedAudio(
        samples=mono,
        sample_rate=TARGET_SAMPLE_RATE,
        duration_s=duration_s,
        audio_sha256=audio_sha256,
    )


def decode_and_validate_audio_bytes(
    raw_bytes: bytes,
    *,
    source_name: str,
    min_duration_s: float = MIN_DURATION_S,
    max_duration_s: float = MAX_DURATION_S,
) -> DecodedAudio:
    """Decode encoded audio bytes as mono float32 at 16 kHz and hash raw bytes cross-platform."""
    try:
        raw_audio, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(f"Corrupt or unreadable audio {source_name}: {exc}") from exc
    return _validate_and_normalize_array(
        np.asarray(raw_audio, dtype=np.float32),
        int(orig_sr),
        source_name=source_name,
        audio_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
    )


def decode_and_validate_audio(
    path: Path | str,
    *,
    min_duration_s: float = MIN_DURATION_S,
    max_duration_s: float = MAX_DURATION_S,
) -> DecodedAudio:
    """Decode audio as mono float32 at 16 kHz and hash file bytes cross-platform."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise AudioValidationError(f"Audio file does not exist: {audio_path}")

    try:
        raw_audio, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(f"Corrupt or unreadable audio file {audio_path}: {exc}") from exc

    return _validate_and_normalize_array(
        np.asarray(raw_audio, dtype=np.float32),
        int(orig_sr),
        source_name=str(audio_path),
        audio_sha256=sha256_file(audio_path),
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
    )


def write_canonical_wav(
    samples: NDArray[np.float32],
    dest: Path | str,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """Atomically write canonical mono 16 kHz float32 WAV."""
    dest_path = Path(dest)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest_path.parent, prefix=f".{dest_path.name}.", suffix=".wav"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), np.asarray(samples, dtype=np.float32), sample_rate, subtype="FLOAT")
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return dest_path


__all__ = [
    "CLIP_AMPLITUDE_THRESHOLD",
    "CLIP_FRACTION_THRESHOLD",
    "MAX_DURATION_S",
    "MIN_DURATION_S",
    "SILENCE_PEAK_THRESHOLD",
    "SILENCE_RMS_THRESHOLD",
    "TARGET_SAMPLE_RATE",
    "AudioValidationError",
    "DecodedAudio",
    "decode_and_validate_audio",
    "decode_and_validate_audio_bytes",
    "sha256_file",
    "sha256_waveform",
    "write_canonical_wav",
]

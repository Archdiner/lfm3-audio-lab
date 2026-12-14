"""CPU-only invariant tests for schemas, audio validation, normalization, and manifest QA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from lfm3_lab.data.audio import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    decode_and_validate_audio,
)
from lfm3_lab.data.normalize import (
    normalize_en_v1,
    normalize_hinglish_v1,
    normalize_pair,
    normalize_text,
    normalize_ur_v1,
)
from lfm3_lab.data.qa import (
    ManifestQAError,
    audit_manifest_files,
    audit_manifest_rows,
    write_manifest_jsonl,
)
from lfm3_lab.schemas import ManifestRow, NormalizerVersion, SplitName, TrainConfig


def _make_row(
    *,
    row_id: str,
    split: SplitName,
    audio_sha256: str,
    speaker_group: str,
    raw_text: str = "میرا نام اسد ہے۔",
    normalizer_version: NormalizerVersion = "ur_v1",
) -> ManifestRow:
    raw, canonical = normalize_pair(raw_text, normalizer_version)
    return ManifestRow(
        id=row_id,
        audio_path=f"/audio/{row_id}.wav",
        audio_sha256=audio_sha256,
        duration_s=2.5,
        split=split,
        source="cv_27_ur",
        license="CC0-1.0",
        language="ur",
        speaker_group=speaker_group,
        raw_text=raw,
        canonical_text=canonical,
        normalizer_version=normalizer_version,
    )


def _write_tone(
    path: Path,
    *,
    duration_s: float,
    sample_rate: int = 16_000,
    amplitude: float = 0.25,
    stereo: bool = False,
) -> Path:
    n_samples = round(duration_s * sample_rate)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
    wave = amplitude * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    data = np.stack([wave, wave], axis=1) if stereo else wave
    sf.write(str(path), data, sample_rate, subtype="FLOAT")
    return path


def test_train_config_defaults_and_freeze_invariants() -> None:
    cfg = TrainConfig()
    assert cfg.model_id == "LiquidAI/LFM3-Audio-2B"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == 0.05
    assert cfg.freeze_audio_encoder is True
    assert cfg.freeze_audio_codec is True
    assert cfg.effective_batch_size == 16
    assert "gate_proj" in cfg.target_modules

    with pytest.raises(ValidationError):
        TrainConfig(target_modules=("q_proj", "audio_encoder.fc1"))

    with pytest.raises(ValidationError):
        TrainConfig(target_modules=("q_proj", "audio_codec.proj"))


@pytest.mark.parametrize(
    "sample",
    [
        "ميرا نام أسد ھے۔",
        "پاکستان\u200cکا دارالحکومت اسلام\u200cآباد ہے؟",
        "كِتَابُـہُ يہاں ىہاں ۃ ة ، ؛ ۔",
        "  میرا   کمرہ   صاف   ہے!  ",
        "گھر میں کھانا تیار ہے",
    ],
)
def test_urdu_normalizer_idempotency_and_unification(sample: str) -> None:
    once = normalize_ur_v1(sample)
    twice = normalize_ur_v1(once)
    assert once == twice
    assert "\u064a" not in once  # Arabic yeh unified
    assert "\u0649" not in once  # Alef maksura unified
    assert "\u0643" not in once  # Arabic kaf unified
    assert "\u0640" not in once  # Tatweel stripped
    assert "۔" not in once


def test_urdu_preserves_aspirated_do_chashmi_heh() -> None:
    assert "کھانا" in normalize_ur_v1("کھانا تیار ہے۔")


@pytest.mark.parametrize(
    "sample",
    [
        "आज का Meeting 5 PM पर है।",
        "भाई, please don't forget my OTP!",
        "मैं कल Airport जाऊँगा — flight 6:30 AM की है॥",
        "  Code-Switching   अच्छा   है!  ",
    ],
)
def test_hinglish_normalizer_idempotent_and_preserves_both_scripts(sample: str) -> None:
    once = normalize_hinglish_v1(sample)
    twice = normalize_hinglish_v1(once)
    assert once == twice
    assert any(0x0900 <= ord(ch) <= 0x097F for ch in once), "Devanagari script must be preserved"
    assert any("a" <= ch <= "z" for ch in once), "Latin script must be preserved"
    assert "।" not in once
    assert "॥" not in once


def test_english_normalizer_idempotent() -> None:
    text = "Don't STOP, it's 100% ready!"
    once = normalize_en_v1(text)
    assert once == normalize_text(once, "en_v1")
    assert "don't" in once
    assert "it's" in once


def test_audio_decode_resample_and_quality_gates(tmp_path: Path) -> None:
    valid_path = _write_tone(
        tmp_path / "valid.wav",
        duration_s=1.5,
        sample_rate=44_100,
        stereo=True,
    )
    decoded = decode_and_validate_audio(valid_path)
    assert decoded.sample_rate == TARGET_SAMPLE_RATE
    assert decoded.samples.dtype == np.float32
    assert decoded.samples.ndim == 1
    assert 1.49 <= decoded.duration_s <= 1.51
    assert len(decoded.audio_sha256) == 64
    assert decoded.audio_sha256 == decode_and_validate_audio(valid_path).audio_sha256

    corrupt_path = tmp_path / "corrupt.wav"
    corrupt_path.write_bytes(b"not-a-valid-wav-file")
    with pytest.raises(AudioValidationError, match="Corrupt"):
        decode_and_validate_audio(corrupt_path)

    silent_path = _write_tone(tmp_path / "silent.wav", duration_s=1.0, amplitude=0.0)
    with pytest.raises(AudioValidationError, match="Silent"):
        decode_and_validate_audio(silent_path)

    clipped_path = _write_tone(tmp_path / "clipped.wav", duration_s=1.0, amplitude=1.5)
    with pytest.raises(AudioValidationError, match="Clipped"):
        decode_and_validate_audio(clipped_path)

    short_path = _write_tone(tmp_path / "short.wav", duration_s=0.2)
    with pytest.raises(AudioValidationError, match="Duration"):
        decode_and_validate_audio(short_path)

    long_path = _write_tone(tmp_path / "long.wav", duration_s=21.0)
    with pytest.raises(AudioValidationError, match="Duration"):
        decode_and_validate_audio(long_path)


def test_qa_catches_cross_split_audio_hash_leakage() -> None:
    shared_hash = "a" * 64
    rows = [
        _make_row(row_id="u1", split="train", audio_sha256=shared_hash, speaker_group="spk_train"),
        _make_row(row_id="u2", split="test", audio_sha256=shared_hash, speaker_group="spk_test"),
    ]
    with pytest.raises(ManifestQAError, match="audio_sha256 leakage"):
        audit_manifest_rows(rows)


def test_qa_catches_cross_split_speaker_group_leakage() -> None:
    rows = [
        _make_row(row_id="u1", split="train", audio_sha256="1" * 64, speaker_group="spk_shared"),
        _make_row(row_id="u2", split="dev", audio_sha256="2" * 64, speaker_group="spk_shared"),
    ]
    with pytest.raises(ManifestQAError, match="speaker_group leakage"):
        audit_manifest_rows(rows)


def test_qa_catches_invalid_schema_and_accepts_clean_manifest(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text('{"id": "x1", "split": "invalid_split"}\n', encoding="utf-8")
    with pytest.raises(ManifestQAError, match="invalid schema"):
        audit_manifest_files([bad_file])

    train_path = tmp_path / "train.jsonl"
    dev_path = tmp_path / "dev.jsonl"
    write_manifest_jsonl(
        [_make_row(row_id="t1", split="train", audio_sha256="a" * 64, speaker_group="spk_a")],
        train_path,
    )
    write_manifest_jsonl(
        [_make_row(row_id="d1", split="dev", audio_sha256="b" * 64, speaker_group="spk_b")],
        dev_path,
    )
    summary = audit_manifest_files([train_path, dev_path])
    assert summary.total_rows == 2
    assert summary.split_counts == {"train": 1, "dev": 1}
    assert summary.unique_audio_hashes == 2
    assert summary.unique_speakers == 2


def test_ar_en_cs_v1_normalizer_idempotent_and_script_boundary_symmetric() -> None:
    samples = [
        "أَهْلاً وَسَهْلاً في الـ[Business]، إلى أين؟",
        "لا هذا هال[Ego] كان برا الموضوع فال[quitting was never an option].",
        "تعرفون شو هو الرد؟ [Okay!] ولكن حياةً جميلةً في المستشفى.",
        "و[Quit] مع إختبار آلإدارة",
    ]
    for sample in samples:
        once = normalize_text(sample, "ar_en_cs_v1")
        twice = normalize_text(once, "ar_en_cs_v1")
        assert once == twice, f"Non-idempotent ar_en_cs_v1 on {sample!r}"
        assert "[" not in once and "]" not in once
        assert "\u0623" not in once and "\u0625" not in once and "\u0622" not in once
        assert "\u0649" not in once and "\u0629" not in once

    # Bracketed clitic, attached Latin, and spaced Latin all normalize identically
    a = normalize_text("هال[Ego] و[Quit]!", "ar_en_cs_v1")
    b = normalize_text("هالego وquit", "ar_en_cs_v1")
    c = normalize_text("هال ego و quit", "ar_en_cs_v1")
    assert a == b == c == "هال ego و quit"

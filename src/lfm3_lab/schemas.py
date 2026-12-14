"""Frozen Pydantic v2 schemas for manifests, training configs, and evaluation reports."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SplitName = Literal["train", "dev", "test"]
NormalizerVersion = Literal["ur_v1", "hinglish_v1", "en_v1", "ar_en_cs_v1"]
TaskType = Literal["urdu_asr", "hinglish_asr", "ar_en_cs_asr", "tool_calling"]

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

PINNED_LFM3_REVISION = "58b8831d765fdb2e68e67595b0ff638616c7f8ce"
NORMALIZER_REL_PATH = "src/lfm3_lab/data/normalize.py"
METRICS_REL_PATH = "src/lfm3_lab/eval/metrics.py"

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "out_proj",
    "in_proj",
    "w1",
    "w2",
    "w3",
    "gate_proj",
)

_AUDIO_ENCODER_KEYWORDS: tuple[str, ...] = ("audio_encoder", "audio_tower", "conformer")
_AUDIO_CODEC_KEYWORDS: tuple[str, ...] = ("codec", "audio_codec", "mimi", "depth_decoder")
_AUDIO_PROJECTOR_KEYWORDS: tuple[str, ...] = ("audio_projector",)


def _validate_sha256(value: str) -> str:
    if not SHA256_RE.match(value):
        raise ValueError(f"Expected 64 lowercase hex characters for SHA-256, got {value!r}")
    return value


class ManifestRow(BaseModel):
    """Canonical immutable schema for a single audio-text manifest utterance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    audio_path: str = Field(min_length=1)
    audio_sha256: str
    duration_s: float = Field(gt=0.0, le=600.0)
    split: SplitName
    source: str = Field(min_length=1)
    license: str = Field(min_length=1)
    language: str = Field(min_length=1)
    speaker_group: str = Field(min_length=1)
    raw_text: str
    canonical_text: str
    normalizer_version: NormalizerVersion

    @field_validator("audio_sha256")
    @classmethod
    def _check_audio_sha256(cls, value: str) -> str:
        return _validate_sha256(value)


class TrainConfig(BaseModel):
    """Frozen training hyperparameters for LFM3-Audio-2B text-only LoRA SFT."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: Literal["LiquidAI/LFM3-Audio-2B"] = "LiquidAI/LFM3-Audio-2B"
    model_revision: str = Field(default=PINNED_LFM3_REVISION, min_length=1)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    freeze_audio_encoder: bool = True
    freeze_audio_codec: bool = True
    unfreeze_projector: bool = False
    lr: float = Field(default=2e-4, gt=0.0, le=1e-1)
    projector_lr: float = Field(default=5e-5, gt=0.0, le=1e-1)
    micro_batch_size: int = Field(default=2, ge=1)
    grad_accum: int = Field(default=8, ge=1)
    max_duration_s: float = Field(default=20.0, ge=0.5, le=30.0)
    seed: int = Field(default=42, ge=0)
    save_steps: int = Field(default=50, ge=1)

    @model_validator(mode="after")
    def _validate_module_freeze_invariants(self) -> TrainConfig:
        if not self.target_modules:
            raise ValueError("target_modules must contain at least one module name")
        if len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("target_modules must not contain duplicate entries")
        for mod in self.target_modules:
            lowered = mod.lower()
            if self.freeze_audio_encoder and any(key in lowered for key in _AUDIO_ENCODER_KEYWORDS):
                raise ValueError(
                    f"Module {mod!r} targets audio encoder while freeze_audio_encoder=True"
                )
            if self.freeze_audio_codec and any(key in lowered for key in _AUDIO_CODEC_KEYWORDS):
                raise ValueError(
                    f"Module {mod!r} targets audio codec while freeze_audio_codec=True"
                )
            if any(key in lowered for key in _AUDIO_PROJECTOR_KEYWORDS):
                raise ValueError(
                    f"Module {mod!r} must not target audio_projector via LoRA; "
                    "use unfreeze_projector=True for full-rank projector training"
                )
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.grad_accum


class DecodingConfig(BaseModel):
    """Frozen decoding parameters recorded alongside every evaluation report."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(default=256, ge=1, le=2048)
    do_sample: bool = False
    temperature: float = Field(default=0.0, ge=0.0)
    num_beams: int = Field(default=1, ge=1)


class EvalReport(BaseModel):
    """Frozen ASR evaluation summary with speaker-grouped 95% bootstrap CI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    manifest_sha256: str
    normalizer_version: NormalizerVersion
    utterance_count: int = Field(ge=1)
    word_count: int = Field(ge=0)
    wer: float = Field(ge=0.0)
    cer: float = Field(ge=0.0)
    ci_95_low: float = Field(ge=0.0)
    ci_95_high: float = Field(ge=0.0)
    decoding_config: DecodingConfig

    @field_validator("manifest_sha256")
    @classmethod
    def _check_manifest_sha256(cls, value: str) -> str:
        return _validate_sha256(value)

    @model_validator(mode="after")
    def _check_ci_order(self) -> EvalReport:
        if self.ci_95_low > self.ci_95_high:
            raise ValueError(
                f"ci_95_low ({self.ci_95_low}) must be <= ci_95_high ({self.ci_95_high})"
            )
        return self


class EvalLock(BaseModel):
    """Immutable cryptographic lock of normalizer, metrics scorer, and dev/test manifests."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    created_at: str
    normalizer_rel_path: str = NORMALIZER_REL_PATH
    normalizer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    metrics_rel_path: str = METRICS_REL_PATH
    metrics_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    manifest_sha256s: dict[str, str]


__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "METRICS_REL_PATH",
    "NORMALIZER_REL_PATH",
    "PINNED_LFM3_REVISION",
    "DecodingConfig",
    "EvalLock",
    "EvalReport",
    "ManifestRow",
    "NormalizerVersion",
    "SplitName",
    "TaskType",
    "TrainConfig",
]

"""Bounded scientific decision tree preventing unbounded overnight hyperparameter drift."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from lfm3_lab.schemas import TrainConfig

MERGE_SWEEP_ALPHAS: tuple[float, ...] = (0.6, 0.75, 0.85, 0.95)
DEFAULT_MIN_STAGE3_REL_GAIN = 0.15
DEFAULT_MAX_EN_DEGRADATION_PP = 1.0


class PlateauDecision(BaseModel):
    """Deterministic Stage 3 outcome: proceed to Stage 4 or run bounded diagnostic and halt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    relative_gain: float
    threshold: float
    action: Literal["PROCEED_TO_STAGE_4", "RUN_DIAGNOSTIC_AND_HALT"]
    reason: str


class MergeCandidate(BaseModel):
    """Single linear-merge checkpoint evaluation from the Stage 4 retention sweep."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(gt=0.0, le=1.0)
    target_wer: float = Field(ge=0.0)
    english_wer: float = Field(ge=0.0)
    checkpoint_path: str = Field(min_length=1)


class MergeDecision(BaseModel):
    """Selected checkpoint after Stage 4 English retention and Pareto merge evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    merge_triggered: bool
    selected_alpha: float
    selected_checkpoint: str
    selected_target_wer: float
    selected_english_wer: float
    english_degradation_pp: float
    satisfies_retention_gate: bool
    reason: str


def next_oom_config(config: TrainConfig) -> TrainConfig | None:
    """Return the next pre-authorized OOM fallback TrainConfig, or None to halt cleanly."""
    if config.micro_batch_size == 2 and config.grad_accum == 8:
        return config.model_copy(update={"micro_batch_size": 1, "grad_accum": 16})
    if config.micro_batch_size == 1 and config.max_duration_s > 15.0:
        return config.model_copy(update={"max_duration_s": 15.0})
    return None


def evaluate_stage3_plateau(
    *,
    baseline_wer: float,
    tuned_wer: float,
    min_relative_gain: float = DEFAULT_MIN_STAGE3_REL_GAIN,
) -> PlateauDecision:
    """Gate Stage 3 on >=15% relative WER improvement; halt for human diagnosis if plateaued."""
    rel_gain = 0.0 if baseline_wer <= 0.0 else (baseline_wer - tuned_wer) / baseline_wer

    if rel_gain >= min_relative_gain:
        return PlateauDecision(
            passed=True,
            relative_gain=rel_gain,
            threshold=min_relative_gain,
            action="PROCEED_TO_STAGE_4",
            reason=(
                f"Stage 3 achieved {rel_gain * 100.0:.2f}% relative WER gain "
                f"(>= {min_relative_gain * 100.0:.1f}% gate)."
            ),
        )
    return PlateauDecision(
        passed=False,
        relative_gain=rel_gain,
        threshold=min_relative_gain,
        action="RUN_DIAGNOSTIC_AND_HALT",
        reason=(
            f"Stage 3 plateaued at {rel_gain * 100.0:.2f}% relative WER gain "
            f"(< {min_relative_gain * 100.0:.1f}% gate). Dump top-30 categorized errors and halt; "
            f"do not autonomously unfreeze audio encoder or invent new LoRA configs."
        ),
    )


def select_pareto_merge(
    *,
    base_english_wer: float,
    ft_target_wer: float,
    ft_english_wer: float,
    ft_checkpoint: str,
    candidates: Sequence[MergeCandidate],
    max_en_degradation_pp: float = DEFAULT_MAX_EN_DEGRADATION_PP,
) -> MergeDecision:
    """Keep full FT if English WER degrades <=1.0 pp; else select Pareto merge over fixed alphas."""
    ft_en_deg_pp = (ft_english_wer - base_english_wer) * 100.0
    if ft_en_deg_pp <= max_en_degradation_pp:
        return MergeDecision(
            merge_triggered=False,
            selected_alpha=1.0,
            selected_checkpoint=ft_checkpoint,
            selected_target_wer=ft_target_wer,
            selected_english_wer=ft_english_wer,
            english_degradation_pp=ft_en_deg_pp,
            satisfies_retention_gate=True,
            reason=(
                f"English WER degradation {ft_en_deg_pp:+.2f} pp <= "
                f"{max_en_degradation_pp:.2f} pp; retaining full fine-tuned checkpoint."
            ),
        )

    allowed = [c for c in candidates if any(abs(c.alpha - a) < 1e-9 for a in MERGE_SWEEP_ALPHAS)]
    if not allowed:
        raise ValueError(
            f"English WER degraded by {ft_en_deg_pp:.2f} pp (> {max_en_degradation_pp:.2f} pp) "
            f"but no merge candidates in {MERGE_SWEEP_ALPHAS} were provided"
        )

    feasible = [
        c for c in allowed if (c.english_wer - base_english_wer) * 100.0 <= max_en_degradation_pp
    ]
    if feasible:
        best = min(feasible, key=lambda c: (c.target_wer, c.english_wer))
        deg_pp = (best.english_wer - base_english_wer) * 100.0
        return MergeDecision(
            merge_triggered=True,
            selected_alpha=best.alpha,
            selected_checkpoint=best.checkpoint_path,
            selected_target_wer=best.target_wer,
            selected_english_wer=best.english_wer,
            english_degradation_pp=deg_pp,
            satisfies_retention_gate=True,
            reason=(
                f"Full FT degraded English WER by {ft_en_deg_pp:+.2f} pp; "
                f"selected Pareto-optimal merge alpha={best.alpha} "
                f"(target WER={best.target_wer:.4f}, English delta={deg_pp:+.2f} pp)."
            ),
        )

    fallback = min(
        allowed,
        key=lambda c: (
            max(0.0, (c.english_wer - base_english_wer) * 100.0 - max_en_degradation_pp),
            c.target_wer,
        ),
    )
    deg_pp = (fallback.english_wer - base_english_wer) * 100.0
    return MergeDecision(
        merge_triggered=True,
        selected_alpha=fallback.alpha,
        selected_checkpoint=fallback.checkpoint_path,
        selected_target_wer=fallback.target_wer,
        selected_english_wer=fallback.english_wer,
        english_degradation_pp=deg_pp,
        satisfies_retention_gate=False,
        reason=(
            f"No merge candidate met English retention <= {max_en_degradation_pp:.2f} pp; "
            f"selected lowest-violation alpha={fallback.alpha} (English delta={deg_pp:+.2f} pp) "
            f"and flagged retention gate violation."
        ),
    )


__all__ = [
    "DEFAULT_MAX_EN_DEGRADATION_PP",
    "DEFAULT_MIN_STAGE3_REL_GAIN",
    "MERGE_SWEEP_ALPHAS",
    "MergeCandidate",
    "MergeDecision",
    "PlateauDecision",
    "evaluate_stage3_plateau",
    "next_oom_config",
    "select_pareto_merge",
]

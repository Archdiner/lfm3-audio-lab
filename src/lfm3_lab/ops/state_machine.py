"""Strict deterministic stage-gate DAG state machine (experiment_state.json)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from lfm3_lab.ops.decision_tree import PlateauDecision, evaluate_stage3_plateau
from lfm3_lab.ops.eval_lock import verify_eval_lock

TrackName = Literal["track1_urdu_asr", "track2_hinglish_asr"]

StageName = Literal[
    "STAGE_0_PREP",
    "STAGE_1_BASELINE",
    "STAGE_2_SMOKE",
    "STAGE_3_FULL_TRAIN",
    "STAGE_4_MERGE_AND_RETENTION",
    "STAGE_5_REPORT",
]

STAGE_ORDER: tuple[StageName, ...] = (
    "STAGE_0_PREP",
    "STAGE_1_BASELINE",
    "STAGE_2_SMOKE",
    "STAGE_3_FULL_TRAIN",
    "STAGE_4_MERGE_AND_RETENTION",
    "STAGE_5_REPORT",
)

STAGE_HOUR_CAPS: Mapping[StageName, float] = {
    "STAGE_0_PREP": 0.0,
    "STAGE_1_BASELINE": 4.0,
    "STAGE_2_SMOKE": 3.0,
    "STAGE_3_FULL_TRAIN": 5.0,
    "STAGE_4_MERGE_AND_RETENTION": 8.0,
    "STAGE_5_REPORT": 0.0,
}

StageStatus = Literal["passed", "failed", "halted_clean_red"]


class StageOrderError(RuntimeError):
    """Raised when attempting to execute a stage out of DAG order or after a halt."""


class StageResult(BaseModel):
    """Machine-readable stage_result.json emitted by every stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: StageName
    status: StageStatus
    started_at: str
    finished_at: str
    gate_passed: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    diagnosis: str | None = None


class ExperimentState(BaseModel):
    """Persistent DAG state stored atomically in experiment_state.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    track: TrackName
    run_id: str = Field(min_length=1)
    eval_lock_path: str = Field(min_length=1)
    completed_stages: tuple[StageName, ...] = ()
    next_stage: StageName | None = "STAGE_0_PREP"
    halted: bool = False
    halt_reason: str | None = None
    stage_result_paths: dict[StageName, str] = Field(default_factory=dict)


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


def check_stage2_smoke_gate(
    *,
    overfit_loss: float,
    reload_parity_max_diff: float,
    baseline_dev_wer: float,
    pilot_dev_wer: float,
    max_overfit_loss: float = 0.1,
    max_parity_diff: float = 1e-4,
    min_relative_wer_gain: float = 0.05,
) -> tuple[bool, str]:
    """Enforce Stage 2 hard gates: overfit <0.1, reload parity <=1e-4, >=5% rel WER gain."""
    failures: list[str] = []
    if overfit_loss >= max_overfit_loss:
        failures.append(f"overfit_loss={overfit_loss:.4f} >= {max_overfit_loss}")
    if reload_parity_max_diff > max_parity_diff:
        failures.append(f"reload_parity_max_diff={reload_parity_max_diff:.6g} > {max_parity_diff}")

    rel_gain = (
        (baseline_dev_wer - pilot_dev_wer) / baseline_dev_wer if baseline_dev_wer > 0.0 else 0.0
    )
    if rel_gain < min_relative_wer_gain:
        failures.append(
            f"pilot relative dev WER gain={rel_gain * 100.0:.2f}% < "
            f"{min_relative_wer_gain * 100.0:.1f}%"
        )

    if failures:
        return False, "Stage 2 hard gate failed: " + "; ".join(failures)
    return True, (
        f"Stage 2 passed (overfit_loss={overfit_loss:.4f}, "
        f"parity_diff={reload_parity_max_diff:.2e}, rel_wer_gain={rel_gain * 100.0:.2f}%)."
    )


def check_stage3_train_gate(
    *,
    baseline_eval_wer: float,
    tuned_eval_wer: float,
) -> PlateauDecision:
    """Enforce Stage 3 hard gate (>=15% relative WER improvement on primary eval)."""
    return evaluate_stage3_plateau(
        baseline_wer=baseline_eval_wer,
        tuned_wer=tuned_eval_wer,
    )


class StageGateController:
    """Deterministic DAG controller enforcing stage order, eval lock, and hard gates."""

    def __init__(self, *, run_dir: Path, repo_root: Path) -> None:
        self._run_dir = run_dir
        self._repo_root = repo_root
        self._state_path = run_dir / "experiment_state.json"

    @property
    def state_path(self) -> Path:
        return self._state_path

    def initialize(
        self,
        *,
        track: TrackName,
        run_id: str,
        eval_lock_path: Path,
    ) -> ExperimentState:
        """Create initial experiment_state.json for a new Track 1 or Track 2 run."""
        state = ExperimentState(
            track=track,
            run_id=run_id,
            eval_lock_path=str(eval_lock_path),
        )
        self._save_state(state)
        return state

    def load_state(self) -> ExperimentState:
        """Load persisted ExperimentState from experiment_state.json."""
        if not self._state_path.is_file():
            raise FileNotFoundError(f"Missing experiment state: {self._state_path}")
        return ExperimentState.model_validate_json(self._state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: ExperimentState) -> None:
        _atomic_write_text(self._state_path, state.model_dump_json(indent=2) + "\n")

    def assert_can_run(self, stage: StageName) -> ExperimentState:
        """Verify DAG order, non-halted status, and immutable eval lock before running a stage."""
        state = self.load_state()
        if state.halted:
            raise StageOrderError(f"Cannot run {stage}: experiment is halted ({state.halt_reason})")
        if state.next_stage != stage:
            raise StageOrderError(
                f"Out-of-order stage execution: requested {stage}, expected {state.next_stage}"
            )
        if stage != "STAGE_0_PREP":
            verify_eval_lock(repo_root=self._repo_root, lock_path=Path(state.eval_lock_path))
        return state

    def record_stage_result(
        self,
        *,
        stage: StageName,
        gate_passed: bool,
        metrics: dict[str, Any],
        artifacts: dict[str, str],
        started_at: str | None = None,
        diagnosis: str | None = None,
        clean_red_stop: bool = False,
    ) -> tuple[ExperimentState, StageResult]:
        """Persist stage_result.json and advance or halt experiment_state.json atomically."""
        state = self.assert_can_run(stage)
        now_iso = datetime.now(UTC).isoformat()

        if gate_passed:
            status: StageStatus = "passed"
        elif clean_red_stop:
            status = "halted_clean_red"
        else:
            status = "failed"

        result = StageResult(
            stage=stage,
            status=status,
            started_at=started_at or now_iso,
            finished_at=now_iso,
            gate_passed=gate_passed,
            metrics=metrics,
            artifacts=artifacts,
            diagnosis=diagnosis,
        )

        result_path = self._run_dir / stage.lower() / "stage_result.json"
        _atomic_write_text(result_path, result.model_dump_json(indent=2) + "\n")

        updated_paths = dict(state.stage_result_paths)
        updated_paths[stage] = str(result_path)

        if gate_passed:
            completed = (*state.completed_stages, stage)
            idx = STAGE_ORDER.index(stage)
            next_stage: StageName | None = (
                STAGE_ORDER[idx + 1] if idx + 1 < len(STAGE_ORDER) else None
            )
            new_state = state.model_copy(
                update={
                    "completed_stages": completed,
                    "next_stage": next_stage,
                    "stage_result_paths": updated_paths,
                }
            )
        else:
            new_state = state.model_copy(
                update={
                    "halted": True,
                    "halt_reason": diagnosis or f"{stage} failed hard gate",
                    "stage_result_paths": updated_paths,
                }
            )

        self._save_state(new_state)
        return new_state, result


__all__ = [
    "STAGE_HOUR_CAPS",
    "STAGE_ORDER",
    "ExperimentState",
    "StageGateController",
    "StageName",
    "StageOrderError",
    "StageResult",
    "StageStatus",
    "TrackName",
    "check_stage2_smoke_gate",
    "check_stage3_train_gate",
]

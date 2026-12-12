"""Stage 5 automated REPORT.md generator with tables, 95% CIs, hashes, and qualitative examples."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import jiwer
from pydantic import BaseModel, ConfigDict

from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.ops.decision_tree import MergeDecision
from lfm3_lab.ops.eval_lock import EvalLock
from lfm3_lab.ops.state_machine import ExperimentState
from lfm3_lab.schemas import EvalReport, ManifestRow, NormalizerVersion


class QualitativeExample(BaseModel):
    """Side-by-side baseline vs fine-tuned utterance example for REPORT.md."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    speaker_group: str
    reference: str
    baseline_hyp: str
    tuned_hyp: str
    baseline_wer: float
    tuned_wer: float
    delta_wer: float


def _utterance_wer(ref: str, hyp: str) -> float:
    ref_words = ref.split()
    if not ref_words:
        return 0.0 if not hyp.split() else 1.0
    out = jiwer.process_words(ref, hyp)
    edits = int(out.substitutions + out.deletions + out.insertions)
    return float(edits) / float(len(ref_words))


def select_qualitative_examples(
    rows: Sequence[ManifestRow],
    baseline_preds: Mapping[str, str],
    tuned_preds: Mapping[str, str],
    *,
    normalizer_version: NormalizerVersion,
    n_wins: int = 10,
    n_misses: int = 5,
) -> tuple[list[QualitativeExample], list[QualitativeExample]]:
    """Select top N wins (largest WER drop) and M honest misses (highest residual tuned WER)."""
    scored: list[QualitativeExample] = []
    for row in rows:
        ref = normalize_text(row.raw_text, normalizer_version)
        b_hyp = normalize_text(baseline_preds[row.id], normalizer_version)
        t_hyp = normalize_text(tuned_preds[row.id], normalizer_version)
        b_wer = _utterance_wer(ref, b_hyp)
        t_wer = _utterance_wer(ref, t_hyp)
        scored.append(
            QualitativeExample(
                id=row.id,
                speaker_group=row.speaker_group,
                reference=ref,
                baseline_hyp=b_hyp,
                tuned_hyp=t_hyp,
                baseline_wer=b_wer,
                tuned_wer=t_wer,
                delta_wer=t_wer - b_wer,
            )
        )

    wins = sorted(
        [ex for ex in scored if ex.delta_wer < 0.0],
        key=lambda ex: (ex.delta_wer, ex.tuned_wer, ex.id),
    )[:n_wins]
    win_ids = {ex.id for ex in wins}

    misses = sorted(
        [ex for ex in scored if ex.tuned_wer > 0.0 and ex.id not in win_ids],
        key=lambda ex: (-ex.tuned_wer, -ex.delta_wer, ex.id),
    )[:n_misses]

    return wins, misses


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def generate_report_markdown(
    *,
    state: ExperimentState,
    eval_lock: EvalLock,
    git_commit: str,
    model_id: str,
    model_revision: str,
    eval_rows_by_label: Mapping[str, EvalReport],
    merge_decision: MergeDecision,
    wins: Sequence[QualitativeExample],
    misses: Sequence[QualitativeExample],
) -> str:
    """Render reproducible Stage 5 REPORT.md with metrics, 95% CIs, hashes, and error examples."""
    lines: list[str] = [
        f"# LFM3-Audio-2B Experiment Report — `{state.track}` (`{state.run_id}`)",
        "",
        "## Provenance & Integrity Locks",
        "",
        f"- **Model**: `{model_id}` @ `{model_revision}`",
        f"- **Git Commit**: `{git_commit}`",
        f"- **Normalizer SHA-256** (`{eval_lock.normalizer_rel_path}`): "
        f"`{eval_lock.normalizer_sha256}`",
        f"- **Metrics SHA-256** (`{eval_lock.metrics_rel_path}`): `{eval_lock.metrics_sha256}`",
        f"- **Completed Stages**: {', '.join(state.completed_stages)}",
        "",
        "### Frozen Eval Manifests",
        "",
        "| Manifest | SHA-256 |",
        "| --- | --- |",
    ]
    for manifest_key, digest in sorted(eval_lock.manifest_sha256s.items()):
        lines.append(f"| `{manifest_key}` | `{digest}` |")

    lines.extend(
        [
            "",
            "## Evaluation Results (Normalized WER / CER with 95% Speaker-Grouped Bootstrap CI)",
            "",
            "| Benchmark | Normalizer | Utterances | Words | WER (%) | 95% CI (%) | CER (%) |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for label, report in eval_rows_by_label.items():
        lines.append(
            f"| {_escape_md(label)} | `{report.normalizer_version}` | "
            f"{report.utterance_count} | {report.word_count} | "
            f"{report.wer * 100.0:.2f} | "
            f"[{report.ci_95_low * 100.0:.2f}, {report.ci_95_high * 100.0:.2f}] | "
            f"{report.cer * 100.0:.2f} |"
        )

    lines.extend(
        [
            "",
            "## English Retention & Weight Merge Decision",
            "",
            f"- **Merge Triggered**: `{merge_decision.merge_triggered}`",
            f"- **Selected Alpha**: `{merge_decision.selected_alpha}`",
            f"- **Selected Checkpoint**: `{merge_decision.selected_checkpoint}`",
            f"- **English WER Delta**: `{merge_decision.english_degradation_pp:+.2f}` pp",
            f"- **Retention Gate Passed**: `{merge_decision.satisfies_retention_gate}`",
            f"- **Rationale**: {merge_decision.reason}",
            "",
            f"## Qualitative Examples — Wins ({len(wins)})",
            "",
            "| ID | Speaker | Reference | Baseline | Fine-Tuned | WER Delta |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for ex in wins:
        lines.append(
            f"| `{ex.id}` | `{ex.speaker_group}` | {_escape_md(ex.reference)} | "
            f"{_escape_md(ex.baseline_hyp)} | {_escape_md(ex.tuned_hyp)} | "
            f"{ex.delta_wer * 100.0:+.1f} pp |"
        )

    lines.extend(
        [
            "",
            f"## Qualitative Examples — Honest Misses ({len(misses)})",
            "",
            "| ID | Speaker | Reference | Baseline | Fine-Tuned | Tuned WER |",
            "| --- | --- | --- | --- | --- | ---: |",
        ]
    )
    for ex in misses:
        lines.append(
            f"| `{ex.id}` | `{ex.speaker_group}` | {_escape_md(ex.reference)} | "
            f"{_escape_md(ex.baseline_hyp)} | {_escape_md(ex.tuned_hyp)} | "
            f"{ex.tuned_wer * 100.0:.1f}% |"
        )

    lines.append("")
    return "\n".join(lines)


def write_report(path: Path, markdown: str) -> None:
    """Write generated REPORT.md to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")


__all__ = [
    "QualitativeExample",
    "generate_report_markdown",
    "select_qualitative_examples",
    "write_report",
]

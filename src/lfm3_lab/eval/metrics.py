"""Frozen ASR WER/CER scoring, speaker-grouped paired bootstrap CIs, and error diagnostics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import jiwer
import numpy as np

from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.schemas import DecodingConfig, EvalReport, ManifestRow, NormalizerVersion

ErrorCategory = Literal["deletion_dominant", "wrong_script", "substitution_dominant"]


@dataclass(frozen=True, slots=True)
class DualASRScores:
    """Corpus WER and CER on both raw and canonically normalized text."""

    raw_wer: float
    raw_cer: float
    norm_wer: float
    norm_cer: float
    utterance_count: int
    word_count: int
    ci_95_low: float
    ci_95_high: float


@dataclass(frozen=True, slots=True)
class PairedBootstrapResult:
    """Speaker-grouped paired bootstrap WER delta (system_b - system_a)."""

    system_a_wer: float
    system_b_wer: float
    delta_wer: float
    ci_95_low: float
    ci_95_high: float
    p_value: float
    n_resamples: int
    speaker_group_count: int


@dataclass(frozen=True, slots=True)
class CategorizedError:
    """Bounded diagnostic entry for Stage 3 plateau error analysis."""

    id: str
    speaker_group: str
    norm_ref: str
    norm_hyp: str
    wer: float
    deletion_rate: float
    substitution_rate: float
    wrong_script: bool
    category: ErrorCategory


def _word_error_counts(reference: str, hypothesis: str) -> tuple[int, int, int, int, int]:
    """Return (edits, ref_words, substitutions, deletions, insertions) for one utterance."""
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if not ref_tokens:
        ins = len(hyp_tokens)
        return ins, 0, 0, 0, ins
    out = jiwer.process_words(reference, hypothesis)
    subs = int(out.substitutions)
    dels = int(out.deletions)
    ins = int(out.insertions)
    return subs + dels + ins, len(ref_tokens), subs, dels, ins


def _corpus_wer_cer(
    references: Sequence[str],
    hypotheses: Sequence[str],
) -> tuple[float, float, int]:
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Reference/hypothesis length mismatch: {len(references)} vs {len(hypotheses)}"
        )
    if not references:
        raise ValueError("Cannot compute WER/CER on an empty sequence")

    total_edits = 0
    total_ref_words = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        edits, ref_words, _, _, _ = _word_error_counts(ref, hyp)
        total_edits += edits
        total_ref_words += ref_words

    wer = float(total_edits) / float(total_ref_words) if total_ref_words > 0 else 0.0

    char_edits = 0
    char_total = 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        if not ref:
            char_edits += len(hyp)
            continue
        char_out = jiwer.process_characters(ref, hyp)
        char_edits += int(char_out.substitutions + char_out.deletions + char_out.insertions)
        char_total += len(ref)

    cer = float(char_edits) / float(char_total) if char_total > 0 else 0.0
    return wer, cer, total_ref_words


def _speaker_group_totals(
    references: Sequence[str],
    hypotheses: Sequence[str],
    speaker_groups: Sequence[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    group_edits: dict[str, int] = defaultdict(int)
    group_words: dict[str, int] = defaultdict(int)
    for ref, hyp, group in zip(references, hypotheses, speaker_groups, strict=True):
        edits, words, _, _, _ = _word_error_counts(ref, hyp)
        group_edits[group] += edits
        group_words[group] += words

    ordered_groups = sorted(group_edits.keys())
    edits_arr = np.array([group_edits[g] for g in ordered_groups], dtype=np.float64)
    words_arr = np.array([group_words[g] for g in ordered_groups], dtype=np.float64)
    return ordered_groups, edits_arr, words_arr


def speaker_grouped_bootstrap_ci(
    references: Sequence[str],
    hypotheses: Sequence[str],
    speaker_groups: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute deterministic 95% bootstrap confidence interval for WER grouped by speaker_group."""
    if not (len(references) == len(hypotheses) == len(speaker_groups)):
        raise ValueError("references, hypotheses, and speaker_groups must have equal length")
    if not references:
        raise ValueError("Cannot compute bootstrap CI on empty inputs")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    groups, edits_arr, words_arr = _speaker_group_totals(references, hypotheses, speaker_groups)
    n_groups = len(groups)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_groups, size=(n_resamples, n_groups))

    sampled_edits = edits_arr[indices].sum(axis=1)
    sampled_words = words_arr[indices].sum(axis=1)
    sampled_wers = np.where(sampled_words > 0.0, sampled_edits / sampled_words, 0.0)

    low, high = np.percentile(sampled_wers, [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap_wer_diff(
    references: Sequence[str],
    hypotheses_a: Sequence[str],
    hypotheses_b: Sequence[str],
    speaker_groups: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> PairedBootstrapResult:
    """Compute paired speaker-grouped 95% bootstrap CI on WER(B) - WER(A)."""
    if not (len(references) == len(hypotheses_a) == len(hypotheses_b) == len(speaker_groups)):
        raise ValueError("All input sequences must have equal length")
    if not references:
        raise ValueError("Cannot run paired bootstrap on empty inputs")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    groups_a, edits_a, words_a = _speaker_group_totals(references, hypotheses_a, speaker_groups)
    groups_b, edits_b, _words_b = _speaker_group_totals(references, hypotheses_b, speaker_groups)
    assert groups_a == groups_b

    total_words = float(words_a.sum())
    wer_a = float(edits_a.sum()) / total_words if total_words > 0.0 else 0.0
    wer_b = float(edits_b.sum()) / total_words if total_words > 0.0 else 0.0
    delta_wer = wer_b - wer_a

    n_groups = len(groups_a)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_groups, size=(n_resamples, n_groups))

    s_words = words_a[indices].sum(axis=1)
    s_wer_a = np.where(s_words > 0.0, edits_a[indices].sum(axis=1) / s_words, 0.0)
    s_wer_b = np.where(s_words > 0.0, edits_b[indices].sum(axis=1) / s_words, 0.0)
    deltas = s_wer_b - s_wer_a

    low, high = np.percentile(deltas, [2.5, 97.5])
    p_value = float(np.mean(deltas >= 0.0)) if delta_wer <= 0.0 else float(np.mean(deltas <= 0.0))

    return PairedBootstrapResult(
        system_a_wer=wer_a,
        system_b_wer=wer_b,
        delta_wer=delta_wer,
        ci_95_low=float(low),
        ci_95_high=float(high),
        p_value=p_value,
        n_resamples=n_resamples,
        speaker_group_count=n_groups,
    )


def evaluate_asr(
    rows: Sequence[ManifestRow],
    predictions_by_id: Mapping[str, str],
    *,
    manifest_sha256: str,
    normalizer_version: NormalizerVersion,
    decoding_config: DecodingConfig,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[EvalReport, DualASRScores]:
    """Score predictions on raw and normalized text and return frozen EvalReport + DualASRScores."""
    if not rows:
        raise ValueError("Cannot evaluate an empty manifest")

    missing = [row.id for row in rows if row.id not in predictions_by_id]
    if missing:
        sample = ", ".join(missing[:5])
        raise KeyError(f"Missing predictions for {len(missing)} utterance(s), e.g.: {sample}")

    raw_refs = [row.raw_text for row in rows]
    raw_hyps = [predictions_by_id[row.id] for row in rows]
    norm_refs = [normalize_text(row.raw_text, normalizer_version) for row in rows]
    norm_hyps = [normalize_text(predictions_by_id[row.id], normalizer_version) for row in rows]
    speakers = [row.speaker_group for row in rows]

    raw_wer, raw_cer, _ = _corpus_wer_cer(raw_refs, raw_hyps)
    norm_wer, norm_cer, norm_word_count = _corpus_wer_cer(norm_refs, norm_hyps)
    ci_low, ci_high = speaker_grouped_bootstrap_ci(
        norm_refs,
        norm_hyps,
        speakers,
        n_resamples=n_resamples,
        seed=seed,
    )

    report = EvalReport(
        manifest_sha256=manifest_sha256,
        normalizer_version=normalizer_version,
        utterance_count=len(rows),
        word_count=norm_word_count,
        wer=norm_wer,
        cer=norm_cer,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        decoding_config=decoding_config,
    )
    scores = DualASRScores(
        raw_wer=raw_wer,
        raw_cer=raw_cer,
        norm_wer=norm_wer,
        norm_cer=norm_cer,
        utterance_count=len(rows),
        word_count=norm_word_count,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
    )
    return report, scores


def _script_family(char: str) -> str | None:
    cp = ord(char)
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F:
        return "arabic"
    if 0x0900 <= cp <= 0x097F:
        return "devanagari"
    if ("a" <= char.lower() <= "z") or (0x00C0 <= cp <= 0x024F):
        return "latin"
    return None


def _is_wrong_script(ref: str, hyp: str) -> bool:
    ref_scripts = {s for ch in ref if (s := _script_family(ch)) is not None}
    hyp_scripts = {s for ch in hyp if (s := _script_family(ch)) is not None}
    if not ref_scripts or not hyp_scripts:
        return False
    return hyp_scripts.isdisjoint(ref_scripts) or not hyp_scripts.issubset(ref_scripts)


def diagnose_top_errors(
    rows: Sequence[ManifestRow],
    predictions_by_id: Mapping[str, str],
    *,
    normalizer_version: NormalizerVersion,
    top_k: int = 30,
) -> list[CategorizedError]:
    """Categorize top-K worst errors by deletion rate vs wrong-script vs substitution."""
    entries: list[CategorizedError] = []
    for row in rows:
        if row.id not in predictions_by_id:
            raise KeyError(f"Missing prediction for utterance id={row.id!r}")
        norm_ref = normalize_text(row.raw_text, normalizer_version)
        norm_hyp = normalize_text(predictions_by_id[row.id], normalizer_version)
        edits, ref_words, subs, dels, _ = _word_error_counts(norm_ref, norm_hyp)
        if edits == 0:
            continue
        denom = float(max(ref_words, 1))
        wer = float(edits) / denom
        del_rate = float(dels) / denom
        sub_rate = float(subs) / denom
        wrong_script = _is_wrong_script(norm_ref, norm_hyp)

        if wrong_script:
            category: ErrorCategory = "wrong_script"
        elif del_rate >= sub_rate and del_rate >= 0.35:
            category = "deletion_dominant"
        else:
            category = "substitution_dominant"

        entries.append(
            CategorizedError(
                id=row.id,
                speaker_group=row.speaker_group,
                norm_ref=norm_ref,
                norm_hyp=norm_hyp,
                wer=wer,
                deletion_rate=del_rate,
                substitution_rate=sub_rate,
                wrong_script=wrong_script,
                category=category,
            )
        )

    entries.sort(key=lambda item: (-item.wer, item.id))
    return entries[:top_k]


__all__ = [
    "CategorizedError",
    "DualASRScores",
    "ErrorCategory",
    "PairedBootstrapResult",
    "diagnose_top_errors",
    "evaluate_asr",
    "paired_bootstrap_wer_diff",
    "speaker_grouped_bootstrap_ci",
]

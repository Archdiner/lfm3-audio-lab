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
    ci_grouping: Literal["speaker", "utterance"] = "speaker",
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
    groups = (
        [row.speaker_group for row in rows]
        if ci_grouping == "speaker"
        else [row.id for row in rows]
    )

    raw_wer, raw_cer, _ = _corpus_wer_cer(raw_refs, raw_hyps)
    norm_wer, norm_cer, norm_word_count = _corpus_wer_cer(norm_refs, norm_hyps)
    ci_low, ci_high = speaker_grouped_bootstrap_ci(
        norm_refs,
        norm_hyps,
        groups,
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


@dataclass(frozen=True, slots=True)
class CodeSwitchingMetrics:
    """Code-switching ASR metrics: overall WER/CER, CS-only WER, Switch-Point WER, and collapse."""

    utterance_count: int
    word_count: int
    overall_wer: float
    overall_cer: float
    overall_ci_95_low: float
    overall_ci_95_high: float
    cs_utterance_count: int
    cs_word_count: int
    cs_wer: float
    cs_cer: float
    cs_ci_95_low: float
    cs_ci_95_high: float
    mono_ar_utterance_count: int
    mono_ar_wer: float
    swer: float
    switch_point_token_count: int
    switch_point_edits: int
    script_collapse_rate: float
    collapsed_total: int
    collapsed_to_arabic_only: int
    collapsed_to_latin_only: int
    collapsed_to_empty: int


def token_script(token: str) -> Literal["arabic", "latin", "other"]:
    """Classify a normalized word token into Arabic, Latin, or other script."""
    has_ar = False
    has_lat = False
    for ch in token:
        fam = _script_family(ch)
        if fam == "arabic":
            has_ar = True
        elif fam == "latin":
            has_lat = True
    if has_ar and not has_lat:
        return "arabic"
    if has_lat and not has_ar:
        return "latin"
    if has_ar:
        return "arabic"
    return "other"


def is_code_switched_text(norm_text: str) -> bool:
    """Return True if normalized text contains both Arabic and Latin word tokens."""
    scripts = {token_script(tok) for tok in norm_text.split()}
    return "arabic" in scripts and "latin" in scripts


def switch_point_indices(ref_tokens: Sequence[str]) -> set[int]:
    """Return reference word indices immediately straddling any Arabic<->Latin transition."""
    scripts = [token_script(tok) for tok in ref_tokens]
    # Track last non-'other' script token so neutral tokens (e.g. digits) do not hide a switch.
    lang_positions: list[tuple[int, Literal["arabic", "latin"]]] = [
        (idx, sc) for idx, sc in enumerate(scripts) if sc in ("arabic", "latin")
    ]
    indices: set[int] = set()
    for pos in range(1, len(lang_positions)):
        prev_idx, prev_sc = lang_positions[pos - 1]
        curr_idx, curr_sc = lang_positions[pos]
        if prev_sc != curr_sc:
            indices.add(prev_idx)
            indices.add(curr_idx)
    return indices


def compute_switch_point_wer(
    norm_references: Sequence[str],
    norm_hypotheses: Sequence[str],
) -> tuple[float, int, int]:
    """Compute Switch-Point WER (SWER) across Arabic<->Latin boundary reference tokens.

    Returns (swer, switch_point_edits, switch_point_token_count).
    An edit (substitution or deletion) is counted if it touches a switch-point reference index;
    an insertion is counted if its reference anchor lies immediately adjacent to a switch-point
    reference index (i.e. ref_start in sp_indices or (ref_start - 1) in sp_indices).
    """
    if len(norm_references) != len(norm_hypotheses):
        raise ValueError(
            "Reference/hypothesis length mismatch: "
            f"{len(norm_references)} vs {len(norm_hypotheses)}"
        )

    total_sp_tokens = 0
    total_sp_edits = 0
    for ref, hyp in zip(norm_references, norm_hypotheses, strict=True):
        ref_tokens = ref.split()
        sp_idx = switch_point_indices(ref_tokens)
        if not sp_idx:
            continue
        total_sp_tokens += len(sp_idx)
        if not hyp.split():
            total_sp_edits += len(sp_idx)
            continue

        aligned = jiwer.process_words(ref, hyp)
        for chunk in aligned.alignments[0]:
            if chunk.type == "equal":
                continue
            if chunk.type in ("substitute", "delete"):
                touched = sum(
                    1 for r_i in range(chunk.ref_start_idx, chunk.ref_end_idx) if r_i in sp_idx
                )
                if touched > 0:
                    if chunk.type == "delete":
                        total_sp_edits += touched
                    else:
                        # Count each touched reference token; if hyp span is longer than ref span,
                        # cap at max(touched, hyp_len) only when entire chunk is switch-point.
                        ref_len = chunk.ref_end_idx - chunk.ref_start_idx
                        hyp_len = chunk.hyp_end_idx - chunk.hyp_start_idx
                        extra_ins = max(0, hyp_len - ref_len) if touched == ref_len else 0
                        total_sp_edits += touched + extra_ins
            elif chunk.type == "insert" and (
                chunk.ref_start_idx in sp_idx or (chunk.ref_start_idx - 1) in sp_idx
            ):
                total_sp_edits += chunk.hyp_end_idx - chunk.hyp_start_idx

    swer = float(total_sp_edits) / float(total_sp_tokens) if total_sp_tokens > 0 else 0.0
    return swer, total_sp_edits, total_sp_tokens


def evaluate_code_switching(
    rows: Sequence[ManifestRow],
    predictions_by_id: Mapping[str, str],
    *,
    normalizer_version: NormalizerVersion = "ar_en_cs_v1",
    ci_grouping: Literal["speaker", "utterance"] = "utterance",
    n_resamples: int = 1000,
    seed: int = 42,
) -> CodeSwitchingMetrics:
    """Compute overall WER, CS-only subset WER, Switch-Point WER, and Script-Collapse Rate."""
    if not rows:
        raise ValueError("Cannot evaluate code-switching metrics on an empty manifest")
    missing = [row.id for row in rows if row.id not in predictions_by_id]
    if missing:
        raise KeyError(f"Missing predictions for {len(missing)} utterance(s), e.g.: {missing[:5]}")

    norm_refs = [normalize_text(row.raw_text, normalizer_version) for row in rows]
    norm_hyps = [normalize_text(predictions_by_id[row.id], normalizer_version) for row in rows]
    groups = (
        [row.speaker_group for row in rows]
        if ci_grouping == "speaker"
        else [row.id for row in rows]
    )

    overall_wer, overall_cer, overall_words = _corpus_wer_cer(norm_refs, norm_hyps)
    overall_lo, overall_hi = speaker_grouped_bootstrap_ci(
        norm_refs, norm_hyps, groups, n_resamples=n_resamples, seed=seed
    )

    cs_refs: list[str] = []
    cs_hyps: list[str] = []
    cs_groups: list[str] = []
    mono_ar_refs: list[str] = []
    mono_ar_hyps: list[str] = []

    collapsed_ar_only = 0
    collapsed_lat_only = 0
    collapsed_empty = 0

    for ref, hyp, grp in zip(norm_refs, norm_hyps, groups, strict=True):
        ref_scripts = {token_script(tok) for tok in ref.split()}
        if "arabic" in ref_scripts and "latin" in ref_scripts:
            cs_refs.append(ref)
            cs_hyps.append(hyp)
            cs_groups.append(grp)
            hyp_scripts = {token_script(tok) for tok in hyp.split()}
            has_ar = "arabic" in hyp_scripts
            has_lat = "latin" in hyp_scripts
            if not (has_ar and has_lat):
                if not hyp.strip():
                    collapsed_empty += 1
                elif has_ar:
                    collapsed_ar_only += 1
                elif has_lat:
                    collapsed_lat_only += 1
                else:
                    collapsed_empty += 1
        elif "arabic" in ref_scripts:
            mono_ar_refs.append(ref)
            mono_ar_hyps.append(hyp)

    if cs_refs:
        cs_wer, cs_cer, cs_words = _corpus_wer_cer(cs_refs, cs_hyps)
        cs_lo, cs_hi = speaker_grouped_bootstrap_ci(
            cs_refs, cs_hyps, cs_groups, n_resamples=n_resamples, seed=seed
        )
        collapsed_total = collapsed_ar_only + collapsed_lat_only + collapsed_empty
        collapse_rate = float(collapsed_total) / float(len(cs_refs))
    else:
        cs_wer, cs_cer, cs_words, cs_lo, cs_hi = 0.0, 0.0, 0, 0.0, 0.0
        collapsed_total = 0
        collapse_rate = 0.0

    mono_ar_wer = _corpus_wer_cer(mono_ar_refs, mono_ar_hyps)[0] if mono_ar_refs else 0.0
    swer, sp_edits, sp_tokens = compute_switch_point_wer(norm_refs, norm_hyps)

    return CodeSwitchingMetrics(
        utterance_count=len(rows),
        word_count=overall_words,
        overall_wer=overall_wer,
        overall_cer=overall_cer,
        overall_ci_95_low=overall_lo,
        overall_ci_95_high=overall_hi,
        cs_utterance_count=len(cs_refs),
        cs_word_count=cs_words,
        cs_wer=cs_wer,
        cs_cer=cs_cer,
        cs_ci_95_low=cs_lo,
        cs_ci_95_high=cs_hi,
        mono_ar_utterance_count=len(mono_ar_refs),
        mono_ar_wer=mono_ar_wer,
        swer=swer,
        switch_point_token_count=sp_tokens,
        switch_point_edits=sp_edits,
        script_collapse_rate=collapse_rate,
        collapsed_total=collapsed_total,
        collapsed_to_arabic_only=collapsed_ar_only,
        collapsed_to_latin_only=collapsed_lat_only,
        collapsed_to_empty=collapsed_empty,
    )


__all__ = [
    "CategorizedError",
    "CodeSwitchingMetrics",
    "DualASRScores",
    "ErrorCategory",
    "PairedBootstrapResult",
    "compute_switch_point_wer",
    "diagnose_top_errors",
    "evaluate_asr",
    "evaluate_code_switching",
    "is_code_switched_text",
    "paired_bootstrap_wer_diff",
    "speaker_grouped_bootstrap_ci",
    "switch_point_indices",
    "token_script",
]

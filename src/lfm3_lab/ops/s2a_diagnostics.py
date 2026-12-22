"""CPU diagnostics for Track 3B: sentence-lineage audit (Step 3) and H2 ASR-vs-tool quadrants.

Both analyses are deterministic, read-only over locked manifests and raw outputs, and never write
SLURP-TN transcripts or slot values to committed JSON files (CC BY-NC-ND 4.0).
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import pyarrow.parquet as pq

from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.data.track3_sources import PART_B_SOURCES, SOURCE_FILES, PartBSource, iter_source_rows
from lfm3_lab.eval.comparators import normalize_ar_v1
from lfm3_lab.eval.slurp_tools import gold_call, grade_slu, normalize_slot_value
from lfm3_lab.ops.s2a_score import PB_SYSTEMS, _paths
from lfm3_lab.ops.track3_prepare import slurp_metadata
from lfm3_lab.ops.track3_score import _read_jsonl

_BRACKET_RE = re.compile(r"\[\s*[^:\]]+?:\s*([^\]]*?)\s*\]")
_BOOTSTRAP_RESAMPLES = 1000
_BOOTSTRAP_SEED = 42


def normalize_en_lineage(text: str) -> str:
    """Case-fold, strip punctuation, and collapse whitespace for English sentence matching."""
    out = unicodedata.normalize("NFC", text).casefold()
    out = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in out)
    return " ".join(out.split())


def strip_slot_brackets(annotation: str) -> str:
    """Convert `[slot : value]` annotations to plain surface text."""
    return _BRACKET_RE.sub(r"\1", annotation)


def slot_value_in_transcript(slot_value: str, transcript: str) -> bool:
    """True when normalized `slot_value` occurs on token boundaries in normalized transcript."""
    norm_val = normalize_slot_value(slot_value)
    if not norm_val:
        return True
    norm_tx = normalize_slot_value(transcript)
    if not norm_tx:
        return False
    return f" {norm_val} " in f" {norm_tx} "


def _normalize_for_wer(text: str, source: PartBSource) -> str:
    if source == "massive_ar":
        return normalize_ar_v1(text)
    if source == "slurp_tn":
        return normalize_text(text, "ar_en_cs_v1")
    return normalize_text(text, "en_v1")


def _speaker_bootstrap_rate(
    values: Sequence[float],
    speakers: Sequence[str],
    *,
    n_resamples: int = _BOOTSTRAP_RESAMPLES,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0, "n_speakers": 0}
    by_spk: dict[str, list[float]] = {}
    for val, spk in zip(values, speakers, strict=True):
        by_spk.setdefault(spk, []).append(float(val))
    spk_keys = sorted(by_spk)
    sums = np.array([sum(by_spk[k]) for k in spk_keys], dtype=float)
    cnts = np.array([len(by_spk[k]) for k in spk_keys], dtype=float)
    mean = float(sums.sum() / cnts.sum())
    if len(spk_keys) == 1:
        return {
            "mean": mean,
            "ci_low": mean,
            "ci_high": mean,
            "n": n,
            "n_speakers": 1,
        }
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(spk_keys), size=(n_resamples, len(spk_keys)))
    samples = sums[picks].sum(axis=1) / cnts[picks].sum(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "mean": mean,
        "ci_low": float(low),
        "ci_high": float(high),
        "n": n,
        "n_speakers": len(spk_keys),
    }


def _speaker_bootstrap_delta(
    a_by_id: Mapping[str, float],
    b_by_id: Mapping[str, float],
    group_of: Mapping[str, str],
    *,
    n_resamples: int = _BOOTSTRAP_RESAMPLES,
    seed: int = _BOOTSTRAP_SEED,
) -> dict[str, Any]:
    common = sorted(set(a_by_id) & set(b_by_id))
    if not common:
        return {
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "p_value": None,
            "n": 0,
        }
    by_spk: dict[str, list[tuple[float, float]]] = {}
    for item_id in common:
        by_spk.setdefault(group_of[item_id], []).append((a_by_id[item_id], b_by_id[item_id]))
    spk_keys = sorted(by_spk)
    diffs = np.array([sum(b - a for a, b in by_spk[k]) for k in spk_keys], dtype=float)
    cnts = np.array([len(by_spk[k]) for k in spk_keys], dtype=float)
    delta = float(diffs.sum() / cnts.sum())
    if len(spk_keys) == 1:
        return {"delta": delta, "ci_low": delta, "ci_high": delta, "p_value": 1.0, "n": len(common)}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(spk_keys), size=(n_resamples, len(spk_keys)))
    samples = diffs[picks].sum(axis=1) / cnts[picks].sum(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    if delta > 0:
        tail = float(np.mean(samples <= 0.0))
    elif delta < 0:
        tail = float(np.mean(samples >= 0.0))
    else:
        tail = 0.5
    return {
        "delta": delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(min(1.0, 2.0 * tail)),
        "n": len(common),
    }


@dataclass(frozen=True, slots=True)
class LineageItem:
    """Sentence-lineage overlap flags for one locked Part B test utterance."""

    item_id: str
    source: PartBSource
    speaker_group: str
    slurp_id: str
    nlub_id: str
    in_train_slurp_id: bool
    in_train_nlub_id: bool
    in_train_en_text: bool
    in_en_speech_lineage: bool
    in_en_text_lineage: bool
    in_ar_speech_lineage: bool

    @property
    def seen_lineage(self) -> bool:
        return self.in_train_slurp_id or self.in_train_nlub_id or self.in_train_en_text


def _extract_train_slurp_id(record: Mapping[str, Any]) -> str | None:
    src = str(record["source"])
    if src not in {"slurp_en_train", "massive_ar_train_115", "massive_ar_dev"}:
        return None
    tail = str(record["id"]).split(":", 2)[2]
    return tail.rsplit("_", 1)[-1]


def _load_slurp_tn_lineage_table() -> dict[int, tuple[str, str]]:
    table = pq.read_table(
        SOURCE_FILES["slurp_tn"][0].local_path(),
        columns=["audio", "eng_slu_annotation"],
    )
    out: dict[int, tuple[str, str]] = {}
    for row_idx, row in enumerate(table.to_pylist()):
        audio = row["audio"]
        assert isinstance(audio, dict)
        slurp_id = str(audio["path"]).split("-", 1)[0]
        eng_text = normalize_en_lineage(strip_slot_brackets(str(row["eng_slu_annotation"])))
        out[row_idx] = (slurp_id, eng_text)
    return out


def compute_lineage_items(repo_root: Path) -> dict[PartBSource, list[LineageItem]]:
    """Map every locked Part B test item against training SLURP IDs, nlub_ids, and English text."""
    track3 = repo_root / "artifacts" / "track3"
    meta_path = slurp_metadata(track3 / "audio")
    meta: dict[str, dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
    nlub_of = {str(k): str(v.get("nlub_id") or "") for k, v in meta.items()}
    en_of = {
        str(k): normalize_en_lineage(str(v.get("sentence_normalised") or ""))
        for k, v in meta.items()
    }

    train_rows = [
        json.loads(line)
        for line in (track3 / "s2a" / "train_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]

    groups = ("en_speech", "en_text", "ar_speech")
    tr_slurp_ids: dict[str, set[str]] = {g: set() for g in groups}
    tr_nlub_ids: dict[str, set[str]] = {g: set() for g in groups}
    tr_en_texts: dict[str, set[str]] = {g: set() for g in groups}

    for row in train_rows:
        sid = _extract_train_slurp_id(row)
        if sid is None:
            continue
        if row["source"] == "slurp_en_train":
            grp = "en_speech" if row["modality"] == "speech" else "en_text"
        else:
            grp = "ar_speech"
        tr_slurp_ids[grp].add(sid)
        if nlub_of.get(sid):
            tr_nlub_ids[grp].add(nlub_of[sid])
        if en_of.get(sid):
            tr_en_texts[grp].add(en_of[sid])
        if row.get("user_text"):
            norm_u = normalize_en_lineage(str(row["user_text"]))
            if norm_u:
                tr_en_texts[grp].add(norm_u)

    all_slurp_ids = set().union(*tr_slurp_ids.values())
    all_nlub_ids = set().union(*tr_nlub_ids.values())
    all_en_texts = set().union(*tr_en_texts.values())

    tn_table = _load_slurp_tn_lineage_table()
    result: dict[PartBSource, list[LineageItem]] = {}
    for source in PART_B_SOURCES:
        manifest = [
            json.loads(line)
            for line in (track3 / "manifests" / f"partb_{source}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        items: list[LineageItem] = []
        for entry in manifest:
            if source == "slurp_tn":
                row_sid, eng = tn_table[int(entry["row_index"])]
            else:
                row_sid = str(entry["item_id"]).rsplit("_", 1)[-1]
                eng = en_of.get(row_sid, "")
            nlub = nlub_of.get(row_sid, "")

            def _hits_group(grp: str, s: str = row_sid, n: str = nlub, e: str = eng) -> bool:
                return (
                    s in tr_slurp_ids[grp]
                    or (bool(n) and n in tr_nlub_ids[grp])
                    or (bool(e) and e in tr_en_texts[grp])
                )

            items.append(
                LineageItem(
                    item_id=str(entry["item_id"]),
                    source=source,
                    speaker_group=str(entry["speaker_group"]),
                    slurp_id=row_sid,
                    nlub_id=nlub,
                    in_train_slurp_id=row_sid in all_slurp_ids,
                    in_train_nlub_id=bool(nlub) and nlub in all_nlub_ids,
                    in_train_en_text=bool(eng) and eng in all_en_texts,
                    in_en_speech_lineage=_hits_group("en_speech"),
                    in_en_text_lineage=_hits_group("en_text"),
                    in_ar_speech_lineage=_hits_group("ar_speech"),
                )
            )
        result[source] = items
    return result


def audit_sentence_lineage(repo_root: Path) -> dict[str, Any]:
    """Compute sentence-lineage overlap counts and seen-vs-unseen accuracy across systems."""
    track3 = repo_root / "artifacts" / "track3"
    run = track3 / "runs" / "s2a-3b"
    raw_dirs = [track3 / "runs" / "diag-3a" / "raw", run / "raw"]
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    metadata = slurp_metadata(track3 / "audio")

    lineage_by_source = compute_lineage_items(repo_root)
    slurp_id_sets = {src: {it.slurp_id for it in items} for src, items in lineage_by_source.items()}

    report: dict[str, Any] = {"sources": {}, "cross_test_slurp_id_overlap": {}}
    for i, src_a in enumerate(PART_B_SOURCES):
        for src_b in PART_B_SOURCES[i + 1 :]:
            shared = slurp_id_sets[src_a] & slurp_id_sets[src_b]
            report["cross_test_slurp_id_overlap"][f"{src_a}__{src_b}"] = len(shared)

    for source in PART_B_SOURCES:
        items = lineage_by_source[source]
        manifest = [
            json.loads(line)
            for line in (track3 / "manifests" / f"partb_{source}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        upstream = {r.item_id: r for r in iter_source_rows(source, slurp_metadata=metadata)}
        golds = {
            m["item_id"]: gold_call(upstream[m["item_id"]].intent, upstream[m["item_id"]].slots)
            for m in manifest
        }
        tools_of = {m["item_id"]: [catalog[n] for n in m["candidate_tools"]] for m in manifest}

        counts = {
            "n_total": len(items),
            "exact_slurp_id": sum(it.in_train_slurp_id for it in items),
            "exact_nlub_id": sum(it.in_train_nlub_id for it in items),
            "exact_en_text": sum(it.in_train_en_text for it in items),
            "seen_lineage": sum(it.seen_lineage for it in items),
            "unseen_lineage": sum(not it.seen_lineage for it in items),
            "seen_via_en_speech": sum(it.in_en_speech_lineage for it in items),
            "seen_via_en_text": sum(it.in_en_text_lineage for it in items),
            "seen_via_ar_speech": sum(it.in_ar_speech_lineage for it in items),
            "seen_item_ids": [it.item_id for it in items if it.seen_lineage],
        }

        systems_out: dict[str, Any] = {}
        for sys_name, stem in PB_SYSTEMS.items():
            paths = _paths(raw_dirs, f"partb_{source}__{stem}.jsonl") or _paths(
                raw_dirs, f"partb_{source}__{stem}__shard*.jsonl"
            )
            if not paths:
                continue
            preds = {k: str(v["text"]) for k, v in _read_jsonl(paths).items()}
            grades = {
                item_id: grade_slu(golds[item_id], preds[item_id], tools_of[item_id])
                for item_id in golds
                if item_id in preds
            }
            subsets = {
                "all": [it for it in items if it.item_id in grades],
                "unseen_lineage": [
                    it for it in items if it.item_id in grades and not it.seen_lineage
                ],
                "seen_lineage": [it for it in items if it.item_id in grades and it.seen_lineage],
            }
            sys_block: dict[str, Any] = {}
            for sub_name, sub_items in subsets.items():
                spks = [it.speaker_group for it in sub_items]
                sys_block[sub_name] = {
                    "tool_accuracy": _speaker_bootstrap_rate(
                        [float(grades[it.item_id].tool_correct) for it in sub_items], spks
                    ),
                    "exact_call": _speaker_bootstrap_rate(
                        [float(grades[it.item_id].exact_call) for it in sub_items], spks
                    ),
                }
            all_tool = sys_block["all"]["tool_accuracy"]["mean"]
            unseen_tool = sys_block["unseen_lineage"]["tool_accuracy"]["mean"]
            all_exact = sys_block["all"]["exact_call"]["mean"]
            unseen_exact = sys_block["unseen_lineage"]["exact_call"]["mean"]
            sys_block["unseen_minus_all_pp"] = {
                "tool_accuracy": (
                    (unseen_tool - all_tool) * 100.0
                    if all_tool is not None and unseen_tool is not None
                    else None
                ),
                "exact_call": (
                    (unseen_exact - all_exact) * 100.0
                    if all_exact is not None and unseen_exact is not None
                    else None
                ),
            }
            systems_out[sys_name] = sys_block

        report["sources"][source] = {
            "counts": counts,
            "systems": systems_out,
        }
    return report


@dataclass(frozen=True, slots=True)
class QuadrantRow:
    """Paired ASR-vs-tool outcome for one utterance."""

    item_id: str
    speaker_group: str
    n_gold_slots: int
    n_slots_in_asr: int
    asr_preserves_all_slots: bool
    asr_wer: float
    tool_correct: bool
    exact_call: bool


def classify_quadrant(asr_ok: bool, outcome_ok: bool) -> str:
    if asr_ok and outcome_ok:
        return "Q1_asr_ok_tool_ok"
    if (not asr_ok) and outcome_ok:
        return "Q2_asr_mangled_tool_ok"
    if asr_ok and (not outcome_ok):
        return "Q3_asr_ok_tool_fail"
    return "Q4_asr_mangled_tool_fail"


def _summarize_quadrants(rows: Sequence[QuadrantRow], *, metric: str) -> dict[str, Any]:
    counts = {
        "Q1_asr_ok_tool_ok": 0,
        "Q2_asr_mangled_tool_ok": 0,
        "Q3_asr_ok_tool_fail": 0,
        "Q4_asr_mangled_tool_fail": 0,
    }
    mangled_vals: list[float] = []
    mangled_spks: list[str] = []
    preserved_vals: list[float] = []
    preserved_spks: list[str] = []
    for r in rows:
        ok = r.tool_correct if metric == "tool_correct" else r.exact_call
        counts[classify_quadrant(r.asr_preserves_all_slots, ok)] += 1
        if r.asr_preserves_all_slots:
            preserved_vals.append(float(ok))
            preserved_spks.append(r.speaker_group)
        else:
            mangled_vals.append(float(ok))
            mangled_spks.append(r.speaker_group)
    total = len(rows)
    return {
        "n": total,
        "counts": counts,
        "rates": {k: (v / total if total else None) for k, v in counts.items()},
        "p_ok_given_asr_slot_preserved": _speaker_bootstrap_rate(preserved_vals, preserved_spks),
        "p_ok_given_asr_slot_mangled": _speaker_bootstrap_rate(mangled_vals, mangled_spks),
    }


def _load_asr_map(paths: Sequence[Path]) -> dict[str, str]:
    rows = _read_jsonl(paths)
    out: dict[str, str] = {}
    for item_id, rec in rows.items():
        text = rec.get("transcript") if "transcript" in rec else rec.get("prediction", "")
        out[item_id] = str(text or "")
    return out


def _compute_asr_corpus_metrics(
    refs: Mapping[str, str],
    hyps: Mapping[str, str],
    group_of: Mapping[str, str],
    source: PartBSource,
) -> dict[str, Any]:
    ids = sorted(set(refs) & set(hyps))
    if not ids:
        return {"n": 0, "wer": None, "cer": None, "ci_low": None, "ci_high": None}
    norm_refs = [_normalize_for_wer(refs[i], source) for i in ids]
    norm_hyps = [_normalize_for_wer(hyps[i], source) or "<empty>" for i in ids]
    wer = float(jiwer.wer(norm_refs, norm_hyps))
    cer = float(jiwer.cer(norm_refs, norm_hyps))
    # Speaker-grouped bootstrap WER
    by_spk: dict[str, list[tuple[int, int]]] = {}
    for i, r_txt, h_txt in zip(ids, norm_refs, norm_hyps, strict=True):
        m = jiwer.process_words(r_txt, h_txt)
        errs = m.substitutions + m.deletions + m.insertions
        by_spk.setdefault(group_of[i], []).append((errs, len(r_txt.split())))
    spk_keys = sorted(by_spk)
    err_arr = np.array([sum(e for e, _ in by_spk[k]) for k in spk_keys], dtype=float)
    wrd_arr = np.array([sum(w for _, w in by_spk[k]) for k in spk_keys], dtype=float)
    rng = np.random.default_rng(_BOOTSTRAP_SEED)
    picks = rng.integers(0, len(spk_keys), size=(_BOOTSTRAP_RESAMPLES, len(spk_keys)))
    samples = err_arr[picks].sum(axis=1) / np.maximum(1.0, wrd_arr[picks].sum(axis=1))
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "n": len(ids),
        "wer": wer,
        "cer": cer,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def score_h2_quadrants(repo_root: Path) -> dict[str, Any]:
    """Compute paired ASR-vs-tool quadrants for H2 on ar-SA, SLURP-TN, and SLURP en."""
    track3 = repo_root / "artifacts" / "track3"
    run = track3 / "runs" / "s2a-3b"
    raw_dirs = [track3 / "runs" / "diag-3a" / "raw", run / "raw"]
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    metadata = slurp_metadata(track3 / "audio")

    asr_patterns: dict[str, str] = {
        "cohere": "asr_{source}.jsonl",
        "lfm3_base": "asr_lfm3_base_{source}.jsonl",
        "lfm3_s2a": "asr_lfm3_s2a_{source}.jsonl",
        "lfm3_t4b": "asr_lfm3_t4b_{source}.jsonl",
    }
    pairings: tuple[tuple[str, str, str], ...] = (
        ("s2a__vs__lfm3_s2a_asr", "s2a", "lfm3_s2a"),
        ("s2a__vs__lfm3_base_asr", "s2a", "lfm3_base"),
        ("s2a__vs__cohere_asr", "s2a", "cohere"),
        ("cascade_ft__vs__cohere_asr", "cascade_ft", "cohere"),
        ("cascade_lfm3__vs__lfm3_base_asr", "cascade_lfm3", "lfm3_base"),
        ("t4b__vs__lfm3_t4b_asr", "t4b", "lfm3_t4b"),
        ("t4b__vs__lfm3_base_asr", "t4b", "lfm3_base"),
    )

    out: dict[str, Any] = {"sources": {}}
    for source in ("massive_ar", "slurp_tn", "slurp_en"):
        manifest = [
            json.loads(line)
            for line in (track3 / "manifests" / f"partb_{source}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        upstream = {r.item_id: r for r in iter_source_rows(source, slurp_metadata=metadata)}
        golds = {
            m["item_id"]: gold_call(upstream[m["item_id"]].intent, upstream[m["item_id"]].slots)
            for m in manifest
        }
        refs = {m["item_id"]: upstream[m["item_id"]].transcript for m in manifest}
        tools_of = {m["item_id"]: [catalog[n] for n in m["candidate_tools"]] for m in manifest}
        group_of = {m["item_id"]: str(m["speaker_group"]) for m in manifest}

        asr_maps: dict[str, dict[str, str]] = {}
        asr_summary: dict[str, Any] = {}
        for asr_name, pat in asr_patterns.items():
            paths = _paths(raw_dirs, pat.format(source=source))
            if not paths:
                continue
            amap = _load_asr_map(paths)
            asr_maps[asr_name] = amap
            slot_bearing_ids = [i for i, g in golds.items() if g.arguments and i in amap]
            preserved_all = [
                float(
                    all(slot_value_in_transcript(v, amap[i]) for v in golds[i].arguments.values())
                )
                for i in slot_bearing_ids
            ]
            slot_hits = sum(
                slot_value_in_transcript(v, amap[i])
                for i in slot_bearing_ids
                for v in golds[i].arguments.values()
            )
            slot_total = sum(len(golds[i].arguments) for i in slot_bearing_ids)
            asr_summary[asr_name] = {
                **_compute_asr_corpus_metrics(refs, amap, group_of, source),
                "n_slot_bearing": len(slot_bearing_ids),
                "slot_value_recall_in_asr": (slot_hits / slot_total if slot_total else None),
                "all_slots_preserved_in_asr": _speaker_bootstrap_rate(
                    preserved_all, [group_of[i] for i in slot_bearing_ids]
                ),
            }

        tool_grades: dict[str, dict[str, Any]] = {}
        for sys_name, stem in PB_SYSTEMS.items():
            paths = _paths(raw_dirs, f"partb_{source}__{stem}.jsonl") or _paths(
                raw_dirs, f"partb_{source}__{stem}__shard*.jsonl"
            )
            if not paths:
                continue
            preds = {k: str(v["text"]) for k, v in _read_jsonl(paths).items()}
            tool_grades[sys_name] = {
                i: grade_slu(golds[i], preds[i], tools_of[i]) for i in golds if i in preds
            }

        pair_blocks: dict[str, Any] = {}
        pair_rows_by_key: dict[str, list[QuadrantRow]] = {}
        for key, tool_sys, asr_sys in pairings:
            if tool_sys not in tool_grades or asr_sys not in asr_maps:
                continue
            amap = asr_maps[asr_sys]
            tmap = tool_grades[tool_sys]
            rows: list[QuadrantRow] = []
            for item_id in sorted(set(amap) & set(tmap)):
                gold_args = golds[item_id].arguments
                n_slots = len(gold_args)
                n_in = sum(slot_value_in_transcript(v, amap[item_id]) for v in gold_args.values())
                ref_n = _normalize_for_wer(refs[item_id], source)
                hyp_n = _normalize_for_wer(amap[item_id], source) or "<empty>"
                utt_wer = float(jiwer.wer(ref_n, hyp_n)) if ref_n else 0.0
                rows.append(
                    QuadrantRow(
                        item_id=item_id,
                        speaker_group=group_of[item_id],
                        n_gold_slots=n_slots,
                        n_slots_in_asr=n_in,
                        asr_preserves_all_slots=(n_in == n_slots),
                        asr_wer=utt_wer,
                        tool_correct=bool(tmap[item_id].tool_correct),
                        exact_call=bool(tmap[item_id].exact_call),
                    )
                )
            pair_rows_by_key[key] = rows
            slot_bearing = [r for r in rows if r.n_gold_slots >= 1]
            slot_free = [r for r in rows if r.n_gold_slots == 0]
            # Filler-only error split on slot-bearing items: WER > 0 yet all gold slots preserved!
            filler_only_err = [
                r for r in slot_bearing if r.asr_preserves_all_slots and r.asr_wer > 0.0
            ]
            perfect_asr = [
                r for r in slot_bearing if r.asr_preserves_all_slots and r.asr_wer == 0.0
            ]
            mangled_slot = [r for r in slot_bearing if not r.asr_preserves_all_slots]
            pair_blocks[key] = {
                "tool_system": tool_sys,
                "asr_system": asr_sys,
                "n_all": len(rows),
                "n_slot_bearing": len(slot_bearing),
                "n_slot_free": len(slot_free),
                "slot_bearing_tool_quadrants": _summarize_quadrants(
                    slot_bearing, metric="tool_correct"
                ),
                "slot_bearing_exact_quadrants": _summarize_quadrants(
                    slot_bearing, metric="exact_call"
                ),
                "slot_bearing_error_decomposition": {
                    "perfect_asr_n": len(perfect_asr),
                    "perfect_asr_tool_acc": _speaker_bootstrap_rate(
                        [float(r.tool_correct) for r in perfect_asr],
                        [r.speaker_group for r in perfect_asr],
                    ),
                    "filler_only_asr_err_n": len(filler_only_err),
                    "filler_only_asr_err_tool_acc": _speaker_bootstrap_rate(
                        [float(r.tool_correct) for r in filler_only_err],
                        [r.speaker_group for r in filler_only_err],
                    ),
                    "slot_mangled_asr_err_n": len(mangled_slot),
                    "slot_mangled_asr_err_tool_acc": _speaker_bootstrap_rate(
                        [float(r.tool_correct) for r in mangled_slot],
                        [r.speaker_group for r in mangled_slot],
                    ),
                    "slot_mangled_asr_err_exact_acc": _speaker_bootstrap_rate(
                        [float(r.exact_call) for r in mangled_slot],
                        [r.speaker_group for r in mangled_slot],
                    ),
                },
                "slot_free_tool_acc": _speaker_bootstrap_rate(
                    [float(r.tool_correct) for r in slot_free],
                    [r.speaker_group for r in slot_free],
                ),
                "slot_free_wer_gt0_tool_acc": _speaker_bootstrap_rate(
                    [float(r.tool_correct) for r in slot_free if r.asr_wer > 0.0],
                    [r.speaker_group for r in slot_free if r.asr_wer > 0.0],
                ),
            }

        # Paired comparison on identical mangled-slot subsets (s2a vs cascade_ft / cascade_lfm3).
        paired_mangled_comparisons: dict[str, Any] = {}
        if (
            "s2a__vs__cohere_asr" in pair_rows_by_key
            and "cascade_ft__vs__cohere_asr" in pair_rows_by_key
        ):
            s2a_c = {
                r.item_id: r
                for r in pair_rows_by_key["s2a__vs__cohere_asr"]
                if r.n_gold_slots >= 1 and not r.asr_preserves_all_slots
            }
            cft_c = {
                r.item_id: r
                for r in pair_rows_by_key["cascade_ft__vs__cohere_asr"]
                if r.n_gold_slots >= 1 and not r.asr_preserves_all_slots
            }
            paired_mangled_comparisons["s2a_minus_cascade_ft_on_cohere_slot_mangled"] = {
                "tool_correct": _speaker_bootstrap_delta(
                    {k: float(v.tool_correct) for k, v in cft_c.items()},
                    {k: float(v.tool_correct) for k, v in s2a_c.items()},
                    group_of,
                ),
                "exact_call": _speaker_bootstrap_delta(
                    {k: float(v.exact_call) for k, v in cft_c.items()},
                    {k: float(v.exact_call) for k, v in s2a_c.items()},
                    group_of,
                ),
            }
        if (
            "s2a__vs__lfm3_base_asr" in pair_rows_by_key
            and "cascade_lfm3__vs__lfm3_base_asr" in pair_rows_by_key
        ):
            s2a_b = {
                r.item_id: r
                for r in pair_rows_by_key["s2a__vs__lfm3_base_asr"]
                if r.n_gold_slots >= 1 and not r.asr_preserves_all_slots
            }
            clf_b = {
                r.item_id: r
                for r in pair_rows_by_key["cascade_lfm3__vs__lfm3_base_asr"]
                if r.n_gold_slots >= 1 and not r.asr_preserves_all_slots
            }
            paired_mangled_comparisons["s2a_minus_cascade_lfm3_on_lfm3_base_slot_mangled"] = {
                "tool_correct": _speaker_bootstrap_delta(
                    {k: float(v.tool_correct) for k, v in clf_b.items()},
                    {k: float(v.tool_correct) for k, v in s2a_b.items()},
                    group_of,
                ),
                "exact_call": _speaker_bootstrap_delta(
                    {k: float(v.exact_call) for k, v in clf_b.items()},
                    {k: float(v.exact_call) for k, v in s2a_b.items()},
                    group_of,
                ),
            }

        out["sources"][source] = {
            "asr_metrics": asr_summary,
            "pairings": pair_blocks,
            "paired_mangled_comparisons": paired_mangled_comparisons,
        }
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("lineage", "quadrants"))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    payload = audit_sentence_lineage(root) if args.cmd == "lineage" else score_h2_quadrants(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

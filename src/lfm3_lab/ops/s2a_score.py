"""Score s2a-3b against base, Track 2A Arm A and the cascade with the unchanged diag-3a grader.

Baseline outputs come from the diag-3a run directory; s2a outputs from the s2a-3b run directory.
Writes `summary.json` and `examples.jsonl` (gitignored; it quotes transcripts) to the s2a run dir.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jiwer
import numpy as np
import pyarrow.parquet as pq

from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.data.track3_sources import PART_B_SOURCES, iter_source_rows
from lfm3_lab.eval.audiofc_grade import grade_audiofc
from lfm3_lab.eval.slurp_tools import gold_call, grade_slu
from lfm3_lab.eval.tool_xml import parse_tool_output
from lfm3_lab.ops.track3_prepare import AUDIOFC_PARQUET, slurp_metadata
from lfm3_lab.ops.track3_score import (
    AUDIOFC_METRICS,
    AUDIOFC_ROW_COLUMNS,
    SLU_METRICS,
    Metric,
    _deltas,
    _metric_block,
    _read_jsonl,
)

ARABIC = re.compile("[؀-ۿ]")
AFC_SYSTEMS = {"base": "base_default", "arm_a": "arm_a", "s2a": "s2a"}
PB_SYSTEMS = {
    "oracle": "oracle",
    "cascade": "cascade",
    "base": "native_base_default",
    "arm_a": "native_arm_a",
    "s2a": "native_s2a",
}
COMPARE_TO = ("base", "arm_a", "cascade")

AFC_EXTRA: dict[str, Metric] = {
    "clarification_gate_pass": lambda g: (
        float(g.local_gate_pass) if g.task == "clarification_required" else None
    ),
    "sequential_gate_pass": lambda g: (
        float(g.local_gate_pass) if g.task == "sequential_dependent_calls" else None
    ),
}


def _paths(raw_dirs: Sequence[Path], pattern: str) -> list[Path]:
    return sorted(p for d in raw_dirs for p in d.glob(pattern))


def score_audiofc(raw_dirs: Sequence[Path], track3: Path) -> dict[str, Any]:
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    table = pq.read_table(AUDIOFC_PARQUET.local_path(), columns=AUDIOFC_ROW_COLUMNS)
    rows = {r["id"]: r for r in table.to_pylist() if r["id"] in set(ids)}
    metrics = {**AUDIOFC_METRICS, **AFC_EXTRA}
    group_of = {i: i for i in ids}
    grades: dict[str, dict[str, Any]] = {}
    for name, stem in AFC_SYSTEMS.items():
        records = _read_jsonl(_paths(raw_dirs, f"audiofc__{stem}__shard*.jsonl"))
        if records:
            grades[name] = {i: grade_audiofc(rows[i], records[i]) for i in ids if i in records}
    out: dict[str, Any] = {"systems": {}, "deltas": {}}
    for name, g in grades.items():
        out["systems"][name] = {**_metric_block(g, group_of, metrics), "n": len(g)}
    if "s2a" in grades:
        for ref in ("base", "arm_a"):
            if ref in grades:
                out["deltas"][f"s2a_minus_{ref}"] = _deltas(
                    grades[ref], grades["s2a"], group_of, metrics
                )
    return out


def _slot_details(
    gold: Any, text: str, tools: Sequence[Mapping[str, Any]], tool_ok: bool
) -> dict[str, float | None]:
    parsed = parse_tool_output(text, tools)
    pred: dict[str, str] = {}
    for call in parsed.calls:
        for k, v in call.arguments.items():
            if isinstance(v, str) and v.strip():
                pred.setdefault(k, v)
    arabic_gold = [k for k, v in gold.arguments.items() if ARABIC.search(v)]
    return {
        "arabic_script_all": (
            float(all(k in pred and ARABIC.search(pred[k]) is not None for k in arabic_gold))
            if arabic_gold
            else None
        ),
        "slot_omission": (
            sum(k not in pred for k in gold.arguments) / len(gold.arguments)
            if tool_ok and gold.arguments
            else None
        ),
    }


def score_part_b(
    raw_dirs: Sequence[Path], track3: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    metadata = slurp_metadata(track3 / "audio")
    out: dict[str, Any] = {}
    examples: list[dict[str, Any]] = []
    for source in PART_B_SOURCES:
        manifest = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        upstream = {r.item_id: r for r in iter_source_rows(source, slurp_metadata=metadata)}
        golds = {
            m["item_id"]: gold_call(upstream[m["item_id"]].intent, upstream[m["item_id"]].slots)
            for m in manifest
        }
        tools_of = {m["item_id"]: [catalog[n] for n in m["candidate_tools"]] for m in manifest}
        group_of = {m["item_id"]: m["speaker_group"] for m in manifest}
        texts: dict[str, dict[str, str]] = {}
        for name, stem in PB_SYSTEMS.items():
            paths = _paths(raw_dirs, f"partb_{source}__{stem}.jsonl") or _paths(
                raw_dirs, f"partb_{source}__{stem}__shard*.jsonl"
            )
            if paths:
                texts[name] = {k: str(v["text"]) for k, v in _read_jsonl(paths).items()}
        per: dict[str, dict[str, dict[str, Any]]] = {}
        for name, t in texts.items():
            per[name] = {}
            for i in golds:
                if i not in t:
                    continue
                g = grade_slu(golds[i], t[i], tools_of[i])
                per[name][i] = {
                    **asdict(g),
                    **_slot_details(golds[i], t[i], tools_of[i], g.tool_correct),
                }
        metrics: dict[str, Metric] = {
            **{k: _wrap(fn) for k, fn in SLU_METRICS.items()},
            "arabic_script_all": lambda d: d["arabic_script_all"],
            "slot_omission": lambda d: d["slot_omission"],
        }
        block: dict[str, Any] = {"systems": {}, "deltas": {}}
        for name, items in per.items():
            block["systems"][name] = {**_metric_block(items, group_of, metrics), "n": len(items)}
        if "s2a" in per:
            for ref in COMPARE_TO:
                if ref in per:
                    block["deltas"][f"s2a_minus_{ref}"] = _deltas(
                        per[ref], per["s2a"], group_of, metrics
                    )
        out[source] = block
        for i in golds:
            if all(i in per.get(s, {}) for s in ("base", "cascade", "s2a")):
                examples.append(
                    {
                        "id": i,
                        "source": source,
                        "transcript": upstream[i].transcript,
                        "gold": {"name": golds[i].name, "arguments": golds[i].arguments},
                        "outputs": {s: texts[s][i] for s in ("base", "cascade", "s2a")},
                        "exact": {s: per[s][i]["exact_call"] for s in ("base", "cascade", "s2a")},
                        "tool": {s: per[s][i]["tool_correct"] for s in ("base", "cascade", "s2a")},
                    }
                )
    return out, examples


def _wrap(metric: Metric) -> Metric:
    return lambda d: metric(_Row(d))


class _Row:
    """Attribute view over a graded-item dict, so the diag-3a metric lambdas apply unchanged."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        return self._data[name]


def score_canary(canary_dir: Path, manifest: Path, n: int) -> dict[str, Any]:
    rows = load_manifest_jsonl(manifest)[:n]
    systems: dict[str, list[tuple[int, int, str]]] = {}
    out: dict[str, Any] = {"systems": {}, "deltas": {}}
    for system in ("base", "arm_a", "s2a"):
        path = canary_dir / f"librispeech_canary__{system}.jsonl"
        if not path.exists():
            continue
        preds = {k: v["prediction"] for k, v in _read_jsonl([path]).items()}
        triples = []
        for row in rows:
            ref = normalize_text(row.canonical_text, "en_v1")
            hyp = normalize_text(preds.get(row.id, ""), "en_v1")
            m = jiwer.process_words(ref, hyp or "<empty>")
            triples.append(
                (m.substitutions + m.deletions + m.insertions, len(ref.split()), row.speaker_group)
            )
        systems[system] = triples
        refs = [normalize_text(r.canonical_text, "en_v1") for r in rows]
        hyps = [normalize_text(preds.get(r.id, ""), "en_v1") or "<empty>" for r in rows]
        out["systems"][system] = {
            "wer": sum(e for e, _, _ in triples) / sum(w for _, w, _ in triples),
            "cer": jiwer.cer(refs, hyps),
            "n": len(rows),
        }
    if "s2a" in systems:
        for ref in ("base", "arm_a"):
            if ref in systems:
                out["deltas"][f"s2a_minus_{ref}"] = _paired_wer(systems[ref], systems["s2a"])
    return out


def _paired_wer(
    a: Sequence[tuple[int, int, str]], b: Sequence[tuple[int, int, str]]
) -> dict[str, float]:
    speakers = sorted({g for _, _, g in a})
    index = {s: i for i, s in enumerate(speakers)}
    ea, eb, words = (np.zeros(len(speakers)) for _ in range(3))
    for (xa, w, g), (xb, _, _) in zip(a, b, strict=True):
        ea[index[g]] += xa
        eb[index[g]] += xb
        words[index[g]] += w
    picks = np.random.default_rng(42).integers(0, len(speakers), size=(1000, len(speakers)))
    deltas = (eb[picks].sum(1) - ea[picks].sum(1)) / words[picks].sum(1)
    delta = float((eb.sum() - ea.sum()) / words.sum())
    tail = np.mean(deltas <= 0) if delta > 0 else np.mean(deltas >= 0)
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {
        "delta": delta,
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": float(min(1.0, 2 * tail)),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.repo_root
    track3 = root / "artifacts" / "track3"
    run = track3 / "runs" / "s2a-3b"
    raw_dirs = [track3 / "runs" / "diag-3a" / "raw", run / "raw"]
    part_b, examples = score_part_b(raw_dirs, track3)
    summary = {
        "audiofc": score_audiofc(raw_dirs, track3),
        "part_b": part_b,
        "canary": score_canary(
            run / "canary", root / "artifacts/urdu/manifests/librispeech_test_clean.jsonl", 500
        ),
    }
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run / "examples.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8"
    )
    print(
        json.dumps({k: v.get("systems", v) for k, v in summary.items() if k != "part_b"}, indent=1)[
            :3000
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

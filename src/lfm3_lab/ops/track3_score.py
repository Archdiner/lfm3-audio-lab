"""Score diag-3a raw outputs: per-system metrics, paired bootstrap deltas, failure candidates.

Writes `summary.json` (committed) and `failure_candidates.jsonl` (gitignored, it quotes
transcripts) into the run directory.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jiwer
import pyarrow.parquet as pq

from lfm3_lab.data.track3_sources import PART_B_SOURCES, iter_source_rows
from lfm3_lab.eval.audiofc_grade import AudioFcGrade, grade_audiofc
from lfm3_lab.eval.slurp_tools import (
    SluGrade,
    call_sha256,
    gold_call,
    grade_slu,
    normalize_slot_value,
)
from lfm3_lab.eval.track3_stats import paired_delta, rate_ci
from lfm3_lab.ops.track3_prepare import AUDIOFC_PARQUET, slurp_metadata

AUDIOFC_SYSTEMS = ("base_default", "base_clarify", "arm_a", "urdu")
AUDIOFC_ROW_COLUMNS = [
    "id",
    "task",
    "domain",
    "context",
    "turns",
    "tools",
    "tool_sets",
    "expected_outputs",
    "mock_world",
    "user_audio_turn_ids",
]
PART_B_SYSTEMS = ("oracle", "cascade", "native_base_default", "native_arm_a")


def _read_jsonl(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line:
                record = json.loads(line)
                out[record["id"]] = record
    return out


def _ci(values: Sequence[float], groups: Sequence[str]) -> dict[str, Any] | None:
    return asdict(rate_ci(values, groups)) if values else None


Metric = Callable[[Any], float | None]


def _metric_block(
    grades: Mapping[str, Any], group_of: Mapping[str, str], metrics: Mapping[str, Metric]
) -> dict[str, Any]:
    block: dict[str, Any] = {}
    for name, metric in metrics.items():
        pairs = [(metric(g), group_of[i]) for i, g in grades.items()]
        kept = [(v, grp) for v, grp in pairs if v is not None]
        block[name] = _ci([v for v, _ in kept], [grp for _, grp in kept])
    return block


def _deltas(
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    group_of: Mapping[str, str],
    metrics: Mapping[str, Metric],
) -> dict[str, Any]:
    shared = sorted(set(a) & set(b))
    out: dict[str, Any] = {}
    for name, metric in metrics.items():
        rows = [(metric(a[i]), metric(b[i]), group_of[i]) for i in shared]
        kept = [(x, y, g) for x, y, g in rows if x is not None and y is not None]
        if kept:
            out[name] = asdict(
                paired_delta(
                    [x for x, _, _ in kept], [y for _, y, _ in kept], [g for _, _, g in kept]
                )
            )
    return out


AUDIOFC_METRICS: dict[str, Metric] = {
    "local_gate_pass": lambda g: float(g.local_gate_pass),
    "decision_accuracy": lambda g: float(g.decision_correct),
    "abstention_accuracy": lambda g: float(g.decision_correct) if g.abstention_expected else None,
    "false_abstention_rate": lambda g: (
        None if g.abstention_expected else float(not g.predicted_call)
    ),
    "structured_args_all_exact": lambda g: (
        float(g.structured_correct == g.structured_total) if g.structured_total else None
    ),
    "numeric_args_all_exact": lambda g: (
        float(g.numeric_correct == g.numeric_total) if g.numeric_total else None
    ),
    "negation_local_gate_pass": lambda g: float(g.local_gate_pass) if g.negation_case else None,
}


def score_audiofc(
    raw: Path, track3: Path
) -> tuple[dict[str, Any], dict[str, dict[str, AudioFcGrade]]]:
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    table = pq.read_table(AUDIOFC_PARQUET.local_path(), columns=AUDIOFC_ROW_COLUMNS)
    rows = {r["id"]: r for r in table.to_pylist() if r["id"] in set(ids)}
    group_of = {i: i for i in ids}
    grades: dict[str, dict[str, AudioFcGrade]] = {}
    summary: dict[str, Any] = {"systems": {}, "deltas_vs_base_default": {}, "by_task": {}}
    for system in AUDIOFC_SYSTEMS:
        records = _read_jsonl(sorted(raw.glob(f"audiofc__{system}__shard*.jsonl")))
        if not records:
            continue
        grades[system] = {i: grade_audiofc(rows[i], records[i]) for i in ids if i in records}
        events = [
            e["response"]["generation_meta"]
            for i in grades[system]
            for e in records[i]["generation_meta"]["interaction"]["events"]
        ]
        block = _metric_block(grades[system], group_of, AUDIOFC_METRICS)
        block["n_scenarios"] = len(grades[system])
        block["n_generations"] = len(events)
        block["n_truncated"] = sum(m.get("finish_reason") == "length" for m in events)
        block["n_malformed"] = sum(bool(m.get("invalid_tool_calls")) for m in events)
        summary["systems"][system] = block
        by_task: dict[str, list[float]] = defaultdict(list)
        for grade in grades[system].values():
            by_task[grade.task].append(float(grade.local_gate_pass))
        summary["by_task"][system] = {t: sum(v) / len(v) for t, v in sorted(by_task.items())}
    if "base_default" in grades:
        for system, system_grades in grades.items():
            if system != "base_default":
                summary["deltas_vs_base_default"][system] = _deltas(
                    grades["base_default"], system_grades, group_of, AUDIOFC_METRICS
                )
    return summary, grades


SLU_METRICS: dict[str, Metric] = {
    "tool_accuracy": lambda g: float(g.tool_correct),
    "exact_call": lambda g: float(g.exact_call),
    "parse_ok": lambda g: float(g.parse_ok),
    "numeric_slots_all_exact": lambda g: (
        float(g.numeric_correct == g.numeric_total) if g.numeric_total else None
    ),
    "negative_polarity_tool_accuracy": lambda g: (
        float(g.tool_correct) if g.negative_polarity else None
    ),
}
PART_B_COMPARISONS = (
    ("oracle", "cascade"),
    ("oracle", "native_base_default"),
    ("cascade", "native_base_default"),
    ("native_base_default", "native_arm_a"),
)


def _slot_f1(grades: Sequence[SluGrade]) -> float:
    tp = sum(g.slot_tp for g in grades)
    fp = sum(g.slot_fp for g in grades)
    fn = sum(g.slot_fn for g in grades)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def _raw_text(record: Mapping[str, Any]) -> str:
    return str(record["text"])


def score_part_b(raw: Path, track3: Path, out_dir: Path) -> dict[str, Any]:
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    metadata = slurp_metadata(track3 / "audio")
    summary: dict[str, Any] = {}
    candidates: list[dict[str, Any]] = []
    for source in PART_B_SOURCES:
        manifest = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        upstream = {r.item_id: r for r in iter_source_rows(source, slurp_metadata=metadata)}
        golds = {}
        for item in manifest:
            row = upstream[item["item_id"]]
            call = gold_call(row.intent, row.slots)
            if "gold_call_sha256" in item and call_sha256(call) != item["gold_call_sha256"]:
                raise RuntimeError(f"gold drift for {item['item_id']}")
            golds[item["item_id"]] = call
        group_of = {m["item_id"]: m["speaker_group"] for m in manifest}
        tools_of = {m["item_id"]: [catalog[n] for n in m["candidate_tools"]] for m in manifest}
        outputs: dict[str, dict[str, dict[str, Any]]] = {}
        for system in PART_B_SYSTEMS:
            paths = sorted(raw.glob(f"partb_{source}__{system}.jsonl")) or sorted(
                raw.glob(f"partb_{source}__{system}__shard*.jsonl")
            )
            if paths:
                outputs[system] = _read_jsonl(paths)
        grades = {
            system: {
                i: grade_slu(golds[i], _raw_text(rec[i]), tools_of[i]) for i in golds if i in rec
            }
            for system, rec in outputs.items()
        }
        block: dict[str, Any] = {"systems": {}, "deltas": {}}
        for system, g in grades.items():
            entry = _metric_block(g, group_of, SLU_METRICS)
            entry["slot_micro_f1"] = _slot_f1(list(g.values()))
            entry["n_items"] = len(g)
            entry["n_truncated"] = sum(bool(outputs[system][i].get("truncated")) for i in g)
            block["systems"][system] = entry
        for a, b in PART_B_COMPARISONS:
            if a in grades and b in grades:
                block["deltas"][f"{b}_minus_{a}"] = _deltas(
                    grades[a], grades[b], group_of, SLU_METRICS
                )
        asr_path = raw / f"asr_{source}.jsonl"
        if asr_path.exists():
            asr = {k: v["transcript"] for k, v in _read_jsonl([asr_path]).items()}
            refs = [normalize_slot_value(upstream[i].transcript) for i in golds if i in asr]
            hyps = [normalize_slot_value(asr[i]) or "<empty>" for i in golds if i in asr]
            block["cascade_asr"] = {
                "wer_slot_norm_v1": jiwer.wer(refs, hyps),
                "cer_slot_norm_v1": jiwer.cer(refs, hyps),
                "n": len(refs),
            }
        else:
            asr = {}
        summary[source] = block
        for i, gold in golds.items():
            per = {s: grades[s][i] for s in grades if i in grades[s]}
            if len({g.exact_call for g in per.values()}) > 1:
                candidates.append(
                    {
                        "id": i,
                        "source": source,
                        "gold": {"name": gold.name, "arguments": gold.arguments},
                        "transcript": upstream[i].transcript,
                        "asr": asr.get(i),
                        "outputs": {s: _raw_text(outputs[s][i]) for s in per},
                        "exact": {s: g.exact_call for s, g in per.items()},
                        "errors": {s: g.error for s, g in per.items()},
                    }
                )
    (out_dir / "failure_candidates.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/track3/runs/diag-3a"))
    args = parser.parse_args(argv)
    track3 = args.repo_root / "artifacts" / "track3"
    run_dir = args.repo_root / args.run_dir
    raw = run_dir / "raw"
    audiofc, _ = score_audiofc(raw, track3)
    part_b = score_part_b(raw, track3, run_dir)
    summary = {"audiofc": audiofc, "part_b": part_b}
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["audiofc"].get("systems", {}), indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

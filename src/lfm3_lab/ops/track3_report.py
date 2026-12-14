"""Render a diag-3a ``summary.json`` (see ``track3_score``) as Markdown tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

Json = dict[str, Any]

AUDIOFC_SYSTEMS = ("base_default", "base_clarify", "arm_a", "urdu")
AUDIOFC_COLUMNS = (
    "local_gate_pass",
    "decision_accuracy",
    "abstention_accuracy",
    "false_abstention_rate",
    "structured_args_all_exact",
    "numeric_args_all_exact",
    "negation_local_gate_pass",
)
AUDIOFC_DELTA_METRICS = (
    "local_gate_pass",
    "abstention_accuracy",
    "false_abstention_rate",
    "structured_args_all_exact",
    "negation_local_gate_pass",
)
PART_B_SOURCES = (
    ("slurp_en", "SLURP en"),
    ("massive_ar", "Speech-MASSIVE ar-SA"),
    ("slurp_tn", "SLURP-TN"),
)
PART_B_SYSTEMS = ("oracle", "cascade", "native_base_default", "native_arm_a")
PART_B_COLUMNS = (
    "tool_accuracy",
    "exact_call",
    "slot_micro_f1",
    "numeric_slots_all_exact",
    "negative_polarity_tool_accuracy",
    "parse_ok",
)
PART_B_DELTA_METRICS = ("tool_accuracy", "exact_call")
DASH = "\u2013"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _signed(x: float) -> str:
    s = f"{100 * x:+.1f}"
    return s.replace("-", "\u2212")


def _ci_cell(ci: Any) -> str:
    if not isinstance(ci, dict) or ci.get("rate") is None:
        return DASH
    return f"{_pct(ci['rate'])} [{_pct(ci['ci_low'])}, {_pct(ci['ci_high'])}]"


def _point_cell(x: Any) -> str:
    return DASH if x is None else _pct(x)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _delta_row(label: list[str], d: Any) -> list[str]:
    if not isinstance(d, dict) or d.get("delta") is None:
        return [*label, DASH, DASH, DASH, DASH]
    lo, hi = d["ci_low"], d["ci_high"]
    mark = " ✓" if lo > 0 or hi < 0 else ""
    return [
        *label,
        _signed(d["delta"]) + mark,
        f"[{_signed(lo)}, {_signed(hi)}]",
        f"{d['p_value']:.3f}",
        str(d.get("n_items", DASH)),
    ]


def _ordered(present: dict[str, Any], preferred: tuple[str, ...]) -> list[str]:
    return [s for s in preferred if s in present]


def _audiofc_headline(systems: Json) -> list[str]:
    names = _ordered(systems, AUDIOFC_SYSTEMS)
    if not names:
        return []
    cols = [c for c in AUDIOFC_COLUMNS if any(c in systems[s] for s in names)]
    rows = [
        [s]
        + [_ci_cell(systems[s].get(c)) for c in cols]
        + [str(systems[s].get(k, DASH)) for k in ("n_scenarios", "n_truncated", "n_malformed")]
        for s in names
    ]
    header = ["system", *cols, "n", "truncated", "malformed"]
    return ["### AudioFC headline", "", *_table(header, rows), ""]


def _audiofc_deltas(deltas: Json) -> list[str]:
    rows: list[list[str]] = []
    for s in _ordered(deltas, AUDIOFC_SYSTEMS):
        for m in AUDIOFC_DELTA_METRICS:
            if m in deltas[s]:
                rows.append(_delta_row([s, m], deltas[s][m]))
    if not rows:
        return []
    header = ["system", "metric", "Δ (pp)", "95% CI", "p", "n"]
    return ["### AudioFC deltas vs base_default", "", *_table(header, rows), ""]


def _audiofc_by_task(by_task: Json) -> list[str]:
    names = _ordered(by_task, AUDIOFC_SYSTEMS)
    tasks = sorted({t for s in names for t in by_task[s]})
    if not names or not tasks:
        return []
    rows = [[t] + [_point_cell(by_task[s].get(t)) for s in names] for t in tasks]
    return ["### AudioFC by-task local_gate_pass", "", *_table(["task", *names], rows), ""]


def _part_b_source(source: str, title: str, block: Json) -> list[str]:
    systems = block.get("systems", {})
    names = _ordered(systems, PART_B_SYSTEMS)
    if not names:
        return []
    cols = [c for c in PART_B_COLUMNS if any(c in systems[s] for s in names)]
    rows = []
    for s in names:
        cells = [
            _point_cell(systems[s].get(c)) if c == "slot_micro_f1" else _ci_cell(systems[s].get(c))
            for c in cols
        ]
        rows.append([s, *cells, str(systems[s].get("n_items", DASH))])
    out = [f"### Part B: {title}", "", *_table(["system", *cols, "n"], rows), ""]
    asr = block.get("cascade_asr")
    if isinstance(asr, dict):
        parts = []
        for key, label in (("wer_slot_norm_v1", "WER"), ("cer_slot_norm_v1", "CER")):
            if asr.get(key) is not None:
                parts.append(f"{label} {_pct(asr[key])}%")
        if parts:
            n = f" (n={asr['n']})" if "n" in asr else ""
            out += ["Cascade ASR: " + ", ".join(parts) + n, ""]
    return out


def _part_b_deltas(part_b: Json) -> list[str]:
    rows: list[list[str]] = []
    for source, title in PART_B_SOURCES:
        for key, per_metric in part_b.get(source, {}).get("deltas", {}).items():
            for m in PART_B_DELTA_METRICS:
                if m in per_metric:
                    rows.append(_delta_row([title, key, m], per_metric[m]))
    if not rows:
        return []
    header = ["source", "comparison", "metric", "Δ (pp)", "95% CI", "p", "n"]
    return ["### Part B deltas", "", *_table(header, rows), ""]


def render_tables(summary: Json) -> str:
    audiofc = summary.get("audiofc") or {}
    part_b = summary.get("part_b") or {}
    lines: list[str] = []
    lines += _audiofc_headline(audiofc.get("systems", {}))
    lines += _audiofc_deltas(audiofc.get("deltas_vs_base_default", {}))
    lines += _audiofc_by_task(audiofc.get("by_task", {}))
    for source, title in PART_B_SOURCES:
        if source in part_b:
            lines += _part_b_source(source, title, part_b[source])
    lines += _part_b_deltas(part_b)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m lfm3_lab.ops.track3_report path/to/summary.json", file=sys.stderr)
        return 2
    sys.stdout.write(render_tables(json.loads(Path(args[0]).read_text())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

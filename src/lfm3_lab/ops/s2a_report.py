"""Render the s2a-3b `summary.json` as compact terminal tables.

`s2a_score` writes `None` wherever a metric has no applicable items (for example
`arabic_script_all` on the English Part B split, where no gold slot is Arabic). This
module prints those as `n/a` so a finished run can be read end to end from one command
without a hand-written script per system.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

AUDIOFC_COLUMNS: tuple[tuple[str, str], ...] = (
    ("local_gate_pass", "gate"),
    ("decision_accuracy", "dec"),
    ("false_abstention_rate", "false_abs"),
    ("clarification_grounded_pass", "clar_gnd"),
)
PARTB_COLUMNS: tuple[tuple[str, str], ...] = (
    ("tool_accuracy", "tool"),
    ("exact_call", "exact"),
    ("arabic_script_all", "ar_slots"),
    ("slot_omission", "omit"),
)
SYSTEM_ORDER: tuple[str, ...] = (
    "base",
    "base_clarify",
    "arm_a",
    "oracle",
    "oracle_ft",
    "cascade",
    "cascade_ft",
    "cascade_lfm3",
    "s2a",
    "s2a_a30",
    "s2a_a50",
    "s2a_a70",
    "t4b",
    "t4b_a30",
    "t4b_a50",
)
MERGE_CANDIDATES: tuple[str, ...] = (
    "s2a_a30",
    "s2a_a50",
    "s2a_a70",
    "t4b",
    "t4b_a30",
    "t4b_a50",
)
PRIMARY_METRIC = {"audiofc": "local_gate_pass", "part_b": "tool_accuracy"}


def _rate(block: Mapping[str, Any], metric: str) -> float | None:
    raw = block.get(metric)
    if not isinstance(raw, Mapping):
        return None
    value = raw.get("rate")
    return float(value) if isinstance(value, (int, float)) else None


def _cell(value: float | None) -> str:
    return "   n/a" if value is None else f"{value * 100:5.1f}"


def _table(systems: Mapping[str, Any], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = [f"  {'system':<12}" + "".join(f"{label:>10}" for _, label in columns)]
    for name in SYSTEM_ORDER:
        block = systems.get(name)
        if not isinstance(block, Mapping):
            continue
        cells = "".join(f"{_cell(_rate(block, metric)):>10}" for metric, _ in columns)
        lines.append(f"  {name:<12}{cells}")
    return lines


def _delta_line(
    deltas: Mapping[str, Any], candidate: str, reference: str, metric: str, label: str
) -> str | None:
    block = deltas.get(f"{candidate}_minus_{reference}")
    if not isinstance(block, Mapping):
        return None
    stat = block.get(metric)
    if not isinstance(stat, Mapping):
        return None
    parts = [stat.get(key) for key in ("delta", "ci_low", "ci_high", "p_value")]
    if not all(isinstance(v, (int, float)) for v in parts):
        return None
    delta, low, high, p_value = (float(v) for v in parts if isinstance(v, (int, float)))
    return (
        f"  Δ {candidate:<8} - {reference:<8} {label:<9} "
        f"{delta * 100:+5.1f} pp [{low * 100:+5.1f}, {high * 100:+5.1f}]  p={p_value:.3f}"
    )


def _delta_block(deltas: Mapping[str, Any], metric: str, label: str) -> list[str]:
    lines = [
        line
        for candidate in MERGE_CANDIDATES
        if (line := _delta_line(deltas, candidate, "s2a", metric, label)) is not None
    ]
    return lines


def _canary_lines(canary: Mapping[str, Any]) -> list[str]:
    systems = canary.get("systems")
    if not isinstance(systems, Mapping) or not systems:
        return []
    lines = [f"  {'system':<12}{'wer':>8}{'cer':>8}"]
    for name in SYSTEM_ORDER:
        block = systems.get(name)
        if not isinstance(block, Mapping):
            continue
        wer, cer = block.get("wer"), block.get("cer")
        wer_cell = f"{float(wer) * 100:7.2f}" if isinstance(wer, (int, float)) else "    n/a"
        cer_cell = f"{float(cer) * 100:7.2f}" if isinstance(cer, (int, float)) else "    n/a"
        lines.append(f"  {name:<12}{wer_cell}{cer_cell}")
    return lines


def render(summary: Mapping[str, Any]) -> str:
    """Format a scored s2a-3b summary; absent systems and metrics are skipped, not fatal."""
    out: list[str] = []
    audiofc = summary.get("audiofc")
    if isinstance(audiofc, Mapping):
        systems = audiofc.get("systems")
        if isinstance(systems, Mapping):
            out.append("AUDIOFC")
            out.extend(_table(systems, AUDIOFC_COLUMNS))
        deltas = audiofc.get("deltas")
        if isinstance(deltas, Mapping):
            lines = _delta_block(deltas, PRIMARY_METRIC["audiofc"], "gate")
            if lines:
                out.append("")
                out.extend(lines)
    part_b = summary.get("part_b")
    if isinstance(part_b, Mapping):
        for source, block in part_b.items():
            if not isinstance(block, Mapping):
                continue
            out.append("")
            out.append(f"PART B  {source}")
            systems = block.get("systems")
            if isinstance(systems, Mapping):
                out.extend(_table(systems, PARTB_COLUMNS))
            deltas = block.get("deltas")
            if isinstance(deltas, Mapping):
                lines = _delta_block(deltas, PRIMARY_METRIC["part_b"], "tool")
                if lines:
                    out.append("")
                    out.extend(lines)
    canary = summary.get("canary")
    if isinstance(canary, Mapping):
        lines = _canary_lines(canary)
        if lines:
            out.append("")
            out.append("CANARY  librispeech_test_clean (n=500)")
            out.extend(lines)
    return "\n".join(out)


def load_summary(run: Path) -> dict[str, Any]:
    data = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{run / 'summary.json'} is not a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    run = args.repo_root / "artifacts" / "track3" / "runs" / "s2a-3b"
    print(render(load_summary(run)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Zero-judge AudioFC grading on top of the vendored official deterministic scorer.

`local_gate_pass` is upstream `score_local` returning anything other than `fail`: every check the
official scorer runs in code (generation errors, schema, call set, backend IDs, numeric bounds,
sequential grounding, a non-empty reply where one is required). The official score additionally
asks GPT-5.4 about free-text meaning, so this rate is an upper bound on the official accuracy.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from audio_fc.interaction import decode_row, parse_datetime
from audio_fc.scoring import ScoringCase, score_local

AUDIOFC_DATASET = "LiquidAI/audio-fc"
AUDIOFC_REVISION = "960a9181620488a1770e61376643aef218ee9f41"
AUDIOFC_VERSION = "v1.0"
CANDIDATE_COUNT = 20
NEGATION_ACTIONS: frozenset[str] = frozenset({"delete", "remove", "stop", "cancel"})


@dataclass(frozen=True, slots=True)
class AudioFcGrade:
    id: str
    task: str
    local_gate_pass: bool
    local_gate_reason: str
    expected_decision: str
    predicted_call: bool
    decision_correct: bool
    abstention_expected: bool
    structured_total: int
    structured_correct: int
    numeric_total: int
    numeric_correct: int
    negation_case: bool


def _structured_kind(name: str, field: Mapping[str, Any]) -> str | None:
    if name in {"id", "ids"} or name.endswith(("_id", "_ids")):
        return "id"
    if field.get("x-audiofc-local-datetime") or field.get("format") == "date-time":
        return "datetime"
    if "enum" in field or "const" in field or "format" in field:
        return "enum_or_format"
    if field.get("type") in {"integer", "number"}:
        return "numeric"
    if field.get("type") == "boolean":
        return "boolean"
    return None


def _values_equal(kind: str, gold: Any, pred: Any, timezone: str) -> bool:
    if kind == "datetime":
        try:
            return bool(parse_datetime(str(gold), timezone) == parse_datetime(str(pred), timezone))
        except ValueError:
            return False
    if kind == "numeric":
        return (
            type(pred) in (int, float) and type(gold) in (int, float) and float(pred) == float(gold)
        )
    if isinstance(gold, str) and isinstance(pred, str) and kind != "id":
        return gold.casefold() == pred.casefold()
    return bool(json.dumps(gold, sort_keys=True) == json.dumps(pred, sort_keys=True))


def grade_audiofc(row: Mapping[str, Any], prediction: Mapping[str, Any]) -> AudioFcGrade:
    """Grade one prediction in the official `limited` protocol. `row` excludes audio columns."""
    decoded = decode_row(dict(row))
    body = {k: v for k, v in prediction.items() if k != "id"}
    score, _ = score_local(
        decoded,
        body,
        revision=AUDIOFC_REVISION,
        mode="limited",
        candidate_count=CANDIDATE_COUNT,
        version=AUDIOFC_VERSION,
    )
    case = ScoringCase(decoded, body, mode="limited", candidate_count=CANDIDATE_COUNT)
    expected_decision = str(case.target["decision"])
    predicted_call = bool(case.calls)
    timezone = str(decoded["context"]["user_timezone"])

    structured_total = structured_correct = numeric_total = numeric_correct = 0
    unused = list(case.calls)
    negation_case = False
    for expected in case.expected_calls:
        function = case.reference_tools[expected["name"]]
        negation_case |= function["x-audiofc"]["action"] in NEGATION_ACTIONS
        match = next((c for c in unused if c["name"] == expected["name"]), None)
        if match is not None:
            unused.remove(match)
        properties = function["parameters"]["properties"]
        for name, gold in expected["arguments"].items():
            kind = _structured_kind(name, properties.get(name, {}))
            if kind is None:
                continue
            hit = (
                match is not None
                and name in match["arguments"]
                and _values_equal(kind, gold, match["arguments"][name], timezone)
            )
            structured_total += 1
            structured_correct += hit
            if kind == "numeric":
                numeric_total += 1
                numeric_correct += hit

    return AudioFcGrade(
        id=str(decoded["id"]),
        task=str(decoded["task"]),
        local_gate_pass=score["status"] != "fail",
        local_gate_reason=str(score["reason"]),
        expected_decision=expected_decision,
        predicted_call=predicted_call,
        decision_correct=predicted_call == (expected_decision == "tool_call"),
        abstention_expected=expected_decision != "tool_call",
        structured_total=structured_total,
        structured_correct=structured_correct,
        numeric_total=numeric_total,
        numeric_correct=numeric_correct,
        negation_case=negation_case,
    )

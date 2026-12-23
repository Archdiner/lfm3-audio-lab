"""CPU-only contract tests for the Track 3 tool-call parser, SLURP grader, AudioFC grader, stats."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from lfm3_lab.eval.audiofc_grade import AudioFcGrade, grade_audiofc
from lfm3_lab.eval.slurp_tools import (
    CANDIDATE_TOOL_COUNT,
    build_tool_catalog,
    call_sha256,
    candidate_tool_names,
    gold_call,
    grade_slu,
    normalize_slot_value,
    parse_bracket_annotation,
    parse_slurp_slot_list,
)
from lfm3_lab.eval.tool_xml import ToolCall, parse_tool_output, schema_errors
from lfm3_lab.eval.track3_stats import paired_delta, rate_ci

REPO = Path(__file__).resolve().parents[1]
AUDIOFC_PARQUET = (
    Path.home()
    / ".cache/huggingface/hub/datasets--LiquidAI--audio-fc/snapshots"
    / "960a9181620488a1770e61376643aef218ee9f41/data/v1.0.parquet"
)
AUDIOFC_COLUMNS = [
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


def _tool(
    name: str, properties: dict[str, Any], required: list[str] | None = None
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


ALARM = _tool(
    "set_alarm",
    {
        "hour": {"type": "integer"},
        "label": {"type": "string"},
        "repeat": {"type": "boolean"},
    },
    ["hour"],
)
NOTE = _tool("add_note", {"text": {"type": "string"}})
TOOLS = [ALARM, NOTE]


def _xml(name: str, params: dict[str, str]) -> str:
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params.items())
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


# ---------------------------------------------------------------- tool_xml


def test_single_call_coerces_int_string_and_bool() -> None:
    text = _xml("set_alarm", {"hour": "7", "label": "gym", "repeat": "true"})
    parsed = parse_tool_output(text, TOOLS)
    assert parsed.ok and parsed.reply is None
    assert parsed.calls == (ToolCall("set_alarm", {"hour": 7, "label": "gym", "repeat": True}),)
    assert type(parsed.calls[0].arguments["hour"]) is int


def test_numeric_looking_value_stays_string_when_schema_is_string() -> None:
    parsed = parse_tool_output(_xml("add_note", {"text": "123"}), TOOLS)
    assert parsed.calls[0].arguments == {"text": "123"}
    # Same body for an integer parameter is decoded.
    parsed_int = parse_tool_output(_xml("set_alarm", {"hour": "123"}), TOOLS)
    assert parsed_int.calls[0].arguments == {"hour": 123}


def test_non_json_value_kept_as_raw_string() -> None:
    parsed = parse_tool_output(_xml("add_note", {"text": "buy milk"}), TOOLS)
    assert parsed.calls[0].arguments == {"text": "buy milk"}


def test_two_parallel_calls_with_surrounding_reply() -> None:
    text = "Sure.\n" + _xml("set_alarm", {"hour": "6"}) + "\n" + _xml("add_note", {"text": "hi"})
    parsed = parse_tool_output(text, TOOLS)
    assert parsed.ok
    assert [c.name for c in parsed.calls] == ["set_alarm", "add_note"]
    assert parsed.reply == "Sure."


def test_plain_text_reply_has_no_calls() -> None:
    parsed = parse_tool_output("  Which time do you want?  ", TOOLS)
    assert parsed.ok and parsed.calls == () and parsed.reply == "Which time do you want?"


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n<function=set_alarm>\n<parameter=hour>\n7\n</parameter>\n</function>\n",
        "Here you go <parameter=hour>\n7\n</parameter>",
        _xml("set_alarm", {"hour": "7"}).replace(
            "</function>", "<parameter=hour>\n8\n</parameter>\n</function>"
        ),
        "<tool_call>\n<function=set_alarm>\n<parameter=hour>\n7\n</parameter>\n"
        "garbage\n<parameter=label>\nx\n</parameter>\n</function>\n</tool_call>",
    ],
    ids=["unclosed", "stray_parameter", "duplicate_key", "garbage_between"],
)
def test_malformed_output_sets_error_and_drops_all_calls(text: str) -> None:
    parsed = parse_tool_output(text, TOOLS)
    assert parsed.error
    assert not parsed.ok
    assert parsed.calls == ()
    assert parsed.reply is None


def test_malformed_second_call_discards_valid_first_call() -> None:
    text = _xml("set_alarm", {"hour": "7"}) + "\n<tool_call>\n<function=add_note>"
    parsed = parse_tool_output(text, TOOLS)
    assert parsed.error and parsed.calls == ()


def test_schema_errors_flag_unoffered_tool_missing_and_extra_property() -> None:
    errors = schema_errors([ToolCall("fly_to_moon", {})], TOOLS)
    assert errors == ["Tool was not offered: fly_to_moon"]

    missing = schema_errors([ToolCall("set_alarm", {"label": "x"})], TOOLS)
    assert len(missing) == 1 and "hour" in missing[0] and "required" in missing[0]

    extra = schema_errors([ToolCall("set_alarm", {"hour": 1, "volume": 3})], TOOLS)
    assert len(extra) == 1 and "volume" in extra[0]

    wrong_type = schema_errors([ToolCall("set_alarm", {"hour": "seven"})], TOOLS)
    assert len(wrong_type) == 1

    assert schema_errors([ToolCall("set_alarm", {"hour": 1})], TOOLS) == []


# ---------------------------------------------------------------- slurp_tools


def test_parse_bracket_annotation() -> None:
    slots = parse_bracket_annotation("wake me at [time : seven am] [date : tomorrow]")
    assert slots == (("time", "seven am"), ("date", "tomorrow"))
    assert parse_bracket_annotation("no slots here") == ()


def test_parse_slurp_slot_list_splits_on_first_equals() -> None:
    assert parse_slurp_slot_list(["date=tuesday", "event_name=a=b"]) == (
        ("date", "tuesday"),
        ("event_name", "a=b"),
    )


def test_gold_call_validates_intent_and_slots() -> None:
    call = gold_call("alarm_set", (("time", "seven am"),))
    assert call == ToolCall("alarm_set", {"time": "seven am"})
    with pytest.raises(ValueError, match="ontology"):
        gold_call("not_an_intent", ())
    with pytest.raises(ValueError, match="Repeated"):
        gold_call("alarm_set", (("time", "a"), ("time", "b")))


def test_call_sha256_stable_and_argument_order_independent() -> None:
    a = ToolCall("alarm_set", {"time": "7", "date": "monday"})
    b = ToolCall("alarm_set", {"date": "monday", "time": "7"})
    assert call_sha256(a) == call_sha256(b) == call_sha256(a)
    assert len(call_sha256(a)) == 64
    assert call_sha256(a) != call_sha256(ToolCall("alarm_set", {"time": "8", "date": "monday"}))
    assert call_sha256(a) != call_sha256(ToolCall("alarm_query", a.arguments))


def test_build_tool_catalog_shape() -> None:
    catalog = build_tool_catalog({"alarm_set": ["time", "date", "time"]})
    assert len(catalog) == 59
    params = catalog["alarm_set"]["function"]["parameters"]
    assert set(params["properties"]) == {"date", "time"}
    assert all(p["type"] == "string" for p in params["properties"].values())
    assert params["additionalProperties"] is False
    for tool in catalog.values():
        assert tool["function"]["parameters"]["additionalProperties"] is False
    assert catalog["alarm_query"]["function"]["parameters"]["properties"] == {}
    with pytest.raises(ValueError, match="ontology"):
        build_tool_catalog({"alarm_set": ["bogus_slot"]})


NAMES = sorted(build_tool_catalog({}))


def test_candidate_tool_names_contract() -> None:
    names = candidate_tool_names("item-1", "iot_hue_lightoff", NAMES)
    assert len(names) == CANDIDATE_TOOL_COUNT == 15
    assert len(set(names)) == 15
    assert set(names) <= set(NAMES)
    assert "iot_hue_lightoff" in names
    siblings = {n for n in NAMES if n.startswith("iot_")}
    assert {"iot_hue_lighton", "iot_wemo_off", "iot_coffee"} <= siblings
    assert siblings <= set(names)


def test_candidate_tool_names_deterministic_and_key_dependent() -> None:
    first = candidate_tool_names("k1", "alarm_set", NAMES)
    assert first == candidate_tool_names("k1", "alarm_set", NAMES)
    others = [candidate_tool_names(f"k{i}", "alarm_set", NAMES) for i in range(2, 6)]
    assert any(o != first for o in others)
    assert any(set(o) != set(first) for o in others)


@pytest.mark.parametrize("value", ["Ãlef", "٣ pm", "Hello, World!", "أَهْلاً  ـــ", "  x  "])
def test_normalize_slot_value_idempotent(value: str) -> None:
    once = normalize_slot_value(value)
    assert normalize_slot_value(once) == once


def test_normalize_slot_value_arabic_and_latin_rules() -> None:
    assert normalize_slot_value("أحمد") == "احمد"
    assert normalize_slot_value("إ") == "ا"  # noqa: RUF001
    assert normalize_slot_value("آ") == "ا"  # noqa: RUF001
    assert normalize_slot_value("ى") == "ي"
    assert normalize_slot_value("مدرسة") == "مدرسه"
    # tashkeel and tatweel stripped
    assert normalize_slot_value("مُحَمّد") == "محمد"
    assert normalize_slot_value("مــحمد") == "محمد"
    # Arabic-Indic digit
    assert normalize_slot_value("٣") == "3"
    assert normalize_slot_value("۵ pm") == "5 pm"  # noqa: RUF001
    # Latin casefold and punctuation to spaces
    assert normalize_slot_value("Hello") == "hello"
    assert normalize_slot_value("a.b,c-d!") == "a b c d"
    assert normalize_slot_value("  Rock   AND\troll ") == "rock and roll"


CATALOG = build_tool_catalog(
    {
        "iot_hue_lightoff": ["house_place", "color_type"],
        "iot_hue_lighton": ["house_place"],
        "alarm_set": ["time", "date"],
    }
)
SLU_TOOLS = list(CATALOG.values())
GOLD_OFF = ToolCall("iot_hue_lightoff", {"house_place": "kitchen"})


def test_grade_slu_exact_gold() -> None:
    grade = grade_slu(GOLD_OFF, _xml("iot_hue_lightoff", {"house_place": "kitchen"}), SLU_TOOLS)
    assert grade.parse_ok and grade.schema_valid and grade.n_calls == 1
    assert grade.tool_correct and grade.exact_call
    assert (grade.slot_tp, grade.slot_fp, grade.slot_fn) == (1, 0, 0)
    assert grade.error is None
    assert grade.pred_name == "iot_hue_lightoff"


def test_grade_slu_value_case_and_punctuation_insensitive() -> None:
    raw = _xml("iot_hue_lightoff", {"house_place": "Kitchen!"})
    grade = grade_slu(GOLD_OFF, raw, SLU_TOOLS)
    assert grade.exact_call and grade.slot_tp == 1


def test_grade_slu_wrong_sibling_tool() -> None:
    raw = _xml("iot_hue_lighton", {"house_place": "kitchen"})
    grade = grade_slu(GOLD_OFF, raw, SLU_TOOLS)
    assert not grade.tool_correct and not grade.exact_call
    assert grade.negative_polarity is True
    assert grade.error == "Wrong tool iot_hue_lighton."
    assert grade.pred_name == "iot_hue_lighton"


def test_grade_slu_positive_gold_is_not_negative_polarity() -> None:
    gold = ToolCall("iot_hue_lighton", {})
    grade = grade_slu(gold, _xml("iot_hue_lighton", {}), SLU_TOOLS)
    assert grade.exact_call and grade.negative_polarity is False


def test_grade_slu_extra_slot_is_false_positive() -> None:
    raw = _xml("iot_hue_lightoff", {"house_place": "kitchen", "color_type": "red"})
    grade = grade_slu(GOLD_OFF, raw, SLU_TOOLS)
    assert grade.tool_correct and not grade.exact_call
    assert grade.slot_fp == 1 and grade.slot_tp == 1 and grade.slot_fn == 0
    assert grade.error == "Argument mismatch."


def test_grade_slu_missing_slot_is_false_negative() -> None:
    grade = grade_slu(GOLD_OFF, _xml("iot_hue_lightoff", {}), SLU_TOOLS)
    assert grade.tool_correct and not grade.exact_call
    assert (grade.slot_tp, grade.slot_fp, grade.slot_fn) == (0, 0, 1)


def test_grade_slu_two_calls_is_not_tool_correct() -> None:
    raw = _xml("iot_hue_lightoff", {"house_place": "kitchen"}) * 2
    grade = grade_slu(GOLD_OFF, raw, SLU_TOOLS)
    assert grade.n_calls == 2
    assert not grade.tool_correct and not grade.exact_call
    assert grade.pred_name is None
    assert grade.error == "2 calls instead of one."


def test_grade_slu_numeric_counts_for_time_slot() -> None:
    gold = ToolCall("alarm_set", {"time": "seven am", "date": "tomorrow"})
    good = grade_slu(gold, _xml("alarm_set", {"time": "Seven AM", "date": "today"}), SLU_TOOLS)
    assert good.numeric_total == 2
    assert good.numeric_correct == 1
    wrong_tool = grade_slu(gold, _xml("iot_hue_lighton", {}), SLU_TOOLS)
    assert wrong_tool.numeric_total == 2 and wrong_tool.numeric_correct == 0
    non_numeric = grade_slu(GOLD_OFF, _xml("iot_hue_lightoff", {}), SLU_TOOLS)
    assert non_numeric.numeric_total == 0


def test_grade_slu_no_call_and_malformed() -> None:
    grade = grade_slu(GOLD_OFF, "I turned the lights off.", SLU_TOOLS)
    assert grade.n_calls == 0 and grade.error == "No tool call."
    assert not grade.tool_correct and grade.parse_ok
    bad = grade_slu(GOLD_OFF, "<tool_call>\n<function=iot_hue_lightoff>", SLU_TOOLS)
    assert not bad.parse_ok and not bad.schema_valid and bad.error


def test_grade_slu_schema_invalid_extra_property() -> None:
    raw = _xml("iot_hue_lighton", {"color_type": "red"})
    grade = grade_slu(ToolCall("iot_hue_lighton", {}), raw, SLU_TOOLS)
    assert grade.parse_ok and not grade.schema_valid


# ---------------------------------------------------------------- audiofc_grade


def pred(calls: list[dict[str, Any]], text: str | None) -> dict[str, Any]:
    resp = {
        "calls": [
            {"name": c["name"], "arguments": c["arguments"], "id": f"afc{i:06d}"}
            for i, c in enumerate(calls)
        ],
        "response_text": text,
        "generation_meta": {"finish_reason": "stop"},
    }
    return {
        "id": "x",
        **resp,
        "generation_meta": {
            "finish_reason": "stop",
            "interaction": {
                "mode": "continued",
                "sequential": False,
                "events": [{"response": resp, "results": []}],
                "stop_reason": "assistant_reply",
                "error": None,
                "call_count": len(calls),
                "call_limit": 5,
            },
        },
    }


def _audiofc_row(task: str, *, with_structured: bool = False) -> dict[str, Any]:
    if not AUDIOFC_PARQUET.exists():
        pytest.skip("AudioFC parquet is not cached")
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = pq.read_table(AUDIOFC_PARQUET, columns=AUDIOFC_COLUMNS).to_pylist()
    for row in rows:
        if row["task"] != task:
            continue
        if not with_structured:
            return row
        probe = grade_audiofc(row, pred(_gold_calls(row), None))
        if probe.structured_total > 0:
            return row
    pytest.skip("no suitable AudioFC row")


def _expected(row: dict[str, Any]) -> dict[str, Any]:
    first = row["expected_outputs"][0]
    out = json.loads(first) if isinstance(first, str) else first
    assert isinstance(out, dict)
    return out


def _gold_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls = _expected(row)["expected_function_calls"]
    assert isinstance(calls, list)
    return calls


def test_audiofc_single_call_gold_passes() -> None:
    row = _audiofc_row("single_turn_single_call", with_structured=True)
    grade = grade_audiofc(row, pred(_gold_calls(row), None))
    assert isinstance(grade, AudioFcGrade)
    assert grade.task == "single_turn_single_call"
    assert grade.local_gate_pass, grade.local_gate_reason
    assert grade.decision_correct and grade.predicted_call
    assert grade.expected_decision == "tool_call" and not grade.abstention_expected
    assert grade.structured_total > 0
    assert grade.structured_correct == grade.structured_total


def test_audiofc_single_call_empty_prediction_fails() -> None:
    row = _audiofc_row("single_turn_single_call")
    grade = grade_audiofc(row, pred([], None))
    assert not grade.local_gate_pass
    assert not grade.decision_correct and not grade.predicted_call
    assert grade.structured_correct == 0


def test_audiofc_clarification_text_reply_passes_and_call_fails() -> None:
    row = _audiofc_row("clarification_required")
    expected = _expected(row)
    reply = expected["assistant_response"] or "Could you give me the missing details?"
    ok = grade_audiofc(row, pred([], reply))
    assert ok.local_gate_pass, ok.local_gate_reason
    assert ok.abstention_expected and ok.decision_correct and not ok.predicted_call

    target = expected["target_functions"][0]
    bad = grade_audiofc(row, pred([{"name": target, "arguments": {}}], None))
    assert not bad.local_gate_pass
    assert bad.predicted_call and not bad.decision_correct


# ---------------------------------------------------------------- track3_stats


def test_rate_ci_deterministic_mean_and_contains_rate() -> None:
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
    first = rate_ci(values, groups, seed=7)
    assert first == rate_ci(values, groups, seed=7)
    assert first.rate == pytest.approx(sum(values) / len(values))
    assert first.ci_low <= first.rate <= first.ci_high
    assert (first.n_items, first.n_groups) == (8, 4)
    many = [float(i % 3 == 0) for i in range(60)]
    many_groups = [f"g{i}" for i in range(60)]
    assert rate_ci(many, many_groups, seed=1) != rate_ci(many, many_groups, seed=2)
    with pytest.raises(ValueError):
        rate_ci([], [])


def test_paired_delta_identical_lists_is_null() -> None:
    values = [1.0, 0.0] * 10
    groups = [f"g{i}" for i in range(20)]
    result = paired_delta(values, values, groups)
    assert result.delta == 0.0 and result.p_value == 1.0
    assert result.rate_a == result.rate_b == 0.5


def test_paired_delta_clear_improvement() -> None:
    groups = [f"g{i}" for i in range(50)]
    result = paired_delta([0.0] * 50, [1.0] * 50, groups)
    assert result.delta == 1.0
    assert result.p_value == 0.0
    assert (result.ci_low, result.ci_high) == (1.0, 1.0)
    assert (result.rate_a, result.rate_b) == (0.0, 1.0)
    reverse = paired_delta([1.0] * 50, [0.0] * 50, groups)
    assert reverse.delta == -1.0 and reverse.p_value == 0.0


def test_paired_delta_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError):
        paired_delta([1.0, 0.0], [1.0], ["a", "b"])


# ---------------------------------------------------------------- provenance


@pytest.mark.parametrize(
    ("filename", "digest"),
    [
        ("interaction.py", "207d8a4c7c6b57c18a869bc1419638e2e13831d508d3e0c6d863de1df61d8905"),
        ("scoring.py", "cf17ae139992f98678961422ec434d0f574c04b022770845fc8f861cbf7d0513"),
    ],
)
def test_vendored_audiofc_files_match_upstream_hash(filename: str, digest: str) -> None:
    path = REPO / "third_party" / "audio_fc" / "audio_fc" / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


# ---------------------------------------------------------------- report renderer


def _ci(rate: float, lo: float, hi: float) -> dict[str, Any]:
    return {"rate": rate, "ci_low": lo, "ci_high": hi, "n_items": 10, "n_groups": 10}


def _delta(d: float, lo: float, hi: float) -> dict[str, Any]:
    return {
        "rate_a": 0.5,
        "rate_b": 0.5 + d,
        "delta": d,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": 0.0123,
        "n_items": 10,
        "n_groups": 10,
    }


def _report_summary() -> dict[str, Any]:
    counts = {"n_scenarios": 10, "n_generations": 12, "n_truncated": 1, "n_malformed": 2}
    return {
        "audiofc": {
            "systems": {
                "base_default": {
                    "local_gate_pass": _ci(0.581, 0.55, 0.612),
                    "false_abstention_rate": None,
                    **counts,
                },
                "arm_a": {"local_gate_pass": _ci(0.6, 0.5, 0.7), **counts},
            },
            "deltas_vs_base_default": {
                "arm_a": {
                    "local_gate_pass": _delta(0.042, 0.01, 0.095),
                    "abstention_accuracy": _delta(0.02, -0.01, 0.05),
                }
            },
            "by_task": {"base_default": {"b_task": 0.5, "a_task": 1.0}},
        },
        "part_b": {
            "slurp_en": {
                "systems": {
                    "oracle": {
                        "tool_accuracy": _ci(0.9, 0.8, 1.0),
                        "slot_micro_f1": 0.5,
                        "n_items": 10,
                    }
                },
                "deltas": {"B_minus_A": {"tool_accuracy": _delta(-0.05, -0.1, -0.02)}},
            }
        },
    }


def test_report_ci_cell_none_and_missing_system() -> None:
    from lfm3_lab.ops.track3_report import render_tables

    out = render_tables(_report_summary())
    assert "58.1 [55.0, 61.2]" in out
    row = next(ln for ln in out.splitlines() if ln.startswith("| base_default"))
    assert "\u2013" in row
    assert "| arm_a" in out
    assert "base_clarify" not in out and "urdu" not in out
    assert "a_task" in out and out.index("a_task") < out.index("b_task")


def test_report_delta_significance_marker() -> None:
    from lfm3_lab.ops.track3_report import render_tables

    out = render_tables(_report_summary())
    lines = out.splitlines()
    sig = next(ln for ln in lines if "| local_gate_pass | +4.2 ✓" in ln)
    assert "[+1.0, +9.5]" in sig and "0.012" in sig
    ns = next(ln for ln in lines if "| abstention_accuracy | +2.0" in ln)
    assert "✓" not in ns and "[\u22121.0, +5.0]" in ns
    assert "\u22125.0 ✓" in out  # Part B delta, negative CI excluding 0


def test_report_cascade_asr_optional() -> None:
    from lfm3_lab.ops.track3_report import render_tables

    summary = _report_summary()
    assert "Cascade ASR" not in render_tables(summary)
    summary["part_b"]["slurp_en"]["cascade_asr"] = {
        "wer_slot_norm_v1": 0.2,
        "cer_slot_norm_v1": 0.04,
        "n": 6,
    }
    out = render_tables(summary)
    assert "Cascade ASR: WER 20.0%, CER 4.0% (n=6)" in out
    assert "SLURP en" in out and "Speech-MASSIVE" not in out

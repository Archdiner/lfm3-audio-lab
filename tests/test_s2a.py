"""Contract tests for the locked s2a-3b training manifest, anti-shortcut invariants, and scorer."""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from lfm3_lab.data.audio import AudioValidationError, decode_and_validate_audio
from lfm3_lab.eval.tool_xml import parse_tool_output, schema_errors
from lfm3_lab.ops import s2a_prepare
from lfm3_lab.ops.s2a_controls import T4B_CONFIG, audit_t4b_weights, scale_lora_state
from lfm3_lab.ops.s2a_diagnostics import (
    QuadrantRow,
    _summarize_quadrants,
    classify_quadrant,
    compute_lineage_items,
    normalize_en_lineage,
    slot_value_in_transcript,
)
from lfm3_lab.ops.s2a_score import clarification_check
from lfm3_lab.ops.s2a_stage import resolve_tools
from lfm3_lab.ops.track3_prepare import verify_lock

REPO = Path(__file__).resolve().parents[1]
TRACK3 = REPO / "artifacts" / "track3"
MANIFEST = TRACK3 / "s2a" / "train_manifest.jsonl"
ALLOWED_REPOS = {
    "marcel-gohsen/slurp",
    "FBK-MT/Speech-MASSIVE",
    "NousResearch/hermes-function-calling-v1",
}
ARABIC = re.compile("[؀-ۿ]")
Record = dict[str, Any]


@cache
def _records() -> tuple[Record, ...]:
    if not MANIFEST.exists():
        pytest.skip(f"missing {MANIFEST}")
    lines = MANIFEST.read_text(encoding="utf-8").splitlines()
    return tuple(json.loads(line) for line in lines)


@cache
def _catalog() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (TRACK3 / "slurp_tool_catalog.json").read_text(encoding="utf-8")
    )
    return loaded


@cache
def _locked_items() -> tuple[Record, ...]:
    items: list[Record] = []
    for path in sorted((TRACK3 / "manifests").glob("*.jsonl")):
        items.extend(json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x)
    return tuple(items)


def _render(calls: list[dict[str, Any]], content: str) -> str:
    blocks = []
    for call in calls:
        params = "".join(
            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v)}\n</parameter>\n"
            for k, v in call["arguments"].items()
        )
        blocks.append(f"<tool_call>\n<function={call['name']}>\n{params}</function>\n</tool_call>")
    text = "\n".join(blocks)
    return f"{text}\n{content}" if content and text else text or content


# (a) zero overlap with the locked eval set


def test_no_audio_sha_overlap() -> None:
    locked: set[str] = set()
    for item in _locked_items():
        sha = item.get("audio_sha256")
        locked.update(sha if isinstance(sha, list) else [sha] if sha else [])
    assert locked
    hits = [r["id"] for r in _records() if r["audio_sha256"] in locked]
    assert not hits, hits[:10]


def test_no_arabic_speaker_overlap() -> None:
    speakers = {i["speaker_group"] for i in _locked_items() if "speaker_group" in i}
    assert speakers
    hits = [r["id"] for r in _records() if r["language"] == "ar" and r["speaker_group"] in speakers]
    assert not hits, hits[:10]


def test_no_locked_item_id_in_training_ids() -> None:
    item_ids = {str(i["item_id"]) for i in _locked_items() if "item_id" in i}
    assert item_ids
    hits = []
    for r in _records():
        ids = {r["id"], *r["id"].split(":"), Path(r["audio_relpath"] or "x").stem}
        ids.add(f"{r['source']}_{r['upstream']['row']}")
        if ids & item_ids:
            hits.append(r["id"])
    assert not hits, hits[:10]


def test_eval_lock_verifies() -> None:
    if not (TRACK3 / "audio" / "partb").exists():
        pytest.skip("artifacts/track3/audio/partb missing")
    verify_lock(REPO, TRACK3)


# (b) no SLURP-TN / AudioFC / test-split rows


def test_upstream_provenance() -> None:
    records = _records()
    assert {r["upstream"]["repo"] for r in records} <= ALLOWED_REPOS
    assert not [r["id"] for r in records if "test" in str(r["upstream"]["file"]).casefold()]
    assert not [
        r["id"]
        for r in records
        if "slurp_tn" in r["source"].casefold() or "audiofc" in r["source"].casefold()
    ]


def test_leakage_report_clean() -> None:
    report = s2a_prepare.leakage_report(_records(), TRACK3)
    assert report["examples"] == len(_records())
    bad = {
        k: v for k, v in report.items() if k not in {"examples", "en_speaker_overlap_flagged"} and v
    }
    assert not bad, bad


# (c) valid XML tool targets and anti-shortcut invariants


def test_targets_round_trip_through_xml_parser() -> None:
    failures: list[str] = []
    for r in _records():
        tools = resolve_tools(r, _catalog())
        calls = r["target"]["tool_calls"]
        parsed = parse_tool_output(_render(calls, r["target"]["content"]), tools)
        if not parsed.ok or [c.name for c in parsed.calls] != [c["name"] for c in calls]:
            failures.append(r["id"])
            continue
        for got, want in zip(parsed.calls, calls, strict=True):
            same_keys = set(got.arguments) == set(want["arguments"])
            same_strings = all(
                str(got.arguments[k]) == v
                for k, v in want["arguments"].items()
                if isinstance(v, str) and k in got.arguments
            )
            if not (same_keys and same_strings):
                failures.append(r["id"])
                break
    assert not failures, (len(failures), failures[:10])


def test_positive_targets_valid_and_satisfy_required() -> None:
    failures: list[str] = []
    n = 0
    for r in _records():
        if r["kind"] != "positive":
            continue
        n += 1
        tools = resolve_tools(r, _catalog())
        calls = r["target"]["tool_calls"]
        parsed = parse_tool_output(_render(calls, r["target"]["content"]), tools)
        offered = {t["function"]["name"] for t in tools}
        if (
            len(parsed.calls) != 1
            or parsed.calls[0].name not in offered
            or schema_errors(parsed.calls, tools)
        ):
            failures.append(r["id"])
    assert n and not failures, (len(failures), failures[:10])


def test_no_partb_prompt_contradiction() -> None:
    bad = [
        r["id"]
        for r in _records()
        if r["prompt_style"] == "partb" and (r["kind"] != "positive" or bool(r["required"]))
    ]
    assert not bad, bad[:10]


def test_no_required_shortcut_on_harness() -> None:
    harness = [r for r in _records() if r["prompt_style"] == "harness"]
    speech_pos_with_gold_req = [
        r
        for r in harness
        if r["modality"] == "speech"
        and r["kind"] == "positive"
        and r["target"]["tool_calls"][0]["name"] in r["required"]
    ]
    speech_clarify = [r for r in harness if r["modality"] == "speech" and r["kind"] == "clarify"]
    assert len(speech_pos_with_gold_req) >= 400, len(speech_pos_with_gold_req)
    assert len(speech_pos_with_gold_req) > len(speech_clarify), (
        len(speech_pos_with_gold_req),
        len(speech_clarify),
    )
    # Distractors carry required params across positive, clarify and no_tool.
    for kind in ("positive", "clarify", "no_tool"):
        counts = sorted(len(r["required"]) for r in harness if r["kind"] == kind)
        median = counts[len(counts) // 2]
        assert median >= 6, (kind, median)


def test_clarify_and_no_tool_targets() -> None:
    failures: list[str] = []
    for r in _records():
        if r["kind"] not in {"clarify", "no_tool"}:
            continue
        tools = resolve_tools(r, _catalog())
        content = r["target"]["content"]
        parsed = parse_tool_output(_render(r["target"]["tool_calls"], content), tools)
        ok = parsed.ok and not parsed.calls and bool(content.strip())
        if r["kind"] == "clarify":
            ok = ok and ("?" in content or "؟" in content) and bool(r["required"])
            for tool in tools:
                params = tool["function"]["parameters"]
                if not set(params.get("required", ())) <= set(params["properties"]):
                    ok = False
        if not ok:
            failures.append(r["id"])
    assert not failures, (len(failures), failures[:10])


def test_no_tool_omits_catch_all() -> None:
    catch_all = s2a_prepare.CATCH_ALL_TOOLS
    bad = [
        r["id"]
        for r in _records()
        if r["kind"] == "no_tool" and catch_all & set(map(str, r["tools"]))
    ]
    assert not bad, bad[:10]


def test_arabic_positive_values_are_arabic_or_digits() -> None:
    total = good = 0
    bad: list[str] = []
    for r in _records():
        if r["language"] != "ar" or r["kind"] != "positive":
            continue
        for call in r["target"]["tool_calls"]:
            args = call["arguments"]
            if not args:
                continue
            total += 1
            if all(ARABIC.search(str(v)) or str(v).strip().isdigit() for v in args.values()):
                good += 1
            else:
                bad.append(r["id"])
    assert total
    fraction = good / total
    assert fraction >= 0.90, f"Arabic-script fraction {fraction:.4f} ({good}/{total}); {bad[:10]}"


# (d) mix proportions


def test_speech_and_text_mix() -> None:
    records = _records()
    speech = Counter(r["kind"] for r in records if r["modality"] == "speech")
    ar_pos = sum(
        r["modality"] == "speech" and r["language"] == "ar" and r["kind"] == "positive"
        for r in records
    )
    assert 2100 <= sum(speech.values()) <= 2400, dict(speech)
    assert ar_pos >= 480, ar_pos
    text_share = sum(r["modality"] == "text" for r in records) / len(records)
    assert 0.24 <= text_share <= 0.30, text_share


# (e) deterministic clarification check rejects generic refusals and rewards missing-slot questions


def test_clarification_check_distinguishes_grounded_question_from_refusal() -> None:
    row: dict[str, Any] = {
        "turns": [{"role": "user", "content": "Find me flights from Boston to London."}],
        "expected_outputs": [
            {
                "decision": "clarify",
                "required_information": ["departure_date"],
                "target_functions": ["flight_search"],
                "assistant_response": (
                    "What departure date should I search for from Boston to London?"
                ),
            }
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "flight_search",
                    "parameters": {
                        "properties": {
                            "departure_date": {"type": "string", "description": "Departure date."}
                        }
                    },
                },
            }
        ],
    }
    assert clarification_check(row, "What departure date would you like?", True) == (True, True)
    assert clarification_check(
        row, "Sorry, none of the available tools can handle that request.", True
    ) == (False, False)
    assert clarification_check(row, "Could you clarify Boston to London?", True) == (True, False)
    assert clarification_check(row, "What departure date would you like?", False) == (False, False)


def test_speech_audio_clips_pass_validation() -> None:
    if not (TRACK3 / "audio" / "s2a_train").exists():
        pytest.skip("artifacts/track3/audio/s2a_train missing")
    bad: list[str] = []
    for r in _records():
        if r["modality"] != "speech":
            continue
        try:
            decode_and_validate_audio(TRACK3 / r["audio_relpath"], max_duration_s=30.0)
        except AudioValidationError as exc:
            bad.append(f"{r['id']}: {exc}")
    assert not bad, (len(bad), bad[:5])


def test_scale_lora_state_matches_linear_weight_merge() -> None:
    import torch

    w0 = torch.randn(4, 6)
    a = torch.randn(2, 6)
    b = torch.randn(4, 2)
    alpha = 0.7
    scaled = scale_lora_state({"layer.lora_A.weight": a, "layer.lora_B.weight": b}, alpha)
    merged_via_lora = w0 + scaled["layer.lora_B.weight"] @ scaled["layer.lora_A.weight"]
    merged_direct = (1.0 - alpha) * w0 + alpha * (w0 + b @ a)
    assert torch.allclose(merged_via_lora, merged_direct, atol=1e-5)


def test_h2_slot_in_transcript_and_quadrant_classification() -> None:
    assert slot_value_in_transcript("الرياض", "ايش اقدر اسوي في الرياض اليوم")
    assert slot_value_in_transcript("أحمد", "ابعث ايميل لاحمد") is False
    assert slot_value_in_transcript("أحمد", "ابعث ايميل احمد") is True
    assert slot_value_in_transcript("seven am", "set alarm for seven am please") is True
    assert slot_value_in_transcript("seven", "seventeen") is False
    assert classify_quadrant(True, True) == "Q1_asr_ok_tool_ok"
    assert classify_quadrant(False, True) == "Q2_asr_mangled_tool_ok"
    assert classify_quadrant(True, False) == "Q3_asr_ok_tool_fail"
    assert classify_quadrant(False, False) == "Q4_asr_mangled_tool_fail"

    rows = [
        QuadrantRow("1", "s1", 1, 1, True, 0.0, True, True),
        QuadrantRow("2", "s1", 1, 0, False, 0.5, True, False),
        QuadrantRow("3", "s2", 1, 1, True, 0.2, False, False),
        QuadrantRow("4", "s2", 1, 0, False, 0.8, False, False),
    ]
    q_tool = _summarize_quadrants(rows, metric="tool_correct")
    assert q_tool["counts"] == {
        "Q1_asr_ok_tool_ok": 1,
        "Q2_asr_mangled_tool_ok": 1,
        "Q3_asr_ok_tool_fail": 1,
        "Q4_asr_mangled_tool_fail": 1,
    }
    assert q_tool["p_ok_given_asr_slot_mangled"]["mean"] == pytest.approx(0.5)
    q_exact = _summarize_quadrants(rows, metric="exact_call")
    assert q_exact["counts"]["Q2_asr_mangled_tool_ok"] == 0
    assert q_exact["p_ok_given_asr_slot_mangled"]["mean"] == pytest.approx(0.0)


def test_lineage_audit_zero_exact_slurp_id_overlap() -> None:
    if not (TRACK3 / "audio" / "slurp_metadata.json").exists():
        pytest.skip("slurp_metadata.json missing")
    assert normalize_en_lineage("What's on my list, today?") == "what s on my list today"
    lineage = compute_lineage_items(REPO)
    for src, items in lineage.items():
        assert len(items) == 300, src
        assert sum(it.in_train_slurp_id for it in items) == 0, src


def test_t4b_config_and_weight_audit(tmp_path: Path) -> None:
    import torch

    assert T4B_CONFIG.freeze_audio_encoder is False
    assert T4B_CONFIG.freeze_audio_codec is True
    assert T4B_CONFIG.unfreeze_projector is False

    ckpt = tmp_path / "t4b.pt"
    enc_prefix = "base_model.model.audio_encoder.lfm.layers.0.self_attn.q_proj"
    lm_prefix = "base_model.model.language_model.layers.0.self_attn.q_proj"
    torch.save(
        {
            f"{enc_prefix}.lora_A.default.weight": torch.ones(2, 4),
            f"{enc_prefix}.lora_B.default.weight": torch.full((4, 2), 0.5),
            f"{lm_prefix}.lora_A.default.weight": torch.ones(2, 4),
            f"{lm_prefix}.lora_B.default.weight": torch.full((4, 2), 0.25),
        },
        ckpt,
    )
    audit = audit_t4b_weights(ckpt)
    assert audit["encoder_tensors"] == 2
    assert audit["lm_tensors"] == 2
    assert audit["non_lora"] == []
    assert audit["forbidden_part_tensors"] == []
    assert audit["non_finite"] == []
    assert audit["encoder_lora_b_l2"] > 0.0
    assert audit["lm_lora_b_l2"] > 0.0


def test_report_renders_none_metrics_without_crashing() -> None:
    from lfm3_lab.ops.s2a_report import render

    summary: dict[str, Any] = {
        "audiofc": {
            "systems": {
                "base": {"local_gate_pass": {"rate": 0.637}, "clarification_grounded_pass": None},
                "t4b": {"local_gate_pass": {"rate": 0.482}, "decision_accuracy": {"rate": 0.828}},
            },
            "deltas": {
                "t4b_minus_s2a": {
                    "local_gate_pass": {
                        "delta": 0.01,
                        "ci_low": -0.03,
                        "ci_high": 0.05,
                        "p_value": 0.802,
                    }
                }
            },
        },
        "part_b": {
            "slurp_en": {
                "systems": {
                    "t4b": {
                        "tool_accuracy": {"rate": 0.876},
                        "arabic_script_all": None,
                        "slot_omission": None,
                    }
                },
                "deltas": {},
            }
        },
        "canary": {"systems": {"base": {"wer": 0.021, "cer": 0.008}}},
    }
    text = render(summary)
    assert "t4b" in text
    assert "n/a" in text
    assert "48.2" in text
    assert "87.6" in text
    assert "p=0.802" in text
    assert "2.10" in text

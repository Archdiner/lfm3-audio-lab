"""CPU-only invariant tests for ASR WER/CER, speaker-grouped bootstrap CIs, and XML tool metrics."""

from __future__ import annotations

import pytest

from lfm3_lab.data.normalize import normalize_pair
from lfm3_lab.eval.metrics import (
    diagnose_top_errors,
    evaluate_asr,
    paired_bootstrap_wer_diff,
)
from lfm3_lab.eval.tool_metrics import (
    NO_ACTION_INTENT,
    ToolParamSpec,
    ToolSchema,
    evaluate_tool_calls,
    parse_xml_tool_call,
    validate_tool_call,
)
from lfm3_lab.schemas import DecodingConfig, ManifestRow


def _row(idx: int, speaker: str, raw_text: str) -> ManifestRow:
    raw, canonical = normalize_pair(raw_text, "en_v1")
    return ManifestRow(
        id=f"utt_{idx}",
        audio_path=f"/audio/utt_{idx}.wav",
        audio_sha256=f"{idx:064x}",
        duration_s=2.0,
        split="test",
        source="librispeech",
        license="CC-BY-4.0",
        language="en",
        speaker_group=speaker,
        raw_text=raw,
        canonical_text=canonical,
        normalizer_version="en_v1",
    )


def test_metrics_exact_wer_cer_and_deterministic_bootstrap_ci() -> None:
    rows = [
        _row(1, "spk1", "Hello world!"),
        _row(2, "spk1", "Good morning."),
        _row(3, "spk2", "Open the door."),
        _row(4, "spk3", "Turn off lights."),
    ]
    # Utterance 1: exact after normalization, 1 punct mismatch raw
    # Utterance 2: exact ("good morning")
    # Utterance 3: 1 substitution ("open the window" vs "open the door") -> 1/3 errors
    # Utterance 4: 1 deletion ("turn lights" vs "turn off lights") -> 1/3 errors
    # Total normalized words = 2 + 2 + 3 + 3 = 10, total edits = 2 -> exact WER = 0.20
    preds = {
        "utt_1": "hello world",
        "utt_2": "good morning",
        "utt_3": "open the window",
        "utt_4": "turn lights",
    }
    decoding = DecodingConfig(prompt="Perform ASR in English.")
    report_1, scores_1 = evaluate_asr(
        rows,
        preds,
        manifest_sha256="f" * 64,
        normalizer_version="en_v1",
        decoding_config=decoding,
        n_resamples=500,
        seed=42,
    )
    report_2, _ = evaluate_asr(
        rows,
        preds,
        manifest_sha256="f" * 64,
        normalizer_version="en_v1",
        decoding_config=decoding,
        n_resamples=500,
        seed=42,
    )

    assert report_1.wer == pytest.approx(0.20, abs=1e-9)
    assert report_1.word_count == 10
    assert report_1.utterance_count == 4
    assert scores_1.raw_wer > scores_1.norm_wer
    assert scores_1.norm_cer > 0.0
    assert 0.0 <= report_1.ci_95_low <= report_1.wer <= report_1.ci_95_high
    # Deterministic given identical seed
    assert report_1 == report_2


def test_paired_bootstrap_detects_improvement_deterministically() -> None:
    refs = ["a b c d", "e f g h", "i j k l", "m n o p"]
    sys_a = ["a x c x", "e x g x", "i x k x", "m x o x"]  # 50% WER
    sys_b = ["a b c d", "e f g h", "i j k x", "m n o p"]  # 6.25% WER
    speakers = ["s1", "s2", "s3", "s4"]

    res1 = paired_bootstrap_wer_diff(refs, sys_a, sys_b, speakers, n_resamples=500, seed=123)
    res2 = paired_bootstrap_wer_diff(refs, sys_a, sys_b, speakers, n_resamples=500, seed=123)

    assert res1 == res2
    assert res1.system_a_wer == pytest.approx(0.5)
    assert res1.system_b_wer == pytest.approx(0.0625)
    assert res1.delta_wer == pytest.approx(-0.4375)
    assert res1.ci_95_high < 0.0
    assert res1.p_value == 0.0


def test_error_categorization_distinguishes_wrong_script_deletion_and_sub() -> None:
    ur_rows = [
        ManifestRow(
            id="u_script",
            audio_path="/a/1.wav",
            audio_sha256="1" * 64,
            duration_s=2.0,
            split="dev",
            source="fleurs",
            license="CC-BY-4.0",
            language="ur",
            speaker_group="s1",
            raw_text="میرا گھر بڑا ہے",
            canonical_text="میرا گھر بڑا ہے",
            normalizer_version="ur_v1",
        ),
        ManifestRow(
            id="u_del",
            audio_path="/a/2.wav",
            audio_sha256="2" * 64,
            duration_s=2.0,
            split="dev",
            source="fleurs",
            license="CC-BY-4.0",
            language="ur",
            speaker_group="s2",
            raw_text="میرا گھر بڑا ہے",
            canonical_text="میرا گھر بڑا ہے",
            normalizer_version="ur_v1",
        ),
        ManifestRow(
            id="u_sub",
            audio_path="/a/3.wav",
            audio_sha256="3" * 64,
            duration_s=2.0,
            split="dev",
            source="fleurs",
            license="CC-BY-4.0",
            language="ur",
            speaker_group="s3",
            raw_text="میرا گھر بڑا ہے",
            canonical_text="میرا گھر بڑا ہے",
            normalizer_version="ur_v1",
        ),
    ]
    preds = {
        "u_script": "mera ghar bara hai",
        "u_del": "میرا",
        "u_sub": "میرا کمرہ چھوٹا ہے",
    }
    diag = diagnose_top_errors(ur_rows, preds, normalizer_version="ur_v1", top_k=30)
    by_id = {d.id: d for d in diag}
    assert by_id["u_script"].category == "wrong_script"
    assert by_id["u_del"].category == "deletion_dominant"
    assert by_id["u_sub"].category == "substitution_dominant"


def test_xml_tool_call_parser_validator_and_metrics() -> None:
    registry = {
        "set_alarm": ToolSchema(
            name="set_alarm",
            description="Set a wake-up alarm",
            parameters={
                "time": ToolParamSpec(param_type="string", required=True),
                "repeat": ToolParamSpec(param_type="boolean", required=False),
            },
        ),
        "send_message": ToolSchema(
            name="send_message",
            description="Send an SMS",
            parameters={
                "recipient": ToolParamSpec(param_type="string", required=True),
                "body": ToolParamSpec(param_type="string", required=True),
            },
        ),
    }

    alarm_call = (
        '<tool_call><name>set_alarm</name><arguments>{"time": "07:00", '
        '"repeat": true}</arguments></tool_call>'
    )
    parsed = parse_xml_tool_call(alarm_call)
    assert parsed.parse_ok
    assert parsed.intent == "set_alarm"
    valid, errs = validate_tool_call(parsed, registry)
    assert valid and not errs

    # Reject boolean passed where integer is expected, or unknown arg
    bad_extra = parse_xml_tool_call(
        "<tool_call><name>set_alarm</name>"
        '<arguments>{"time": "07:00", "foo": 1}</arguments></tool_call>'
    )
    valid_extra, errs_extra = validate_tool_call(bad_extra, registry)
    assert not valid_extra and errs_extra

    no_act = parse_xml_tool_call("<no_action/>")
    assert no_act.parse_ok and no_act.intent == NO_ACTION_INTENT

    gold = [
        '<tool_call><name>set_alarm</name><arguments>{"time": "07:00"}</arguments></tool_call>',
        (
            "<tool_call><name>send_message</name>"
            '<arguments>{"recipient": "Ali", "body": "On my way"}</arguments></tool_call>'
        ),
        "<no_action/>",
        "<no_action/>",
    ]
    pred = [
        '<tool_call><name>set_alarm</name><arguments>{"time": "07:00"}</arguments></tool_call>',
        (
            "<tool_call><name>send_message</name>"
            '<arguments>{"recipient": "ali", "body": "on my way"}</arguments></tool_call>'
        ),
        "<no_action/>",
        # False activation on no_action turn:
        '<tool_call><name>set_alarm</name><arguments>{"time": "08:00"}</arguments></tool_call>',
    ]
    metrics = evaluate_tool_calls(gold, pred, registry)
    assert metrics.total_turns == 4
    assert metrics.parse_success_rate == pytest.approx(1.0)
    assert metrics.schema_valid_rate == pytest.approx(1.0)
    assert metrics.exact_semantic_match == pytest.approx(0.75)
    assert metrics.no_action_false_activation_rate == pytest.approx(0.5)
    assert 0.0 < metrics.intent_macro_f1 < 1.0


def test_arabic_normalizer_ar_v1_is_idempotent() -> None:
    from lfm3_lab.eval.comparators import normalize_ar_v1

    samples = [
        "أَهْلاً وَسَهْلاً بِكُمْ في مِصْرَ!",
        "إلى أين تذهب يا أخي؟ — إلى القاهرة.",
        "القرآنُ الكريمُ، والمكتبةُ الكبرى",
    ]
    for text in samples:
        once = normalize_ar_v1(text)
        assert once == normalize_ar_v1(once)
        assert "أ" not in once and "إ" not in once and "آ" not in once and "ى" not in once


def test_switch_point_wer_cs_subset_collapse_and_utterance_ci() -> None:
    from lfm3_lab.eval.metrics import (
        compute_switch_point_wer,
        evaluate_asr,
        evaluate_code_switching,
        switch_point_indices,
    )
    from lfm3_lab.schemas import DecodingConfig

    # Reference: "انا في office اليوم" -> switches at (1->2) and (2->3) => indices {1, 2, 3}
    ref_tokens = ["انا", "في", "office", "اليوم"]
    assert switch_point_indices(ref_tokens) == {1, 2, 3}

    # Exact match -> SWER == 0.0
    swer_ok, edits_ok, sp_n = compute_switch_point_wer(
        ["انا في office اليوم"], ["انا في office اليوم"]
    )
    assert swer_ok == 0.0 and edits_ok == 0 and sp_n == 3

    # Error ONLY on non-switch token index 0 ("انا" -> "انت") -> SWER == 0.0!
    swer_non_sp, edits_non_sp, _ = compute_switch_point_wer(
        ["انا في office اليوم"], ["انت في office اليوم"]
    )
    assert swer_non_sp == 0.0 and edits_non_sp == 0

    # Error on switch token index 2 ("office" -> "المكتب") -> 1 edit / 3 switch tokens
    swer_one, edits_one, _ = compute_switch_point_wer(
        ["انا في office اليوم"], ["انا في المكتب اليوم"]
    )
    assert edits_one == 1 and swer_one == pytest.approx(1.0 / 3.0)

    # Full CodeSwitchingMetrics on single-speaker Mixat-style Part 2 rows
    rows = [
        ManifestRow(
            id=f"m_{i}",
            audio_path=f"artifacts/mixat/audio/test/m_{i}.wav",
            audio_sha256=f"{i:064x}",
            duration_s=4.0,
            split="test",
            source="mixat_p2",
            license="CC-BY-NC-SA-4.0",
            language="ar-en" if i < 3 else "ar",
            speaker_group="mixat_p2:ThinkWithHessa",
            raw_text=txt,
            canonical_text=txt,
            normalizer_version="ar_en_cs_v1",
        )
        for i, txt in enumerate(
            [
                "انا في office اليوم",  # CS: exact match
                "هو قال okay يلا",  # CS: collapses to Arabic-only
                "هذا deep inside قلبي",  # CS: collapses to Latin-only
                "اليوم الجو جميل جدا",  # Mono Arabic: exact match
            ]
        )
    ]
    preds = {
        "m_0": "انا في office اليوم",
        "m_1": "هو قال اوكي يلا",  # collapsed to Arabic-only
        "m_2": "this deep inside heart",  # collapsed to Latin-only
        "m_3": "اليوم الجو جميل جدا",
    }
    cs = evaluate_code_switching(rows, preds, normalizer_version="ar_en_cs_v1", n_resamples=200)
    assert cs.utterance_count == 4
    assert cs.cs_utterance_count == 3
    assert cs.mono_ar_utterance_count == 1
    assert cs.mono_ar_wer == pytest.approx(0.0)
    assert cs.collapsed_total == 2
    assert cs.collapsed_to_arabic_only == 1
    assert cs.collapsed_to_latin_only == 1
    assert cs.collapsed_to_empty == 0
    assert cs.script_collapse_rate == pytest.approx(2.0 / 3.0)
    assert cs.swer > 0.0
    # Single-speaker utterance-level bootstrap CI must NOT collapse to zero-width
    assert cs.overall_ci_95_low < cs.overall_ci_95_high

    rep, _ = evaluate_asr(
        rows,
        preds,
        manifest_sha256="a" * 64,
        normalizer_version="ar_en_cs_v1",
        decoding_config=DecodingConfig(prompt="Perform ASR."),
        ci_grouping="utterance",
        n_resamples=200,
    )
    assert rep.ci_95_low < rep.ci_95_high

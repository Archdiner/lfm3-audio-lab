"""Score s2a-3b against base, base_clarify, Track 2A Arm A and the cascade.

Uses the unchanged diag-3a grader plus a deterministic grounded-clarification check (zero LLM
judge) so blind refusals cannot inflate `clarification_required`. Writes `summary.json` and
`examples.jsonl` (gitignored; it quotes transcripts) to the s2a run dir.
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
from audio_fc.interaction import decode_row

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
WORD_RE = re.compile(r"[a-z0-9]+")
REFUSAL_RE = re.compile(
    r"\b(?:no(?:ne of the)? (?:available )?tools?|don't have (?:a |any )?tool|"
    r"cannot (?:complete|perform|handle|do)|unable to|isn't an available tool)\b",
    re.IGNORECASE,
)
STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "you",
        "your",
        "would",
        "like",
        "should",
        "what",
        "which",
        "please",
        "could",
        "tell",
        "give",
        "use",
        "specify",
        "provide",
        "want",
        "need",
        "are",
        "can",
        "have",
        "has",
        "not",
        "any",
        "all",
        "one",
        "set",
        "get",
        "about",
        "into",
        "how",
    }
)
AFC_SYSTEMS = {
    "base": "base_default",
    "base_clarify": "base_clarify",
    "arm_a": "arm_a",
    "s2a": "s2a",
    "s2a_a30": "s2a_a30",
    "s2a_a50": "s2a_a50",
    "s2a_a70": "s2a_a70",
    "t4b": "t4b",
    "t4b_a30": "t4b_a30",
    "t4b_a50": "t4b_a50",
}
PB_SYSTEMS = {
    "oracle": "oracle",
    "oracle_ft": "oracle_ft",
    "cascade": "cascade",
    "cascade_ft": "cascade_ft",
    "cascade_lfm3": "cascade_lfm3",
    "base": "native_base_default",
    "arm_a": "native_arm_a",
    "s2a": "native_s2a",
    "s2a_a30": "native_s2a_a30",
    "s2a_a50": "native_s2a_a50",
    "s2a_a70": "native_s2a_a70",
    "t4b": "native_t4b",
    "t4b_a30": "native_t4b_a30",
    "t4b_a50": "native_t4b_a50",
}
COMPARE_TO = ("base", "arm_a", "cascade", "cascade_ft", "cascade_lfm3", "oracle_ft", "s2a")


def _paths(raw_dirs: Sequence[Path], pattern: str) -> list[Path]:
    return sorted(p for d in raw_dirs for p in d.glob(pattern))


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in WORD_RE.findall(text.replace("_", " ").casefold())
        if len(tok) >= 3 and tok not in STOPWORDS
    }


def clarification_check(
    decoded_row: Mapping[str, Any], reply: str | None, local_gate_pass: bool
) -> tuple[bool, bool]:
    """Return `(asks_question, grounded_pass)` for one AudioFC `clarification_required` row.

    `asks_question` requires passing `score_local`, asking a question (`?`), and not emitting a
    generic no-tool refusal. `grounded_pass` additionally requires overlapping content tokens with
    the missing `required_information` name, its tool-schema description/enum, or the reference
    clarification reply (excluding words already in the user turns so echoing does not pass).
    """
    text = (reply or "").strip()
    asks_question = local_gate_pass and "?" in text and REFUSAL_RE.search(text) is None
    if not asks_question:
        return False, False
    target = decoded_row["expected_outputs"][0]
    req_info: list[str] = list(target.get("required_information", ()))
    target_funcs = set(target.get("target_functions", ()))
    tools_by_name = {t["function"]["name"]: t["function"] for t in decoded_row["tools"]}

    schema_tokens: set[str] = set()
    for param in req_info:
        schema_tokens |= _content_tokens(param)
        for fn in target_funcs:
            prop = tools_by_name.get(fn, {}).get("parameters", {}).get("properties", {}).get(param)
            if not isinstance(prop, Mapping):
                continue
            if isinstance(prop.get("description"), str):
                schema_tokens |= _content_tokens(prop["description"])
            for val in prop.get("enum", ()):
                schema_tokens |= _content_tokens(str(val))

    user_tokens = _content_tokens(
        " ".join(t["content"] for t in decoded_row["turns"] if t["role"] == "user")
    )
    ref_tokens = _content_tokens(str(target.get("assistant_response", ""))) - user_tokens
    expected_tokens = schema_tokens | ref_tokens
    reply_tokens = _content_tokens(text)
    grounded = bool(reply_tokens & expected_tokens) if expected_tokens else True
    return True, grounded


def score_audiofc(
    raw_dirs: Sequence[Path], track3: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    table = pq.read_table(AUDIOFC_PARQUET.local_path(), columns=AUDIOFC_ROW_COLUMNS)
    rows = {r["id"]: r for r in table.to_pylist() if r["id"] in set(ids)}
    decoded_rows = {i: decode_row(dict(rows[i])) for i in ids}
    group_of = {i: i for i in ids}

    per: dict[str, dict[str, dict[str, Any]]] = {}
    replies: dict[str, dict[str, str | None]] = {}
    for name, stem in AFC_SYSTEMS.items():
        records = _read_jsonl(_paths(raw_dirs, f"audiofc__{stem}__shard*.jsonl"))
        if not records:
            continue
        per[name] = {}
        replies[name] = {}
        for i in ids:
            if i not in records:
                continue
            g = grade_audiofc(rows[i], records[i])
            reply = records[i].get("response_text")
            replies[name][i] = reply if isinstance(reply, str) else None
            asks: float | None = None
            grounded: float | None = None
            if g.task == "clarification_required":
                q, ok = clarification_check(decoded_rows[i], replies[name][i], g.local_gate_pass)
                asks, grounded = float(q), float(ok)
            per[name][i] = {
                **asdict(g),
                "clarification_asks_question": asks,
                "clarification_grounded_pass": grounded,
            }

    metrics: dict[str, Metric] = {
        **{k: _wrap(fn) for k, fn in AUDIOFC_METRICS.items()},
        "clarification_gate_pass": lambda d: (
            float(d["local_gate_pass"]) if d["task"] == "clarification_required" else None
        ),
        "clarification_asks_question": lambda d: d["clarification_asks_question"],
        "clarification_grounded_pass": lambda d: d["clarification_grounded_pass"],
        "sequential_gate_pass": lambda d: (
            float(d["local_gate_pass"]) if d["task"] == "sequential_dependent_calls" else None
        ),
    }

    out: dict[str, Any] = {"systems": {}, "by_task": {}, "deltas": {}}
    for name, items in per.items():
        out["systems"][name] = {**_metric_block(items, group_of, metrics), "n": len(items)}
        tasks = sorted({d["task"] for d in items.values()})
        out["by_task"][name] = {
            t: float(np.mean([d["local_gate_pass"] for d in items.values() if d["task"] == t]))
            for t in tasks
        }
    for cand in ("s2a", "s2a_a30", "s2a_a50", "s2a_a70", "t4b", "t4b_a30", "t4b_a50"):
        if cand not in per:
            continue
        for ref in ("base", "base_clarify", "arm_a", "s2a"):
            if ref in per and ref != cand:
                out["deltas"][f"{cand}_minus_{ref}"] = _deltas(
                    per[ref], per[cand], group_of, metrics
                )

    clar_examples: list[dict[str, Any]] = []
    present = [s for s in ("base", "base_clarify", "arm_a", "s2a") if s in per]
    for i in ids:
        if decoded_rows[i]["task"] != "clarification_required":
            continue
        target = decoded_rows[i]["expected_outputs"][0]
        clar_examples.append(
            {
                "id": i,
                "source": "audiofc_clarification",
                "user_turns": [
                    t["content"] for t in decoded_rows[i]["turns"] if t["role"] == "user"
                ],
                "required_information": target.get("required_information", []),
                "reference_reply": target.get("assistant_response", ""),
                "replies": {s: replies[s].get(i) for s in present},
                "local_gate_pass": {
                    s: per[s][i]["local_gate_pass"] for s in present if i in per[s]
                },
                "grounded_pass": {
                    s: bool(per[s][i]["clarification_grounded_pass"])
                    for s in present
                    if i in per[s]
                },
            }
        )
    return out, clar_examples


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
        for cand in (
            "s2a",
            "s2a_a30",
            "s2a_a50",
            "s2a_a70",
            "cascade_lfm3",
            "t4b",
            "t4b_a30",
            "t4b_a50",
        ):
            if cand not in per:
                continue
            for ref in COMPARE_TO:
                if ref in per and ref != cand:
                    block["deltas"][f"{cand}_minus_{ref}"] = _deltas(
                        per[ref], per[cand], group_of, metrics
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
    for system in ("base", "arm_a", "s2a", "t4b", "t4b_a50"):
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
    for cand in ("s2a", "t4b", "t4b_a50"):
        if cand in systems:
            for ref in ("base", "arm_a", "s2a"):
                if ref in systems and ref != cand:
                    out["deltas"][f"{cand}_minus_{ref}"] = _paired_wer(systems[ref], systems[cand])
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
    audiofc, clar_examples = score_audiofc(raw_dirs, track3)
    part_b, pb_examples = score_part_b(raw_dirs, track3)
    summary = {
        "audiofc": audiofc,
        "part_b": part_b,
        "canary": score_canary(
            run / "canary", root / "artifacts/urdu/manifests/librispeech_test_clean.jsonl", 500
        ),
    }
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run / "examples.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in [*clar_examples, *pb_examples]),
        encoding="utf-8",
    )
    print(
        json.dumps({k: v.get("systems", v) for k, v in summary.items() if k != "part_b"}, indent=1)[
            :3000
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

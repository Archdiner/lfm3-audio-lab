"""Build the locked s2a-3b Speech-to-Action training manifest.

Every example is one conversation prefix, one tool list and one structured assistant target. The
trainer renders them through the official LFM3 chat template, so targets are the exact XML the
model emits at inference.

Speech (~2,270 clips): SLURP English train and Speech-MASSIVE ar-SA `train_115` + `validation`.
Arabic speakers are disjoint from every Speech-MASSIVE test speaker. SLURP splits by sentence, so
English shares speakers with SLURP test: English clips are clip-, audio- and text-disjoint from the
locked test set, and the speaker overlap is reported. No utterance text equals a test utterance.

Anti-shortcut schema design:
- `clarify` and `no_tool` always use the AudioFC harness prompt (never the Part B "call exactly one
  tool" prompt). `partb` is used strictly on `positive` rows with `required={}`, matching Part B.
- On `harness` rows (`positive`, `clarify`, `no_tool`), distractor tools carry empirical core slots
  in `required` (derived from >=15% training-pool frequency), mirroring AudioFC's 8-20 required
  schemas. `harness` `positive` rows mark spoken slots as `required` on the gold tool, and `clarify`
  rows pair the missing core slot with an already-spoken slot when present, so the model must listen
  to the audio to distinguish satisfied vs missing required parameters.

Text replay (~27%): SLURP train transcripts plus Hermes function-calling traces (Apache-2.0).
Nothing from AudioFC or SLURP-TN is read.

Run `python -m lfm3_lab.ops.s2a_prepare` to build, `--verify` to re-check the leakage guards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from audio_fc.interaction import CONTEXT_PROMPT, SUBMISSION_PROMPT
from huggingface_hub import hf_hub_download

from lfm3_lab.data.audio import AudioValidationError, decode_and_validate_audio_bytes, sha256_file
from lfm3_lab.data.track3_sources import SOURCE_FILES, iter_source_rows
from lfm3_lab.eval.slurp_tools import (
    INTENT_DESCRIPTIONS,
    SLOT_DESCRIPTIONS,
    SYSTEM_PROMPT,
    has_repeated_slot_type,
    parse_bracket_annotation,
    parse_slurp_slot_list,
)
from lfm3_lab.ops.track3_prepare import slurp_metadata

RUN = "s2a-3b-v2"
SLURP = ("marcel-gohsen/slurp", "6ee060bbac668abfd2f32d8fefb980d1699c32b5")
SLURP_TRAIN_FILES = tuple(f"data/train-0000{i}-of-00006.parquet" for i in range(2))
MASSIVE = ("FBK-MT/Speech-MASSIVE", "ff792febc16187a21e5bca38fb02a55daf91dc05")
MASSIVE_TRAIN_FILES = (
    "ar-SA/train_115-00000-of-00001.parquet",
    "ar-SA/validation-00000-of-00002.parquet",
    "ar-SA/validation-00001-of-00002.parquet",
)
HERMES = ("NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda")
HERMES_FILE = "func-calling.json"

EN_SPEECH_QUOTA = {"positive": 1100, "clarify": 330, "no_tool": 220}
AR_KIND_SHARE = {"positive": 0.80, "clarify": 0.10, "no_tool": 0.10}
TEXT_QUOTA = {"positive": 300, "clarify": 90, "no_tool": 60}
HERMES_QUOTA = {"replay_call": 250, "replay_followup": 150}
MIN_CORE_SLOT_RATE = 0.15
MIN_TOOLS, MAX_TOOLS = 10, 20
CATCH_ALL_TOOLS = frozenset({"general_quirky", "qa_factoid"})
HERMES_SYSTEM = (
    "You are a helpful assistant with access to tools. Call tools when they are needed and use "
    "their results; otherwise reply in plain text."
)

CLARIFY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "en": (
        "Could you tell me the {name}?",
        "What {name} would you like me to use?",
        "Sure—what {name} should I use?",
        "Before I do that, could you specify the {name}?",
    ),
    "ar": (
        "ممكن تحدد {name}؟",
        "وش {name} المطلوب؟",
        "تمام، ممكن تعطيني {name}؟",
    ),
}
DECLINE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "en": (
        "Sorry, none of the available tools can handle that request.",
        "I don't have a tool available to do that.",
        "Sorry, there isn't an available tool for that action.",
    ),
    "ar": (
        "عذراً، لا توجد أداة متاحة لتنفيذ هذا الطلب.",
        "آسف، ما عندي أداة متاحة لهذا الطلب.",
    ),
}
SLOT_NAMES_AR: dict[str, str] = {
    "alarm_type": "نوع المنبه",
    "app_name": "اسم التطبيق",
    "artist_name": "اسم الفنان",
    "audiobook_author": "مؤلف الكتاب الصوتي",
    "audiobook_name": "اسم الكتاب الصوتي",
    "business_name": "اسم المحل",
    "business_type": "نوع المحل",
    "change_amount": "مقدار التغيير",
    "coffee_type": "نوع القهوة",
    "color_type": "اللون",
    "cooking_type": "طريقة الطبخ",
    "currency_name": "العملة",
    "date": "التاريخ",
    "definition_word": "الكلمة",
    "device_type": "الجهاز",
    "drink_type": "نوع المشروب",
    "email_address": "البريد الإلكتروني",
    "email_folder": "مجلد البريد",
    "event_name": "اسم الحدث",
    "food_type": "نوع الأكل",
    "game_name": "اسم اللعبة",
    "general_frequency": "التكرار",
    "house_place": "المكان في البيت",
    "ingredient": "المكون",
    "joke_type": "نوع النكتة",
    "list_name": "اسم القائمة",
    "meal_type": "الوجبة",
    "media_type": "المنصة",
    "movie_name": "اسم الفيلم",
    "movie_type": "نوع الفيلم",
    "music_album": "اسم الألبوم",
    "music_descriptor": "وصف الموسيقى",
    "music_genre": "نوع الموسيقى",
    "news_topic": "موضوع الأخبار",
    "order_type": "نوع الطلب",
    "person": "اسم الشخص",
    "personal_info": "المعلومة الشخصية",
    "place_name": "المكان",
    "player_setting": "إعداد التشغيل",
    "playlist_name": "اسم قائمة التشغيل",
    "podcast_descriptor": "وصف البودكاست",
    "podcast_name": "اسم البودكاست",
    "radio_name": "اسم الإذاعة",
    "relation": "صلة القرابة",
    "song_name": "اسم الأغنية",
    "time": "الوقت",
    "time_zone": "المنطقة الزمنية",
    "timeofday": "الفترة من اليوم",
    "transport_agency": "شركة النقل",
    "transport_descriptor": "وصف وسيلة النقل",
    "transport_name": "اسم الرحلة",
    "transport_type": "وسيلة النقل",
    "weather_descriptor": "حالة الطقس",
}


def _rank(key: str) -> str:
    return hashlib.sha256(f"{RUN}:{key}".encode()).hexdigest()


def _int(key: str, low: int, high: int) -> int:
    return low + int(_rank(key), 16) % (high - low + 1)


@dataclass(frozen=True, slots=True)
class Utterance:
    """One annotated SLURP-ontology utterance from a training source."""

    item_id: str
    source: str
    language: str
    repo: str
    revision: str
    file: str
    row_index: int
    speaker_group: str
    transcript: str
    intent: str
    slots: tuple[tuple[str, str], ...]
    audio_bytes: bytes
    audio_ext: str


def _eligible(u: Utterance) -> bool:
    return (
        u.intent in INTENT_DESCRIPTIONS
        and all(slot in SLOT_DESCRIPTIONS and value for slot, value in u.slots)
        and not has_repeated_slot_type(u.slots)
    )


def _parquet(repo: str, revision: str, file: str) -> Path:
    return Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision))


def test_exclusions(metadata: Path) -> dict[str, set[str]]:
    """Every speaker and normalized transcript of the SLURP and Speech-MASSIVE test splits."""
    speakers: set[str] = set()
    texts: set[str] = set()
    for source in ("slurp_en", "massive_ar"):
        for row in iter_source_rows(source, slurp_metadata=metadata):
            speakers.add(row.speaker_group)
            texts.add(" ".join(row.transcript.casefold().split()))
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    test_ids = {
        int(str(x))
        for f in SOURCE_FILES["slurp_en"]
        for x in pq.read_table(f.local_path(), columns=["id"]).column("id").to_pylist()
    }
    for slurp_id, entry in meta.items():
        if int(slurp_id) in test_ids:
            speakers.update(f"slurp:{r['usrid']}" for r in entry["recordings"].values())
    return {"speakers": speakers, "texts": texts}


def iter_slurp_train(metadata: Path) -> Iterator[Utterance]:
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    speaker_of = {fn: str(r["usrid"]) for e in meta.values() for fn, r in e["recordings"].items()}
    seen: set[int] = set()
    for file in SLURP_TRAIN_FILES:
        table = pq.read_table(
            _parquet(*SLURP, file), columns=["id", "transcript", "audio", "intent", "slots:"]
        )
        for index, row in enumerate(table.to_pylist()):
            path = str(row["audio"]["path"])
            slurp_id = int(str(row["id"]))
            if not path.endswith("-headset.flac") or slurp_id in seen or path not in speaker_of:
                continue
            seen.add(slurp_id)
            yield Utterance(
                item_id=f"slurp_en_train_{slurp_id}",
                source="slurp_en_train",
                language="en",
                repo=SLURP[0],
                revision=SLURP[1],
                file=file,
                row_index=index,
                speaker_group=f"slurp:{speaker_of[path]}",
                transcript=str(row["transcript"]),
                intent=str(row["intent"]),
                slots=parse_slurp_slot_list(row["slots:"]),
                audio_bytes=bytes(row["audio"]["bytes"]),
                audio_ext="flac",
            )


def iter_massive_train() -> Iterator[Utterance]:
    cols = ["id", "intent_str", "utt", "annot_utt", "speaker_id", "is_validated", "audio"]
    for file in MASSIVE_TRAIN_FILES:
        split = "train_115" if "train_115" in file else "dev"
        table = pq.read_table(_parquet(*MASSIVE, file), columns=cols)
        for index, row in enumerate(table.to_pylist()):
            if not row["is_validated"]:
                continue
            yield Utterance(
                item_id=f"massive_ar_{split}_{row['id']}",
                source=f"massive_ar_{split}",
                language="ar",
                repo=MASSIVE[0],
                revision=MASSIVE[1],
                file=file,
                row_index=index,
                speaker_group=f"massive:{row['speaker_id']}",
                transcript=str(row["utt"]),
                intent=str(row["intent_str"]),
                slots=parse_bracket_annotation(str(row["annot_utt"])),
                audio_bytes=bytes(row["audio"]["bytes"]),
                audio_ext="wav",
            )


def core_slots_by_intent(
    pool: Sequence[Utterance], catalog: Mapping[str, Any], min_rate: float = MIN_CORE_SLOT_RATE
) -> dict[str, list[str]]:
    """Slots occurring in >= min_rate of training-pool utterances per intent, descending."""
    intent_n: Counter[str] = Counter()
    slot_n: dict[str, Counter[str]] = defaultdict(Counter)
    for u in pool:
        intent_n[u.intent] += 1
        for slot, _ in u.slots:
            slot_n[u.intent][slot] += 1
    out: dict[str, list[str]] = {}
    for intent, total in intent_n.items():
        props = set(catalog[intent]["function"]["parameters"]["properties"])
        ranked = sorted(
            (s for s, c in slot_n[intent].items() if s in props and c / total >= min_rate),
            key=lambda s: (-slot_n[intent][s], s),
        )
        if ranked:
            out[intent] = ranked
    return out


def candidate_tools(key: str, gold: str, names: Sequence[str], *, include_gold: bool) -> list[str]:
    """10-20 tools: gold (unless declined) plus same-scenario siblings, then seeded fill."""
    k = _int(f"k:{key}", MIN_TOOLS, MAX_TOOLS)
    scenario = gold.split("_", 1)[0]
    siblings = [n for n in names if n.split("_", 1)[0] == scenario and n != gold]
    siblings = sorted(siblings, key=lambda n: _rank(f"sib:{key}:{n}"))[: k // 2]
    excluded = {gold} | (set() if include_gold else CATCH_ALL_TOOLS)
    chosen = ([gold] if include_gold else []) + [s for s in siblings if s not in excluded]
    fill = sorted(
        (n for n in names if n not in chosen and n not in excluded),
        key=lambda n: _rank(f"fill:{key}:{n}"),
    )
    chosen += fill[: k - len(chosen)]
    return sorted(chosen, key=lambda n: _rank(f"order:{key}:{n}"))


def _distractor_required(
    key: str, tools: Sequence[str], gold: str, core_slots: Mapping[str, Sequence[str]]
) -> dict[str, list[str]]:
    """Assign 1-2 empirical core slots as `required` on ~75% of distractor tools."""
    required: dict[str, list[str]] = {}
    for name in tools:
        if name == gold or name not in core_slots:
            continue
        if _int(f"dreq:{key}:{name}", 0, 3) == 0:
            continue
        options = sorted(core_slots[name], key=lambda s: _rank(f"dslot:{key}:{name}:{s}"))
        count = min(len(options), _int(f"dcnt:{key}:{name}", 1, 2))
        required[name] = sorted(options[:count])
    return required


def _system(style: str, language: str, key: str) -> str:
    if style == "partb":
        return SYSTEM_PROMPT + "\n\nList of tools:"
    day = 1 + _int(f"day:{key}", 0, 27)
    month = 1 + _int(f"month:{key}", 0, 11)
    context = {
        "reference_datetime": f"2026-{month:02d}-{day:02d}T{_int(f'h:{key}', 8, 20):02d}:00:00Z",
        "user_timezone": "Asia/Riyadh" if language == "ar" else "America/New_York",
        "locale": "ar-SA" if language == "ar" else "en-US",
        "default_currency": "SAR" if language == "ar" else "USD",
    }
    frozen = "Frozen conversation context: " + json.dumps(context, ensure_ascii=False)
    return str(CONTEXT_PROMPT + SUBMISSION_PROMPT) + frozen + "\n\nList of tools:"


def slu_example(
    u: Utterance,
    kind: str,
    modality: str,
    catalog: Mapping[str, Any],
    core_slots: Mapping[str, Sequence[str]],
    audio_root: Path,
) -> dict[str, Any] | None:
    names = sorted(catalog)
    key = f"{kind}:{modality}:{u.item_id}"
    harness_cut = 12 if u.language == "en" else 7  # 60% EN / 35% AR harness
    style = (
        "harness" if kind != "positive" or _int(f"style:{key}", 0, 19) < harness_cut else "partb"
    )
    tools = candidate_tools(key, u.intent, names, include_gold=kind != "no_tool")
    required = _distractor_required(key, tools, u.intent, core_slots) if style == "harness" else {}
    spoken = sorted({slot for slot, _ in u.slots})
    target: dict[str, Any]
    if kind == "positive":
        if style == "harness" and spoken:
            ordered = sorted(spoken, key=lambda s: _rank(f"greq:{key}:{s}"))
            required[u.intent] = sorted(ordered[: min(len(ordered), _int(f"gcnt:{key}", 1, 2))])
        target = {"content": "", "tool_calls": [{"name": u.intent, "arguments": dict(u.slots)}]}
    elif kind == "clarify":
        missing_options = [s for s in core_slots.get(u.intent, ()) if s not in spoken]
        if not missing_options:
            return None
        missing = min(missing_options, key=lambda p: _rank(f"req:{u.item_id}:{p}"))
        gold_req = [missing]
        if spoken:
            gold_req.append(min(spoken, key=lambda p: _rank(f"keep:{u.item_id}:{p}")))
        required[u.intent] = sorted(gold_req)
        templates = CLARIFY_TEMPLATES[u.language]
        template = templates[_int(f"tpl:{key}", 0, len(templates) - 1)]
        label = SLOT_NAMES_AR[missing] if u.language == "ar" else missing.replace("_", " ")
        target = {"content": template.format(name=label), "tool_calls": []}
    else:
        templates = DECLINE_TEMPLATES[u.language]
        target = {
            "content": templates[_int(f"dec:{key}", 0, len(templates) - 1)],
            "tool_calls": [],
        }
    record: dict[str, Any] = {
        "id": key,
        "kind": kind,
        "modality": modality,
        "source": u.source,
        "language": u.language,
        "speaker_group": u.speaker_group if modality == "speech" else None,
        "upstream": {"repo": u.repo, "revision": u.revision, "file": u.file, "row": u.row_index},
        "system": _system(style, u.language, key),
        "prompt_style": style,
        "tools": tools,
        "required": dict(sorted(required.items())),
        "history": [],
        "user_text": u.transcript if modality == "text" else None,
        "audio_relpath": None,
        "audio_sha256": None,
        "target": target,
    }
    if modality == "speech":
        rel = Path("audio") / "s2a_train" / f"{u.item_id}.{u.audio_ext}"
        (audio_root / rel).parent.mkdir(parents=True, exist_ok=True)
        (audio_root / rel).write_bytes(u.audio_bytes)
        record["audio_relpath"] = str(rel)
        record["audio_sha256"] = hashlib.sha256(u.audio_bytes).hexdigest()
    return record


_HERMES_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_HERMES_RESULT = re.compile(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", re.DOTALL)
_HERMES_TOOLS = re.compile(r"<tools>\s*(\[.*\])\s*</tools>", re.DOTALL)


def _hermes_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for blob in _HERMES_CALL.findall(text):
        call = json.loads(blob)
        args = call["arguments"]
        calls.append(
            {"name": call["name"], "arguments": json.loads(args) if isinstance(args, str) else args}
        )
    return calls


def hermes_examples() -> list[dict[str, Any]]:
    path = Path(hf_hub_download(HERMES[0], HERMES_FILE, repo_type="dataset", revision=HERMES[1]))
    out: list[dict[str, Any]] = []
    for conv in json.loads(path.read_text(encoding="utf-8")):
        turns = conv["conversations"]
        match = _HERMES_TOOLS.search(turns[0]["value"]) if turns[0]["from"] == "system" else None
        if match is None:
            continue
        try:
            tools = json.loads(match.group(1))
            history: list[dict[str, Any]] = []
            for idx, turn in enumerate(turns[1:], start=1):
                if turn["from"] == "human":
                    history.append({"role": "user", "content": turn["value"]})
                elif turn["from"] == "gpt":
                    calls = _hermes_calls(turn["value"])
                    kind = (
                        "replay_followup"
                        if any(h["role"] == "tool" for h in history)
                        else "replay_call"
                    )
                    text = _HERMES_CALL.sub("", turn["value"]).strip()
                    if calls or (kind == "replay_followup" and len(text) <= 600):
                        out.append(
                            {
                                "id": f"hermes:{conv['id']}:{idx}",
                                "kind": kind,
                                "modality": "text",
                                "source": "hermes_func_calling",
                                "language": "en",
                                "speaker_group": None,
                                "upstream": {
                                    "repo": HERMES[0],
                                    "revision": HERMES[1],
                                    "file": HERMES_FILE,
                                    "row": conv["id"],
                                },
                                "system": HERMES_SYSTEM + "\n\nList of tools:",
                                "prompt_style": "hermes",
                                "tools": tools,
                                "required": {},
                                "history": json.loads(json.dumps(history)),
                                "user_text": None,
                                "audio_relpath": None,
                                "audio_sha256": None,
                                "target": {"content": "" if calls else text, "tool_calls": calls},
                            }
                        )
                    history.append(
                        {
                            "role": "assistant",
                            "content": "" if calls else turn["value"],
                            "tool_calls": [
                                {"id": f"call_{idx}_{i}", "type": "function", "function": c}
                                for i, c in enumerate(calls)
                            ],
                        }
                    )
                elif turn["from"] == "tool":
                    last = history[-1].get("tool_calls", []) if history else []
                    for i, blob in enumerate(_HERMES_RESULT.findall(turn["value"])):
                        result = json.loads(blob)
                        call_id = last[i]["id"] if i < len(last) else f"call_{idx}_{i}"
                        content = json.dumps(result.get("content", result), ensure_ascii=False)
                        history.append(
                            {"role": "tool", "tool_call_id": call_id, "content": content}
                        )
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    small = [e for e in out if len(json.dumps(e, ensure_ascii=False)) <= 9000]
    chosen: list[dict[str, Any]] = []
    for kind, quota in HERMES_QUOTA.items():
        pool = sorted((e for e in small if e["kind"] == kind), key=lambda e: _rank(e["id"]))
        chosen.extend(pool[:quota])
    return chosen


def _split_kinds(pool: Sequence[Utterance], quota: Mapping[str, int]) -> dict[str, list[Utterance]]:
    ranked = sorted(pool, key=lambda u: _rank(f"pool:{u.item_id}"))
    out: dict[str, list[Utterance]] = {}
    start = 0
    for kind in ("positive", "clarify", "no_tool"):
        out[kind] = ranked[start : start + quota[kind]]
        start += quota[kind]
    return out


def build(repo_root: Path) -> dict[str, Any]:
    track3 = repo_root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    metadata = slurp_metadata(track3 / "audio")
    excluded = test_exclusions(metadata)

    def allowed(u: Utterance) -> bool:
        speaker_ok = u.language == "en" or u.speaker_group not in excluded["speakers"]
        if not (
            _eligible(u)
            and {slot for slot, _ in u.slots}
            <= set(catalog[u.intent]["function"]["parameters"]["properties"])
            and speaker_ok
            and " ".join(u.transcript.casefold().split()) not in excluded["texts"]
        ):
            return False
        try:
            decode_and_validate_audio_bytes(
                u.audio_bytes, source_name=u.item_id, max_duration_s=30.0
            )
        except AudioValidationError:
            return False
        return True

    english = [u for u in iter_slurp_train(metadata) if allowed(u)]
    arabic = [u for u in iter_massive_train() if allowed(u)]
    core_slots = core_slots_by_intent([*english, *arabic], catalog)
    ar_quota = {k: round(len(arabic) * share) for k, share in AR_KIND_SHARE.items()}
    ar_quota["positive"] = len(arabic) - ar_quota["clarify"] - ar_quota["no_tool"]

    records: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    en_speech = _split_kinds(english, EN_SPEECH_QUOTA)
    used = {u.item_id for kinds in en_speech.values() for u in kinds}
    en_text = _split_kinds([u for u in english if u.item_id not in used], TEXT_QUOTA)
    for modality, groups in (
        ("speech", en_speech),
        ("speech", _split_kinds(arabic, ar_quota)),
        ("text", en_text),
    ):
        for kind, utterances in groups.items():
            for u in utterances:
                rec = slu_example(u, kind, modality, catalog, core_slots, track3)
                if rec is None:
                    rec = slu_example(u, "positive", modality, catalog, core_slots, track3)
                assert rec is not None
                records.append(rec)
                counts[f"{modality}:{u.language}:{rec['kind']}"] += 1
    for rec in hermes_examples():
        records.append(rec)
        counts[f"text:en:{rec['kind']}"] += 1
    records.sort(key=lambda r: r["id"])
    out = track3 / "s2a" / "train_manifest.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records),
        encoding="utf-8",
    )
    harness_gold_req = Counter(
        f"{r['modality']}:{r['kind']}"
        for r in records
        if r["prompt_style"] == "harness"
        and (
            (r["kind"] == "positive" and r["target"]["tool_calls"][0]["name"] in r["required"])
            or (r["kind"] == "clarify" and bool(r["required"]))
        )
    )
    summary = {
        "n_examples": len(records),
        "counts": dict(sorted(counts.items())),
        "harness_gold_required": dict(sorted(harness_gold_req.items())),
        "core_slot_intents": len(core_slots),
        "pool": {"english_eligible": len(english), "arabic_eligible": len(arabic)},
        "manifest_sha256": sha256_file(out),
    }
    (track3 / "s2a" / "train_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def locked_eval_hashes(track3: Path) -> dict[str, set[str]]:
    """Speaker groups and audio sha256 of every locked diag-3a evaluation item."""
    speakers: set[str] = set()
    audio: set[str] = set()
    for path in sorted((track3 / "manifests").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if "speaker_group" in item:
                speakers.add(item["speaker_group"])
            sha = item.get("audio_sha256")
            audio.update(sha if isinstance(sha, list) else [sha] if sha else [])
    return {"speakers": speakers, "audio": audio}


def load_manifest(track3: Path) -> list[dict[str, Any]]:
    path = track3 / "s2a" / "train_manifest.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def leakage_report(records: Iterable[Mapping[str, Any]], track3: Path) -> dict[str, int]:
    locked = locked_eval_hashes(track3)
    report: Counter[str] = Counter()
    for r in records:
        report["examples"] += 1
        overlap = r["speaker_group"] in locked["speakers"]
        report["ar_speaker_overlap"] += overlap and r["language"] == "ar"
        report["en_speaker_overlap_flagged"] += overlap and r["language"] == "en"
        report["audio_overlap"] += r["audio_sha256"] in locked["audio"]
        report["forbidden_source"] += any(
            s in r["source"] for s in ("slurp_tn", "audiofc", "audio-fc", "massive_ar_test")
        )
        report["forbidden_source"] += any(
            s in r["upstream"]["repo"] for s in ("SLURP-TN", "audio-fc", "Speech-MASSIVE-test")
        )
        report["test_split_file"] += "test" in r["upstream"]["file"]
    return dict(report)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    track3 = args.repo_root.resolve() / "artifacts" / "track3"
    if not args.verify:
        print(json.dumps(build(args.repo_root.resolve()), indent=2))
    report = leakage_report(load_manifest(track3), track3)
    print(json.dumps(report))
    bad = {
        k: v for k, v in report.items() if k not in {"examples", "en_speaker_overlap_flagged"} and v
    }
    if bad:
        raise SystemExit(f"leakage: {bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

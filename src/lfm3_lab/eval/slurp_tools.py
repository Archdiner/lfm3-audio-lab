"""SLURP-ontology spoken action benchmark: one converter, one tool catalog, one grader.

SLURP (English), Speech-MASSIVE (Arabic) and SLURP-TN (Tunisian) share the SLURP ontology: an
intent named `scenario_action` plus bracketed slot spans. Each intent becomes one tool whose
string parameters are the slot types seen with it; each annotated utterance becomes one gold call.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lfm3_lab.eval.tool_xml import ToolCall, parse_tool_output, schema_errors

CANDIDATE_TOOL_COUNT = 15

INTENT_DESCRIPTIONS: dict[str, str] = {
    "alarm_query": "List or check the alarms that are currently set.",
    "alarm_remove": "Delete or turn off an existing alarm.",
    "alarm_set": "Create a new alarm.",
    "audio_volume_down": "Lower the speaker volume.",
    "audio_volume_mute": "Mute the speaker or silence audio output.",
    "audio_volume_other": "Other speaker volume requests, such as asking for the current level.",
    "audio_volume_up": "Raise the speaker volume.",
    "calendar_query": "Look up events or reminders on the calendar.",
    "calendar_remove": "Delete an event or reminder from the calendar.",
    "calendar_set": "Add an event or reminder to the calendar.",
    "cooking_recipe": "Find a recipe or cooking instructions.",
    "datetime_convert": "Convert a time or date between time zones or formats.",
    "datetime_query": "Ask for the current date, time or day.",
    "email_addcontact": "Add a person or email address to the contacts.",
    "email_query": "Check, search or read emails.",
    "email_querycontact": "Look up details of a saved contact.",
    "email_sendemail": "Write and send an email or reply to one.",
    "general_greet": "Greet the assistant or make small talk.",
    "general_joke": "Ask the assistant to tell a joke.",
    "general_quirky": "Chit-chat or an odd request that fits no other tool.",
    "iot_cleaning": "Start or control a robot vacuum or cleaning device.",
    "iot_coffee": "Make coffee with the connected coffee machine.",
    "iot_hue_lightchange": "Change the color or scene of the smart lights.",
    "iot_hue_lightdim": "Dim the smart lights.",
    "iot_hue_lightoff": "Turn the smart lights off.",
    "iot_hue_lighton": "Turn the smart lights on.",
    "iot_hue_lightup": "Make the smart lights brighter.",
    "iot_wemo_off": "Switch off a smart plug or connected appliance.",
    "iot_wemo_on": "Switch on a smart plug or connected appliance.",
    "lists_createoradd": "Create a list or add an item to a list.",
    "lists_query": "Read or check the contents of a list.",
    "lists_remove": "Remove an item from a list or delete a list.",
    "music_dislikeness": "Record that the user dislikes a song, artist or genre.",
    "music_likeness": "Record that the user likes a song, artist or genre.",
    "music_query": "Ask about the music that is playing, such as its title or artist.",
    "music_settings": "Change playback settings such as shuffle or repeat.",
    "news_query": "Get news headlines or news on a topic.",
    "play_audiobook": "Play or resume an audiobook.",
    "play_game": "Start a game.",
    "play_music": "Play music: a song, artist, album, genre or playlist.",
    "play_podcasts": "Play a podcast or podcast episode.",
    "play_radio": "Play a radio station.",
    "qa_currency": "Answer questions about currencies and exchange rates.",
    "qa_definition": "Define or explain a word or term.",
    "qa_factoid": "Answer a general knowledge question.",
    "qa_maths": "Solve a math question or calculation.",
    "qa_stock": "Get a stock price or market information.",
    "recommendation_events": "Recommend events or things to do.",
    "recommendation_locations": "Recommend places such as restaurants or shops.",
    "recommendation_movies": "Recommend movies to watch.",
    "social_post": "Post a message or complaint on social media.",
    "social_query": "Check updates or activity on social media.",
    "takeaway_order": "Order takeaway food or delivery.",
    "takeaway_query": "Ask about a takeaway order or restaurant delivery options.",
    "transport_query": "Ask about public transport schedules or trips.",
    "transport_taxi": "Book a taxi or ride.",
    "transport_ticket": "Book a train, bus or plane ticket.",
    "transport_traffic": "Ask about traffic conditions on the road.",
    "weather_query": "Get the weather or forecast.",
}

SLOT_DESCRIPTIONS: dict[str, str] = {
    "alarm_type": "kind of alarm, such as wake up",
    "app_name": "name of an app",
    "artist_name": "name of a music artist",
    "audiobook_author": "author of an audiobook",
    "audiobook_name": "title of an audiobook",
    "business_name": "name of a business or restaurant",
    "business_type": "type of business, such as pharmacy",
    "change_amount": "amount of a change, such as 20 percent",
    "coffee_type": "kind of coffee",
    "color_type": "a color",
    "cooking_type": "cooking method",
    "currency_name": "name of a currency",
    "date": "a date or day",
    "definition_word": "word or term to define",
    "device_type": "a device or appliance",
    "drink_type": "kind of drink",
    "email_address": "an email address",
    "email_folder": "an email folder, such as inbox",
    "event_name": "name of an event or reminder",
    "food_type": "kind of food or dish",
    "game_name": "name of a game",
    "general_frequency": "how often something happens, such as every day",
    "house_place": "a room or place in the house",
    "ingredient": "a cooking ingredient",
    "joke_type": "kind of joke",
    "list_name": "name of a list",
    "meal_type": "a meal, such as dinner",
    "media_type": "a media or social platform",
    "movie_name": "title of a movie",
    "movie_type": "movie genre",
    "music_album": "name of an album",
    "music_descriptor": "description of music",
    "music_genre": "music genre",
    "news_topic": "news topic",
    "order_type": "order type, such as delivery or takeaway",
    "person": "name of a person",
    "personal_info": "a piece of personal contact information",
    "place_name": "name of a place or location",
    "player_setting": "a playback setting",
    "playlist_name": "name of a playlist",
    "podcast_descriptor": "description of a podcast",
    "podcast_name": "name of a podcast",
    "radio_name": "name of a radio station",
    "relation": "relationship to the user, such as mom",
    "song_name": "title of a song",
    "time": "a clock time",
    "time_zone": "a time zone",
    "timeofday": "part of the day, such as morning",
    "transport_agency": "transport company",
    "transport_descriptor": "description of a transport option",
    "transport_name": "name of a train, bus or flight",
    "transport_type": "mode of transport, such as train",
    "weather_descriptor": "weather condition, such as rain",
}

# Slots whose values are numbers, dates or times; scored as a separate sub-score.
NUMERIC_TEMPORAL_SLOTS: frozenset[str] = frozenset(
    {"date", "time", "timeofday", "change_amount", "general_frequency"}
)
# Intents that remove, switch off, mute or reject; each has a positive sibling in its scenario.
NEGATIVE_POLARITY_INTENTS: frozenset[str] = frozenset(
    {
        "alarm_remove",
        "calendar_remove",
        "lists_remove",
        "iot_hue_lightoff",
        "iot_wemo_off",
        "audio_volume_mute",
        "music_dislikeness",
    }
)

SYSTEM_PROMPT = (
    "You are a voice assistant. Answer the user's request by calling exactly one of the supplied "
    "tools. Fill only the parameters the user mentioned, copying each value as the words were "
    "spoken, in the language they were spoken. Do not translate, expand or reformat values."
)

_BRACKET_RE = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]*?)\s*\]")
_ARABIC_MARKS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ALEF_ETC = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"})  # noqa: RUF001

Slots = tuple[tuple[str, str], ...]


def parse_bracket_annotation(annotation: str) -> Slots:
    """`set [time : seven am]` -> (("time", "seven am"),)."""
    return tuple((slot.strip(), value.strip()) for slot, value in _BRACKET_RE.findall(annotation))


def parse_slurp_slot_list(slots: Sequence[str]) -> Slots:
    """The HF SLURP mirror's `["date=tuesday"]` form."""
    return tuple((s.split("=", 1)[0].strip(), s.split("=", 1)[1].strip()) for s in slots)


def has_repeated_slot_type(slots: Slots) -> bool:
    return len({slot for slot, _ in slots}) != len(slots)


def gold_call(intent: str, slots: Slots) -> ToolCall:
    if intent not in INTENT_DESCRIPTIONS:
        raise ValueError(f"Intent outside the SLURP ontology: {intent!r}")
    if has_repeated_slot_type(slots):
        raise ValueError(f"Repeated slot type cannot map to one argument: {slots!r}")
    return ToolCall(name=intent, arguments=dict(slots))


def call_sha256(call: ToolCall) -> str:
    payload = json.dumps(
        {"name": call.name, "arguments": call.arguments}, ensure_ascii=False, sort_keys=True
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_tool_catalog(slot_types_by_intent: Mapping[str, Iterable[str]]) -> dict[str, Any]:
    """OpenAI-style tool definitions, one per intent, with string parameters per slot type."""
    catalog: dict[str, Any] = {}
    for intent in sorted(INTENT_DESCRIPTIONS):
        slot_types = sorted(set(slot_types_by_intent.get(intent, ())))
        unknown = [s for s in slot_types if s not in SLOT_DESCRIPTIONS]
        if unknown:
            raise ValueError(f"Slot types outside the SLURP ontology: {unknown}")
        catalog[intent] = {
            "type": "function",
            "function": {
                "name": intent,
                "description": INTENT_DESCRIPTIONS[intent],
                "parameters": {
                    "type": "object",
                    "properties": {
                        s: {"type": "string", "description": f"The {SLOT_DESCRIPTIONS[s]}."}
                        for s in slot_types
                    },
                    "additionalProperties": False,
                },
            },
        }
    return catalog


def _rank(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def candidate_tool_names(
    item_key: str, gold_intent: str, catalog_names: Sequence[str]
) -> list[str]:
    """Gold, every same-scenario sibling, then seeded fill to 15, in a seeded order."""
    scenario = gold_intent.split("_", 1)[0]
    chosen = [n for n in catalog_names if n.split("_", 1)[0] == scenario]
    others = sorted(
        (n for n in catalog_names if n not in chosen),
        key=lambda n: _rank(f"diag-3a:distractor:{item_key}:{n}"),
    )
    chosen.extend(others[: CANDIDATE_TOOL_COUNT - len(chosen)])
    if gold_intent not in chosen or len(chosen) != CANDIDATE_TOOL_COUNT:
        raise ValueError(f"Bad candidate set for {item_key}: {chosen}")
    return sorted(chosen, key=lambda n: _rank(f"diag-3a:order:{item_key}:{n}"))


def normalize_slot_value(value: str) -> str:
    """Symmetric slot canonicalizer (slot_norm_v1) for English, Arabic and Tunisian values."""
    text = unicodedata.normalize("NFC", value).translate(_DIGITS)
    text = _ARABIC_MARKS_RE.sub("", text).translate(_ALEF_ETC).casefold()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def _canonical_arguments(arguments: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in arguments.items():
        if value is None:
            continue
        norm = normalize_slot_value(value if isinstance(value, str) else json.dumps(value))
        if norm:
            out[key] = norm
    return out


@dataclass(frozen=True, slots=True)
class SluGrade:
    """Deterministic grade of one prediction against one gold call."""

    parse_ok: bool
    schema_valid: bool
    n_calls: int
    tool_correct: bool
    exact_call: bool
    slot_tp: int
    slot_fp: int
    slot_fn: int
    numeric_total: int
    numeric_correct: int
    negative_polarity: bool
    pred_name: str | None
    error: str | None


def grade_slu(gold: ToolCall, raw_text: str, tools: Sequence[Mapping[str, Any]]) -> SluGrade:
    parsed = parse_tool_output(raw_text, tools)
    calls = parsed.calls
    gold_args = _canonical_arguments(gold.arguments)
    pred_args = _canonical_arguments(calls[0].arguments) if len(calls) == 1 else {}
    tool_correct = parsed.ok and len(calls) == 1 and calls[0].name == gold.name

    gold_pairs = set(gold_args.items())
    pred_pairs = {pair for call in calls for pair in _canonical_arguments(call.arguments).items()}
    numeric_keys = [k for k in gold_args if k in NUMERIC_TEMPORAL_SLOTS]

    errors = schema_errors(calls, tools)
    error = parsed.error
    if error is None and not calls:
        error = "No tool call."
    elif error is None and len(calls) > 1:
        error = f"{len(calls)} calls instead of one."
    elif error is None and not tool_correct:
        error = f"Wrong tool {calls[0].name}."
    elif error is None and pred_args != gold_args:
        error = "Argument mismatch."
    return SluGrade(
        parse_ok=parsed.ok,
        schema_valid=parsed.ok and not errors,
        n_calls=len(calls),
        tool_correct=tool_correct,
        exact_call=tool_correct and pred_args == gold_args,
        slot_tp=len(gold_pairs & pred_pairs),
        slot_fp=len(pred_pairs - gold_pairs),
        slot_fn=len(gold_pairs - pred_pairs),
        numeric_total=len(numeric_keys),
        numeric_correct=sum(
            1 for k in numeric_keys if tool_correct and pred_args.get(k) == gold_args[k]
        ),
        negative_polarity=gold.name in NEGATIVE_POLARITY_INTENTS,
        pred_name=calls[0].name if len(calls) == 1 else None,
        error=error,
    )

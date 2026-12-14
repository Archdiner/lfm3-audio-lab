"""AudioFC model inputs, tool feedback and deterministic lookup fixtures."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator, FormatChecker, ValidationError
from pydantic import BaseModel, ConfigDict, Field


class _Schema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Call(_Schema):
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    id: str | None = Field(default=None, min_length=1)


class _Prediction(_Schema):
    calls: list[_Call] = Field(default_factory=list)
    response_text: str | None = None
    generation_meta: dict[str, Any] = Field(default_factory=dict)


_STOPWORDS = {"a", "an", "and", "at", "for", "in", "my", "near", "of", "the", "to"}
_SPOKEN_NUMBERS = {
    word: str(number)
    for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve "  # noqa: SIM905
        "thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(),
        1,
    )
}
_MIN_PLURAL_LENGTH = 5
_MIN_PREFIX_LENGTH = 3
_SEARCH_FIELDS = {
    "task_search": ("title", "description", "search_text"),
    "support_ticket_list": ("subject", "body", "search_text"),
}
_SPECIAL_READS = {
    ("route_plan", "route_plan", "travel_local", "plan", "route"),
    ("vehicle_route_plan", "vehicle_route_plan", "automotive", "plan", "vehicle_route"),
    ("product_compare", "product_compare", "commerce", "compare", "product"),
}


def is_read(function: dict[str, Any]) -> bool:
    """Only declared reads and the known route/compare tools have mock results."""
    meta = function["x-audiofc"]
    return (
        meta["action"] in {"search", "list", "get"}
        or (
            meta["tool_id"],
            function["name"],
            meta["domain"],
            meta["action"],
            meta["object"],
        )
        in _SPECIAL_READS
    )


def _tokens(value: str) -> list[str]:
    value = unicodedata.normalize("NFKD", value.casefold())
    # A dimension is one term: a 3D size must not match a 2D substring.
    value = re.sub(r"(?<=\d)\s*[x\u00d7]\s*(?=\d)", "x", value)
    tokens = []
    for token in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", value):
        # After a quantity, even a stopword can be a unit (for example "12 in").
        if token in _STOPWORDS and not (tokens and tokens[-1][0].isdigit()):
            continue
        stem = token
        if token in _SPOKEN_NUMBERS:
            stem = _SPOKEN_NUMBERS[token]
        elif token.isalpha() and len(token) >= _MIN_PLURAL_LENGTH and token.endswith("ies"):
            stem = token[:-3] + "y"
        elif token.isalpha() and len(token) >= _MIN_PLURAL_LENGTH and token.endswith("s") and not token.endswith("ss"):
            stem = token[:-1]
        tokens.append(stem)
    return tokens


def _compounds(words: list[str]):
    # Joining may remove spoken spaces, but cannot splice separate numbers together.
    for start in range(len(words)):
        word = ""
        for end in range(start, len(words)):
            if word and word[-1].isdigit() and words[end][0].isdigit():
                break
            word += words[end]
            yield start, end + 1, word


def _search_matches(query: str, text: str, *, prefixes: bool = True) -> bool:
    """Retrieve whole terms/compounds and alphabetic keyword prefixes of 3+ letters."""
    words, available = _tokens(query), _tokens(text)
    joined = {word for _, _, word in _compounds(available)}
    reachable = {0}
    for start, end, word in _compounds(words):
        if start in reachable and (
            word in joined
            or (
                prefixes
                and word.isalpha()
                and len(word) >= _MIN_PREFIX_LENGTH
                and any(token.isalpha() and token.startswith(word) for token in available)
            )
        ):
            reachable.add(end)
    return len(words) in reachable


def _place_matches(actual: str, requested: str) -> bool:
    """Accept a complete place name with optional administrative suffix/initials."""
    components = [re.findall(r"[a-z0-9]+", p.casefold()) for p in actual.split(",")]
    place, *suffixes = components
    words = re.findall(r"[a-z0-9]+", requested.casefold())
    for length in range(len(place), 0, -1):
        if words[:length] != place[:length]:
            continue
        # Don't accept arbitrary prefixes; a shorter place must also name its region.
        if length < len(place) and place[:length] not in suffixes:
            continue
        suffix = words[length:]
        if not suffix or suffix == [w for part in suffixes for w in part]:
            return True
        if suffixes and suffix == ["".join(w[0] for w in part) if len(part) > 1 else "".join(part) for part in suffixes]:
            return True
    return False


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        value = list(value.values())
    return " ".join(_text(item) for item in value) if isinstance(value, list) else ""


def parse_datetime(value: str, timezone: str | None = None) -> datetime:
    """Resolve a timestamp, rejecting ambiguous or nonexistent local clock times."""
    parsed = datetime.fromisoformat(value.upper().replace("Z", "+00:00"))  # noqa: FURB162
    if parsed.utcoffset() is None:
        if timezone is None:
            raise ValueError("A date-time filter requires a timezone.")
        zone = ZoneInfo(timezone)
        instants = {
            instant
            for fold in (0, 1)
            if (instant := parsed.replace(tzinfo=zone, fold=fold).astimezone(UTC)).astimezone(zone).replace(tzinfo=None)
            == parsed
        }
        if len(instants) != 1:
            raise ValueError("Ambiguous or nonexistent local timestamp.")
        return instants.pop()
    return parsed


def _optional(name: str, row: dict, schema: dict) -> bool:
    return (
        name not in row
        and name not in schema.get("required", [])
        and name not in {"id", "ids"}
        and not name.endswith(("_id", "_ids"))
    )


def _matches(row: dict, arguments: dict, schema: dict, fields: tuple | None) -> bool:
    searchable = row if fields is None else [row.get(k, "") for k in fields]
    if any(
        name in arguments and not _search_matches(str(arguments[name]), _text(searchable), prefixes=name == "query")
        for name in ("query", "near")
    ):
        return False
    if "start_at" in arguments or "end_at" in arguments:
        if "start_at" not in row or "end_at" not in row:
            return False
        if "start_at" in arguments and parse_datetime(row["end_at"]) <= parse_datetime(arguments["start_at"]):
            return False
        if "end_at" in arguments and parse_datetime(row["start_at"]) >= parse_datetime(arguments["end_at"]):
            return False
    for name, value in arguments.items():
        if name in {"query", "near", "limit", "start_at", "end_at"}:
            continue
        if name == "customer_id" and value == "current":
            continue
        if name == "max_price":
            if not isinstance(row.get("price"), (int, float)) or row["price"] > value:
                return False
            continue
        if name == "service_category" and "service_categories" in row:
            if value not in row["service_categories"]:
                return False
            continue
        # Ordinary optional filters absent from a partial fixture are unconstrained.
        if _optional(name, row, schema):
            continue
        actual = row.get(name)
        field = schema.get("properties", {}).get(name, {})
        if field.get("format") == "date-time" or field.get("x-audiofc-local-datetime"):
            if actual is None or parse_datetime(actual) != parse_datetime(value):
                return False
        elif isinstance(actual, str) and isinstance(value, str):
            aliases: dict[str, str] = field.get("x-audiofc-string-aliases", {})
            actual = aliases.get(actual.casefold(), actual)
            requested = aliases.get(value.casefold(), value)
            literal = (
                name in {"id", "ids"}
                or name.endswith(("_id", "_ids", "path", "paths"))
                or field.keys() & {"enum", "const", "pattern", "format"}
            )
            place = name in {
                "city",
                "destination",
                "origin",
                "location",
            } or name.endswith(("_city", "_location"))
            matches = (
                actual == requested
                if literal
                else (actual.casefold() == requested.casefold() or (place and _place_matches(actual, requested)))
            )
            if not matches:
                return False
        elif actual != value:
            return False
    return True


def _project(value: Any, schema: dict) -> Any:
    """Return only fields declared by the tool's response schema."""
    if schema.get("type") == "object" and isinstance(value, dict):
        return {name: _project(value[name], field) for name, field in schema.get("properties", {}).items() if name in value}
    if schema.get("type") == "array" and isinstance(value, list):
        return [_project(item, schema.get("items", {})) for item in value]
    return value


def resolve(reference: dict, function: dict, arguments: dict) -> dict:
    """Resolve a schema-validated read; missing fixture coverage raises LookupError."""
    meta, schema = function["x-audiofc"], function["parameters"]
    key = meta["tool_id"]
    if not is_read(function):
        raise ValueError("Only read calls have mock results.")
    if key not in reference["mock_world"]:
        raise LookupError("No mock results for " + function["name"])
    effective = {name: field["default"] for name, field in schema["properties"].items() if "default" in field}
    effective.update(arguments)
    for name, field in schema["properties"].items():
        if name in effective and isinstance(effective[name], str):
            aliases: dict[str, str] = field.get("x-audiofc-string-aliases", {})
            effective[name] = aliases.get(effective[name].casefold(), effective[name])
            if name in {"query", "near"}:
                for alias, replacement in aliases.items():
                    effective[name] = re.sub(
                        r"(?<!\w)" + re.escape(alias) + r"(?!\w)",
                        lambda _: replacement,  # noqa: B023 - re.sub calls this immediately.
                        effective[name],
                        flags=re.IGNORECASE,
                    )
        if field.get("x-audiofc-local-datetime") and name in effective:
            effective[name] = parse_datetime(effective[name], reference["context"]["user_timezone"]).isoformat()
    rows = reference["mock_world"][key]
    if meta["action"] in {"search", "list"}:
        if key == "wishlist_item_list" and "wishlist_id" not in effective and any("wishlist_id" in row for row in rows):
            primary = {row["wishlist_id"] for row in rows if row.get("is_primary") is True and "wishlist_id" in row}
            if len(primary) != 1:
                raise ValueError("No primary wishlist mapping.")
            effective["wishlist_id"] = primary.pop()
        matched = [row for row in rows if _matches(row, effective, schema, _SEARCH_FIELDS.get(key))]
        if key == "order_list":
            matched.sort(key=lambda row: str(row.get("created_at", "")), reverse=True)
        if isinstance(effective.get("limit"), int):
            matched = matched[: effective["limit"]]
        result = {"items": matched}
    elif meta["action"] == "compare":
        comparisons = []
        for product_id in effective["product_ids"]:
            product = _one([row for row in rows if row.get("product_id") == product_id])
            attributes = [
                _one([item for item in product["attributes"] if item["attribute"] == attribute])
                for attribute in effective["attributes"]
            ]
            comparisons.append({"product_id": product_id, "attributes": attributes})
        result = {"comparisons": comparisons}
    elif meta["action"] == "plan":
        result = _one(
            [
                row
                for row in rows
                if all(
                    _optional(name, row, schema)
                    or ((name in row) == (name in effective) and (name not in effective or row[name] == effective[name]))
                    for name in schema["properties"]
                )
            ]
        )
    else:
        ids = [name for name in effective if name.endswith("_id")]
        if len(ids) != 1:
            raise ValueError("A get call requires one ID argument.")
        result = _one([row for row in rows if row.get(ids[0]) == effective[ids[0]]])
    return _project(result, meta["returns"])


def _one(rows: list[dict]) -> dict:
    if not rows:
        raise LookupError("No matching mock result.")
    if len(rows) != 1:
        raise ValueError("Ambiguous mock result.")
    return rows[0]


def public_tool_schema(value: Any) -> Any:
    """Copy tool schemas for model and judge inputs, omitting scoring annotations."""
    if isinstance(value, list):
        return [public_tool_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key.startswith("x-audiofc"):
            continue
        # Property names and literal JSON values are part of the tool contract.
        if key in {"enum", "const", "default", "examples"}:
            result[key] = item
        elif key in {
            "properties",
            "patternProperties",
            "$defs",
            "definitions",
            "dependentSchemas",
            "dependencies",
        }:
            result[key] = {name: public_tool_schema(schema) for name, schema in item.items()}
        else:
            result[key] = public_tool_schema(item)
    return result


CONTEXT_PROMPT = """Use only the supplied tools. Call an applicable tool when its
required inputs are known. Use specialised tools directly when they already accept
the supplied information; use search/list tools to resolve missing backend IDs.
Respect schema defaults and required confirmation before protected actions.
Compose requested text without inventing facts, commitments or sender names.
Use IANA timezone identifiers.
Interpret relative dates using the frozen conversation datetime
and user timezone. A future month/day without a year means its next occurrence.
Ask for missing information or confirmation, or explain that no tool applies,
with a concise plain text reply.
"""
SUBMISSION_PROMPT = """Tool calls are recorded for evaluation rather than executed.
A recorded acknowledgement confirms receipt of a call. Do not repeat an
acknowledged call or claim it was executed. Finish once you have submitted the
requested calls.
"""
SEQUENTIAL_PROMPT = """Lookup tools return mock results. Use those results when later
calls require information that was not already available.
"""

ACKNOWLEDGEMENT = '{"status":"recorded","executed":false}'
CALL_LIMIT = 5


def decode_row(row: dict[str, Any]) -> dict[str, Any]:
    """Decode structured parquet columns, leaving encoded audio untouched."""
    row = dict(row)
    for key in ("tools", "expected_outputs"):
        row[key] = [json.loads(value) if isinstance(value, str) else value for value in row[key]]
    for key in ("tool_sets", "mock_world"):
        if isinstance(row[key], str):
            row[key] = json.loads(row[key])
    return row


def output_error(output: dict[str, Any]) -> str | None:
    """Check whether generation produced a usable response."""
    meta = output.get("generation_meta", {})
    if reason := meta.get("input_error"):
        return str(reason)
    if meta.get("finish_reason") == "length":
        return "Model output was truncated."
    if meta.get("invalid_tool_calls"):
        return "Model output contained invalid or legacy tool calls."
    return None


async def predict(
    row: dict[str, Any],
    invoke: Callable[[list[dict[str, Any]], list[dict[str, Any]]], Awaitable[dict[str, Any]]],
    *,
    revision: str,
    version: str = "v1.0",
    candidate_count: int = 20,
) -> dict[str, Any]:
    """Run one audio example with native tool feedback and retain the full trace."""
    row = decode_row(row)
    sequential = row["task"] == "sequential_dependent_calls"
    system = CONTEXT_PROMPT + SUBMISSION_PROMPT
    if sequential:
        system += SEQUENTIAL_PROMPT
    system += "Frozen conversation context: " + json.dumps(row["context"], ensure_ascii=False)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    audio_columns = {turn_id: f"user_audio_{index + 1}" for index, turn_id in enumerate(row["user_audio_turn_ids"])}
    after_turn = row["expected_outputs"][0]["after_turn"]
    checkpoint = next(i for i, turn in enumerate(row["turns"]) if turn["id"] == after_turn)
    for turn in row["turns"][: checkpoint + 1]:
        content = [{"type": "audio", "audio": row[audio_columns[turn["id"]]]}] if turn["role"] == "user" else turn["content"]
        messages.append({"role": turn["role"], "content": content})
    offered = {tool["function"]["name"]: tool for tool in row["tools"]}
    tools = [public_tool_schema(offered[name]) for name in row["tool_sets"][str(candidate_count)]]
    contracts = {name: tool["function"] for name, tool in offered.items()}
    public = {tool["function"]["name"]: tool["function"] for tool in tools}
    calls, texts, events = [], [], []
    output = _Prediction()

    def finish(reason: str, error: str | None = None) -> dict[str, Any]:
        prediction = output.model_copy(
            update={
                "calls": calls,
                "response_text": "\n".join(texts) or None,
                "generation_meta": {
                    **output.generation_meta,
                    "interaction": {
                        "mode": "continued",
                        "sequential": sequential,
                        "events": events,
                        "stop_reason": reason,
                        "error": error,
                        "call_count": len(calls),
                        "call_limit": CALL_LIMIT,
                    },
                },
            }
        ).model_dump(mode="json")
        prediction["generation_meta"].update(
            dataset_revision=revision, dataset_version=version, candidate_count=candidate_count
        )
        return {"id": row["id"], **prediction}

    while True:
        try:
            response = await invoke(list(messages), tools)
        except Exception as error:
            if not events:
                raise
            return finish("inference_error", f"{type(error).__name__}: {error}")
        response = _Prediction.model_validate(response)
        output = response.model_copy(
            update={
                "calls": [
                    call if call.id else call.model_copy(update={"id": f"afc{len(calls) + i:06d}"})
                    for i, call in enumerate(response.calls)
                ],
            }
        )
        event: dict[str, Any] = {
            "response": output.model_dump(mode="json"),
            "results": [],
        }
        events.append(event)
        calls.extend(output.calls)
        if output.response_text and (output.calls or not calls):
            texts.append(output.response_text)
        if reason := output_error(output.model_dump()):
            return finish("generation_error", reason)
        if not output.calls:
            return finish("assistant_reply")
        if len(calls) > CALL_LIMIT:
            return finish("call_limit")
        try:
            json.dumps([call.arguments for call in output.calls], allow_nan=False)
            for call in output.calls:
                Draft202012Validator(public[call.name]["parameters"], format_checker=FormatChecker()).validate(call.arguments)
        except (KeyError, ValueError, TypeError, ValidationError) as error:
            return finish("invalid_call", str(error))
        messages.append(
            {
                "role": "assistant",
                "content": output.response_text or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        },
                    }
                    for call in output.calls
                ],
            }
        )
        for call in output.calls:
            content = ACKNOWLEDGEMENT
            if sequential and is_read(contracts[call.name]):
                try:
                    result = resolve(row, contracts[call.name], call.arguments)
                except LookupError:
                    result = {"error": "No simulated response is available for this tool."}
                    event.setdefault("unavailable_tools", []).append(call.name)
                except ValueError as error:
                    return finish("resolver_error", str(error))
                event["results"].append({"call": call.model_dump(mode="json"), "result": result})
                content = json.dumps(result, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

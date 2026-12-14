"""LFM3 XML tool-call parsing with the official AudioFC LFM3 client semantics.

Ported from `examples/lfm3_audio/model.py::parse_output` in Liquid4All/audio-fc@14871d4 so that
every Track 3 system (audio LFM3, text LFM3, cascades) is parsed by one rule set: each
`<parameter>` body is JSON-decoded and kept as a raw string when the decoded value fails the
offered schema but the raw string passes it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft202012Validator

CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
PARAMETER_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_TOOL_MARKERS = ("<tool_call", "</tool_call", "<function=", "<parameter=")


@dataclass(frozen=True, slots=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ParsedOutput:
    """Calls and reply text, or `error` when the output is malformed (then no calls count)."""

    calls: tuple[ToolCall, ...]
    reply: str | None
    error: str | None

    @property
    def ok(self) -> bool:
        return self.error is None


def tool_functions(tools: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {tool["function"]["name"]: tool["function"] for tool in tools}


def parse_tool_output(text: str, tools: Sequence[Mapping[str, Any]]) -> ParsedOutput:
    functions = tool_functions(tools)
    calls: list[ToolCall] = []
    try:
        for name, body in CALL_RE.findall(text):
            arguments: dict[str, Any] = {}
            parameters = functions.get(name, {}).get("parameters", {})
            fields = parameters.get("properties", {})
            tool_validator = Draft202012Validator(parameters)
            for key, value in PARAMETER_RE.findall(body):
                if key in arguments:
                    raise ValueError("Duplicate tool argument.")
                try:
                    decoded: Any = json.loads(value)
                except json.JSONDecodeError:
                    decoded = value
                validator = tool_validator.evolve(schema=fields.get(key, {}))
                if not validator.is_valid(decoded) and validator.is_valid(value):
                    decoded = value
                arguments[key] = decoded
            if PARAMETER_RE.sub("", body).strip():
                raise ValueError("Malformed tool arguments.")
            calls.append(ToolCall(name=name, arguments=arguments))
        reply = CALL_RE.sub("", text).strip()
        if any(marker in reply for marker in _TOOL_MARKERS):
            raise ValueError("Incomplete or malformed tool call.")
    except ValueError as error:
        return ParsedOutput(calls=(), reply=None, error=str(error))
    return ParsedOutput(calls=tuple(calls), reply=reply or None, error=None)


def schema_errors(calls: Sequence[ToolCall], tools: Sequence[Mapping[str, Any]]) -> list[str]:
    """Errors for calls to tools that were not offered or whose arguments break the schema."""
    functions = tool_functions(tools)
    errors: list[str] = []
    for call in calls:
        if call.name not in functions:
            errors.append(f"Tool was not offered: {call.name}")
            continue
        validator = Draft202012Validator(functions[call.name]["parameters"])
        errors.extend(f"{call.name}: {e.message}" for e in validator.iter_errors(call.arguments))
    return errors

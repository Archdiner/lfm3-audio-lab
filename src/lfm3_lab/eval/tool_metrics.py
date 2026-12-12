"""Native LFM3 XML tool-call parser, schema validator, and spoken tool-calling metrics."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

NO_ACTION_INTENT = "no_action"
PARSE_ERROR_INTENT = "__parse_error__"

ParamType = Literal["string", "integer", "number", "boolean"]

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call\b[^>]*>.*?</tool_call>", re.DOTALL)
_NO_ACTION_RE = re.compile(r"^\s*<no_action\s*(?:/>|>\s*</no_action>)\s*$", re.DOTALL)


class ToolParamSpec(BaseModel):
    """Schema constraint for a single tool parameter."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    param_type: ParamType
    required: bool = True
    allowed_values: tuple[str, ...] | None = None


class ToolSchema(BaseModel):
    """Registered schema for one native XML tool."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, ToolParamSpec] = Field(default_factory=dict)
    allow_extra: bool = False


@dataclass(frozen=True, slots=True)
class ParsedToolCall:
    """Result of parsing an LFM3 XML tool-call or no-action output."""

    intent: str
    arguments: dict[str, Any]
    parse_ok: bool
    error: str | None = None


class ToolEvalMetrics(BaseModel):
    """Aggregated evaluation metrics for spoken tool calling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_turns: int = Field(ge=1)
    parse_success_rate: float = Field(ge=0.0, le=1.0)
    schema_valid_rate: float = Field(ge=0.0, le=1.0)
    intent_macro_f1: float = Field(ge=0.0, le=1.0)
    exact_semantic_match: float = Field(ge=0.0, le=1.0)
    no_action_false_activation_rate: float = Field(ge=0.0, le=1.0)


def parse_xml_tool_call(text: str) -> ParsedToolCall:
    """Parse native LFM3 XML tool call (<tool_call><name>...</name><arguments>...</arguments>)."""
    stripped = text.strip()
    if not stripped or _NO_ACTION_RE.match(stripped):
        return ParsedToolCall(intent=NO_ACTION_INTENT, arguments={}, parse_ok=True)

    if "<tool_call" not in stripped:
        if "<" in stripped and ">" in stripped:
            return ParsedToolCall(
                intent=PARSE_ERROR_INTENT,
                arguments={},
                parse_ok=False,
                error="Unrecognized XML tag outside <tool_call> or <no_action/>",
            )
        return ParsedToolCall(intent=NO_ACTION_INTENT, arguments={}, parse_ok=True)

    matches = _TOOL_CALL_TAG_RE.findall(stripped)
    if len(matches) != 1 or matches[0].strip() != stripped:
        return ParsedToolCall(
            intent=PARSE_ERROR_INTENT,
            arguments={},
            parse_ok=False,
            error="Output must contain exactly one well-formed <tool_call>...</tool_call> block",
        )

    try:
        root = ET.fromstring(matches[0])
    except ET.ParseError as exc:
        return ParsedToolCall(
            intent=PARSE_ERROR_INTENT,
            arguments={},
            parse_ok=False,
            error=f"Malformed XML: {exc}",
        )

    if root.tag != "tool_call":
        return ParsedToolCall(
            intent=PARSE_ERROR_INTENT,
            arguments={},
            parse_ok=False,
            error=f"Unexpected root XML tag: {root.tag!r}",
        )

    name_el = root.find("name")
    if name_el is None or name_el.text is None or not name_el.text.strip():
        return ParsedToolCall(
            intent=PARSE_ERROR_INTENT,
            arguments={},
            parse_ok=False,
            error="Missing non-empty <name> element inside <tool_call>",
        )
    tool_name = name_el.text.strip()

    args_el = root.find("arguments")
    if args_el is None or args_el.text is None or not args_el.text.strip():
        arguments: dict[str, Any] = {}
    else:
        try:
            parsed_args = json.loads(args_el.text.strip())
        except json.JSONDecodeError as exc:
            return ParsedToolCall(
                intent=PARSE_ERROR_INTENT,
                arguments={},
                parse_ok=False,
                error=f"Invalid JSON inside <arguments>: {exc}",
            )
        if not isinstance(parsed_args, dict):
            return ParsedToolCall(
                intent=PARSE_ERROR_INTENT,
                arguments={},
                parse_ok=False,
                error="<arguments> JSON payload must be an object",
            )
        arguments = parsed_args

    return ParsedToolCall(intent=tool_name, arguments=arguments, parse_ok=True)


def _matches_param_type(value: Any, param_type: ParamType) -> bool:
    if param_type == "boolean":
        return isinstance(value, bool)
    if param_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if param_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, str)


def validate_tool_call(
    call: ParsedToolCall,
    registry: Mapping[str, ToolSchema],
) -> tuple[bool, list[str]]:
    """Validate a parsed tool call against the tool schema registry."""
    if not call.parse_ok:
        return False, [call.error or "Failed to parse XML tool call"]
    if call.intent == NO_ACTION_INTENT:
        return True, []

    schema = registry.get(call.intent)
    if schema is None:
        return False, [f"Unknown tool name: {call.intent!r}"]

    errors: list[str] = []
    for param_name, spec in schema.parameters.items():
        if param_name not in call.arguments:
            if spec.required:
                errors.append(f"Missing required parameter {param_name!r} for tool {schema.name!r}")
            continue
        value = call.arguments[param_name]
        if not _matches_param_type(value, spec.param_type):
            errors.append(
                f"Parameter {param_name!r} expected type {spec.param_type!r}, "
                f"got {type(value).__name__}"
            )
        elif spec.allowed_values is not None and str(value) not in spec.allowed_values:
            errors.append(
                f"Parameter {param_name!r} value {value!r} not in allowed {spec.allowed_values}"
            )

    if not schema.allow_extra:
        unknown = sorted(set(call.arguments.keys()) - set(schema.parameters.keys()))
        if unknown:
            errors.append(f"Unexpected argument(s) for tool {schema.name!r}: {unknown}")

    return len(errors) == 0, errors


def _canonicalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.strip().lower().split())
    if isinstance(value, dict):
        return {k: _canonicalize_value(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_canonicalize_value(v) for v in value]
    return value


def _compute_macro_f1(gold_intents: Sequence[str], pred_intents: Sequence[str]) -> float:
    labels = sorted(set(gold_intents))
    if not labels:
        return 0.0
    f1_sum = 0.0
    for label in labels:
        tp = sum(
            1 for g, p in zip(gold_intents, pred_intents, strict=True) if g == label and p == label
        )
        fp = sum(
            1 for g, p in zip(gold_intents, pred_intents, strict=True) if g != label and p == label
        )
        fn = sum(
            1 for g, p in zip(gold_intents, pred_intents, strict=True) if g == label and p != label
        )
        denom = (2 * tp) + fp + fn
        f1_sum += (2.0 * tp / float(denom)) if denom > 0 else 0.0
    return f1_sum / float(len(labels))


def evaluate_tool_calls(
    gold_outputs: Sequence[str],
    pred_outputs: Sequence[str],
    registry: Mapping[str, ToolSchema],
) -> ToolEvalMetrics:
    """Evaluate XML tool-call predictions for parse rate, schema validity, macro-F1, and FAR."""
    if len(gold_outputs) != len(pred_outputs):
        raise ValueError(
            f"gold_outputs and pred_outputs length mismatch: {len(gold_outputs)} vs "
            f"{len(pred_outputs)}"
        )
    if not gold_outputs:
        raise ValueError("Cannot evaluate an empty tool-call sequence")

    gold_intents: list[str] = []
    pred_intents: list[str] = []
    parse_ok_count = 0
    schema_ok_count = 0
    exact_match_count = 0
    gold_no_action_total = 0
    no_action_false_activations = 0

    for gold_raw, pred_raw in zip(gold_outputs, pred_outputs, strict=True):
        gold = parse_xml_tool_call(gold_raw)
        gold_valid, gold_errs = validate_tool_call(gold, registry)
        if not gold_valid:
            raise ValueError(f"Invalid gold tool call {gold_raw!r}: {gold_errs}")

        pred = parse_xml_tool_call(pred_raw)
        pred_valid, _ = validate_tool_call(pred, registry)

        if pred.parse_ok:
            parse_ok_count += 1
        if pred_valid:
            schema_ok_count += 1

        gold_intents.append(gold.intent)
        pred_intents.append(pred.intent)

        if gold.intent == NO_ACTION_INTENT:
            gold_no_action_total += 1
            if pred.intent != NO_ACTION_INTENT:
                no_action_false_activations += 1

        if (
            pred_valid
            and pred.intent == gold.intent
            and _canonicalize_value(pred.arguments) == _canonicalize_value(gold.arguments)
        ):
            exact_match_count += 1

    total = len(gold_outputs)
    far = (
        float(no_action_false_activations) / float(gold_no_action_total)
        if gold_no_action_total > 0
        else 0.0
    )

    return ToolEvalMetrics(
        total_turns=total,
        parse_success_rate=float(parse_ok_count) / float(total),
        schema_valid_rate=float(schema_ok_count) / float(total),
        intent_macro_f1=_compute_macro_f1(gold_intents, pred_intents),
        exact_semantic_match=float(exact_match_count) / float(total),
        no_action_false_activation_rate=far,
    )


__all__ = [
    "NO_ACTION_INTENT",
    "PARSE_ERROR_INTENT",
    "ParsedToolCall",
    "ToolEvalMetrics",
    "ToolParamSpec",
    "ToolSchema",
    "evaluate_tool_calls",
    "parse_xml_tool_call",
    "validate_tool_call",
]

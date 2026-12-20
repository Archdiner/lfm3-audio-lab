"""Prefix-masked SFT collation for tool-calling conversations rendered by the official template.

One example is a conversation prefix, the offered tools and one assistant target message. The
prompt is rendered with `add_generation_prompt=True` and must be a token prefix of the full
render, so labels cover exactly the assistant tokens the model would generate at inference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from lfm3_lab.train.collator import DROPPED_AUDIO_OUTPUT_KEYS, IGNORE_INDEX


@dataclass(frozen=True, slots=True)
class ToolSFTExample:
    id: str
    conversation: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    target: dict[str, Any]
    audio_duration_s: float = 0.0


def target_message(target: Mapping[str, Any]) -> dict[str, Any]:
    """Structured assistant turn; the chat template renders `tool_calls` as LFM3 XML."""
    message: dict[str, Any] = {"role": "assistant", "content": str(target.get("content", ""))}
    calls = list(target.get("tool_calls", []))
    if calls:
        message["tool_calls"] = [
            {
                "id": f"target_{i}",
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for i, c in enumerate(calls)
        ]
    return message


def _render(
    processor: Any,
    conversation: list[dict[str, Any]],
    tools: Any,
    *,
    prompt: bool,
    enable_thinking: bool | None = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    return processor.apply_chat_template(
        conversation,
        tools=tools,
        add_generation_prompt=prompt,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        **kwargs,
    )


def collate_tool_example(
    processor: Any,
    example: ToolSFTExample,
    *,
    enable_thinking: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Batch of one: input_ids, attention_mask, labels and any audio input features."""
    prompt = _render(
        processor, example.conversation, example.tools, prompt=True, enable_thinking=enable_thinking
    )
    full = _render(
        processor,
        [*example.conversation, target_message(example.target)],
        example.tools,
        prompt=False,
        enable_thinking=enable_thinking,
    )
    prompt_ids = torch.as_tensor(prompt["input_ids"]).reshape(-1)
    full_ids = torch.as_tensor(full["input_ids"]).reshape(-1)
    n = int(prompt_ids.shape[0])
    if full_ids.shape[0] <= n or not torch.equal(full_ids[:n], prompt_ids):
        raise ValueError(f"Prompt is not a strict token prefix of the full render: {example.id}")
    labels = full_ids.clone().to(torch.long)
    labels[:n] = IGNORE_INDEX
    batch: dict[str, torch.Tensor] = {
        "input_ids": full_ids.unsqueeze(0).to(torch.long),
        "attention_mask": torch.ones(1, full_ids.shape[0], dtype=torch.long),
        "labels": labels.unsqueeze(0),
    }
    for key, value in full.items():
        if key in {"input_ids", "attention_mask"} or key in DROPPED_AUDIO_OUTPUT_KEYS:
            continue
        batch[key] = torch.as_tensor(value)
    return batch


def supervised_token_count(batches: Sequence[Mapping[str, torch.Tensor]]) -> int:
    return sum(int((b["labels"] != IGNORE_INDEX).sum().item()) for b in batches)

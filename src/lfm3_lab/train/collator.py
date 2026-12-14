"""LFM3-Audio text-only SFT batch collator with strict target-only loss masking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from lfm3_lab.schemas import TaskType

IGNORE_INDEX = -100

DROPPED_AUDIO_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        "audio_out_codes",
        "audio_labels",
        "audio_out_mask",
    }
)

TASK_PROMPTS: Mapping[TaskType, str] = {
    "urdu_asr": "Perform ASR in Urdu.",
    "hinglish_asr": "Perform ASR in Hinglish.",
    "ar_en_cs_asr": "Perform ASR.",
    "tool_calling": (
        "Respond with a native XML tool call matching the provided schema, or <no_action/>."
    ),
}


class AudioChatProcessor(Protocol):
    """Minimal protocol satisfied by LFM3-Audio HuggingFace processors and test mocks."""

    @property
    def pad_token_id(self) -> int | None: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        return_dict: bool = True,
        return_tensors: str = "pt",
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class SFTExample:
    """Single audio-conditioned text SFT training example."""

    id: str
    audio: NDArray[np.float32]
    sample_rate: int
    duration_s: float
    gold_text: str
    task: TaskType
    tool_schema_xml: str | None = None


def build_chat_messages(
    example: SFTExample,
    *,
    include_assistant: bool,
) -> list[dict[str, Any]]:
    """Construct official LFM3-Audio chat turns (system prompt + user audio turn)."""
    messages: list[dict[str, Any]] = []
    if example.task == "tool_calling":
        if not example.tool_schema_xml:
            raise ValueError(
                f"tool_schema_xml is required for task='tool_calling' (example id={example.id!r})"
            )
        sys_text = f"{TASK_PROMPTS[example.task]}\n{example.tool_schema_xml}"
    else:
        sys_text = TASK_PROMPTS[example.task]

    messages.append(
        {
            "role": "system",
            "content": [{"type": "text", "text": sys_text}],
        }
    )
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "type": "audio",
                    "audio": example.audio,
                    "sampling_rate": example.sample_rate,
                }
            ],
        }
    )

    if include_assistant:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": example.gold_text}],
            }
        )
    return messages


def _squeeze_1d(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        return tensor.squeeze(0)
    if tensor.ndim == 1:
        return tensor
    raise ValueError(f"Expected 1D or [1, T] tensor for {name}, got shape {tuple(tensor.shape)}")


def _pad_1d_tensors(tensors: Sequence[torch.Tensor], pad_value: int) -> torch.Tensor:
    max_len = max(t.shape[0] for t in tensors)
    batch = torch.full((len(tensors), max_len), pad_value, dtype=tensors[0].dtype)
    for idx, tensor in enumerate(tensors):
        batch[idx, : tensor.shape[0]] = tensor
    return batch


def _pad_feature_tensors(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    first = tensors[0]
    if first.ndim == 1:
        max_len = max(t.shape[0] for t in tensors)
        out = torch.zeros((len(tensors), max_len), dtype=first.dtype)
        for idx, t in enumerate(tensors):
            out[idx, : t.shape[0]] = t
        return out
    if first.ndim == 2:
        max_d0 = max(t.shape[0] for t in tensors)
        max_d1 = max(t.shape[1] for t in tensors)
        out = torch.zeros((len(tensors), max_d0, max_d1), dtype=first.dtype)
        for idx, t in enumerate(tensors):
            out[idx, : t.shape[0], : t.shape[1]] = t
        return out
    if first.ndim == 3 and first.shape[0] == 1:
        squeezed = [t.squeeze(0) for t in tensors]
        return _pad_feature_tensors(squeezed)
    raise ValueError(f"Unsupported feature tensor rank: {first.ndim}")


class LFM3AudioTextSFTCollator:
    """Collate audio-text SFT examples, drop audio output codes, and mask non-target tokens."""

    def __init__(
        self,
        processor: AudioChatProcessor,
        *,
        pad_token_id: int | None = None,
        audio_token_ids: frozenset[int] = frozenset(),
    ) -> None:
        self._processor = processor
        resolved_pad: int | None = pad_token_id
        if resolved_pad is None:
            resolved_pad = getattr(processor, "pad_token_id", None)
        if resolved_pad is None:
            tok = getattr(processor, "tokenizer", None)
            resolved_pad = getattr(tok, "pad_token_id", None) if tok is not None else None
        self._pad_token_id = 0 if resolved_pad is None else int(resolved_pad)
        self._audio_token_ids = audio_token_ids

    def __call__(self, examples: Sequence[SFTExample]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("Cannot collate an empty batch")

        input_id_list: list[torch.Tensor] = []
        attention_mask_list: list[torch.Tensor] = []
        label_list: list[torch.Tensor] = []
        extra_tensors: dict[str, list[torch.Tensor]] = {}

        for example in examples:
            prompt_messages = build_chat_messages(example, include_assistant=False)
            full_messages = build_chat_messages(example, include_assistant=True)

            prompt_encoded = self._processor.apply_chat_template(
                prompt_messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            full_encoded = self._processor.apply_chat_template(
                full_messages,
                add_generation_prompt=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )

            prompt_ids = _squeeze_1d(torch.as_tensor(prompt_encoded["input_ids"]), "prompt_ids")
            full_ids = _squeeze_1d(torch.as_tensor(full_encoded["input_ids"]), "input_ids")

            prompt_len = int(prompt_ids.shape[0])
            full_len = int(full_ids.shape[0])
            if full_len <= prompt_len:
                raise ValueError(
                    f"Assistant target produced zero tokens for example id={example.id!r}"
                )
            if not torch.equal(full_ids[:prompt_len], prompt_ids):
                raise ValueError(
                    f"Prompt prefix mismatch between generation prompt and full sequence "
                    f"for example id={example.id!r}"
                )

            if "attention_mask" in full_encoded:
                attn_mask = _squeeze_1d(
                    torch.as_tensor(full_encoded["attention_mask"]), "attention_mask"
                )
            else:
                attn_mask = torch.ones_like(full_ids, dtype=torch.long)

            labels = full_ids.clone().to(dtype=torch.long)
            labels[:prompt_len] = IGNORE_INDEX
            labels[attn_mask == 0] = IGNORE_INDEX
            for audio_tid in self._audio_token_ids:
                labels[labels == audio_tid] = IGNORE_INDEX

            if int((labels != IGNORE_INDEX).sum().item()) == 0:
                raise ValueError(f"All labels masked to -100 for example id={example.id!r}")

            input_id_list.append(full_ids.to(dtype=torch.long))
            attention_mask_list.append(attn_mask.to(dtype=torch.long))
            label_list.append(labels)

            for key, raw_value in full_encoded.items():
                if key in {"input_ids", "attention_mask"} or key in DROPPED_AUDIO_OUTPUT_KEYS:
                    continue
                tensor_val = torch.as_tensor(raw_value)
                if tensor_val.ndim >= 2 and tensor_val.shape[0] == 1:
                    tensor_val = tensor_val.squeeze(0)
                extra_tensors.setdefault(key, []).append(tensor_val)

        batch: dict[str, torch.Tensor] = {
            "input_ids": _pad_1d_tensors(input_id_list, pad_value=self._pad_token_id),
            "attention_mask": _pad_1d_tensors(attention_mask_list, pad_value=0),
            "labels": _pad_1d_tensors(label_list, pad_value=IGNORE_INDEX),
        }

        for key, values in extra_tensors.items():
            if len(values) != len(examples):
                raise ValueError(f"Feature key {key!r} missing from some examples in batch")
            batch[key] = _pad_feature_tensors(values)

        return batch


__all__ = [
    "DROPPED_AUDIO_OUTPUT_KEYS",
    "IGNORE_INDEX",
    "TASK_PROMPTS",
    "AudioChatProcessor",
    "LFM3AudioTextSFTCollator",
    "SFTExample",
    "build_chat_messages",
]

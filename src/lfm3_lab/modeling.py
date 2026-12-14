"""LiquidAI/LFM3-Audio-2B loading, LoRA attachment, and greedy text-only ASR decoding."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForMultimodalLM, AutoProcessor

from lfm3_lab.schemas import PINNED_LFM3_REVISION, DecodingConfig, TrainConfig

LFM3_MODEL_ID = "LiquidAI/LFM3-Audio-2B"

_AUDIO_ENCODER_NAME_PARTS: tuple[str, ...] = ("audio_encoder", "audio_tower", "conformer")
_AUDIO_PROJECTOR_NAME_PARTS: tuple[str, ...] = ("audio_projector",)
_AUDIO_CODEC_NAME_PARTS: tuple[str, ...] = (
    "audio_tokenizer",
    "audio_codec",
    "codec",
    "codebook_embedding",
    "audio_head",
    "depth_decoder",
)


def default_device_and_dtype() -> tuple[str, torch.dtype]:
    """Select CUDA + bfloat16 when available, else CPU + float32."""
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def load_lfm3_model_and_processor(
    *,
    model_id: str = LFM3_MODEL_ID,
    revision: str = PINNED_LFM3_REVISION,
    device: str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[Any, Any]:
    """Load LiquidAI/LFM3-Audio-2B via AutoModelForMultimodalLM and AutoProcessor."""
    resolved_device, resolved_dtype = default_device_and_dtype()
    target_device = device or resolved_device
    target_dtype = dtype or resolved_dtype

    model_cls: Any = AutoModelForMultimodalLM
    processor_cls: Any = AutoProcessor
    model = model_cls.from_pretrained(
        model_id,
        revision=revision,
        dtype=target_dtype,
        device_map=target_device,
        trust_remote_code=True,
        use_kernels=False,
    )
    processor = processor_cls.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
    )
    return model, processor


def freeze_audio_components(model: nn.Module, config: TrainConfig) -> int:
    """Freeze audio encoder, codec/depth_decoder, and (unless unfrozen) audio_projector."""
    frozen = 0
    for name, param in model.named_parameters():
        lowered = name.lower()
        is_encoder = any(tok in lowered for tok in _AUDIO_ENCODER_NAME_PARTS)
        is_codec = any(tok in lowered for tok in _AUDIO_CODEC_NAME_PARTS)
        is_projector = any(tok in lowered for tok in _AUDIO_PROJECTOR_NAME_PARTS)
        if (
            (config.freeze_audio_encoder and is_encoder)
            or (config.freeze_audio_codec and is_codec)
            or (not config.unfreeze_projector and is_projector)
        ):
            param.requires_grad = False
            frozen += 1
    return frozen


def apply_lora_and_freeze_audio(model: nn.Module, config: TrainConfig) -> Any:
    """Attach LoRA strictly to LM modules; optionally unfreeze full-rank audio_projector."""
    freeze_audio_components(model, config)

    excluded: list[str] = list(_AUDIO_PROJECTOR_NAME_PARTS)
    if config.freeze_audio_encoder:
        excluded.extend(_AUDIO_ENCODER_NAME_PARTS)
    if config.freeze_audio_codec:
        excluded.extend(_AUDIO_CODEC_NAME_PARTS)

    exclude_regex = (
        rf".*(?:{'|'.join(re.escape(part) for part in excluded)}).*" if excluded else None
    )

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=list(config.target_modules),
        exclude_modules=exclude_regex,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    peft_model = get_peft_model(model, lora_cfg)
    freeze_audio_components(peft_model, config)

    for name, param in peft_model.named_parameters():
        lowered = name.lower()
        if any(tok in lowered for tok in _AUDIO_PROJECTOR_NAME_PARTS):
            param.requires_grad = config.unfreeze_projector
    return peft_model


def build_optimizer_param_groups(
    model: nn.Module,
    config: TrainConfig,
) -> list[dict[str, Any]]:
    """Build differential-LR optimizer param groups and enforce freeze invariants mechanically."""
    lm_lora_params: list[nn.Parameter] = []
    projector_params: list[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lowered = name.lower()
        if config.freeze_audio_encoder and any(tok in lowered for tok in _AUDIO_ENCODER_NAME_PARTS):
            raise RuntimeError(f"Invariant violation: audio encoder parameter is trainable: {name}")
        if config.freeze_audio_codec and any(tok in lowered for tok in _AUDIO_CODEC_NAME_PARTS):
            raise RuntimeError(f"Invariant violation: audio codec parameter is trainable: {name}")
        if any(tok in lowered for tok in _AUDIO_PROJECTOR_NAME_PARTS):
            if not config.unfreeze_projector:
                raise RuntimeError(
                    "Invariant violation: audio_projector trainable when "
                    f"unfreeze_projector=False: {name}"
                )
            projector_params.append(param)
        elif "lora_" in lowered:
            lm_lora_params.append(param)
        else:
            raise RuntimeError(
                f"Invariant violation: unexpected non-LoRA/non-projector trainable param: {name}"
            )

    if not lm_lora_params:
        raise RuntimeError("No trainable LM LoRA parameters found")

    groups: list[dict[str, Any]] = [
        {"params": lm_lora_params, "lr": config.lr, "group_name": "lm_lora"}
    ]
    if config.unfreeze_projector:
        if not projector_params:
            raise RuntimeError(
                "unfreeze_projector=True was requested, but zero audio_projector parameters "
                "were found in the model"
            )
        groups.append(
            {
                "params": projector_params,
                "lr": config.projector_lr,
                "group_name": "audio_projector",
            }
        )
    return groups


def build_asr_conversation(
    audio: NDArray[np.float32] | str,
    *,
    prompt: str,
    sample_rate: int = 16_000,
) -> list[dict[str, Any]]:
    """Build official LFM3-Audio ASR chat conversation (system prompt + user audio turn)."""
    audio_entry: dict[str, Any] = {"type": "audio", "audio": audio}
    if not isinstance(audio, str):
        audio_entry["sampling_rate"] = sample_rate
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": [audio_entry]},
    ]


def build_asr_generation_kwargs(decoding_config: DecodingConfig) -> dict[str, Any]:
    """Return strict greedy text-only ASR generation kwargs (suppress_mixed=True, temp=0)."""
    return {
        "max_new_tokens": decoding_config.max_new_tokens,
        "do_sample": False,
        "temperature": 0.0,
        "num_beams": decoding_config.num_beams,
        "suppress_mixed": True,
        "suppress_audio_out": True,
        "return_dict_in_generate": True,
    }


def transcribe_audio_greedy(
    model: Any,
    processor: Any,
    audio: NDArray[np.float32] | str,
    *,
    decoding_config: DecodingConfig,
    device: str,
    sample_rate: int = 16_000,
) -> str:
    """Run deterministic greedy text-only ASR decoding with suppress_mixed=True."""
    conversation = build_asr_conversation(
        audio,
        prompt=decoding_config.prompt,
        sample_rate=sample_rate,
    )
    encoded = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs: dict[str, Any] = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in encoded.items()
    }
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **build_asr_generation_kwargs(decoding_config),
        )

    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    gen_tokens = sequences[0, prompt_len:]
    decoded = processor.decode(gen_tokens, skip_special_tokens=True)
    return str(decoded).strip()


def transcribe_audio_batch_greedy(
    model: Any,
    processor: Any,
    audios: Sequence[NDArray[np.float32] | str],
    *,
    decoding_config: DecodingConfig,
    device: str,
    sample_rate: int = 16_000,
) -> list[str]:
    """Run left-padded batched greedy text-only ASR decoding with suppress_mixed=True."""
    if not audios:
        return []
    if len(audios) == 1:
        return [
            transcribe_audio_greedy(
                model,
                processor,
                audios[0],
                decoding_config=decoding_config,
                device=device,
                sample_rate=sample_rate,
            )
        ]

    conversations = [
        build_asr_conversation(audio, prompt=decoding_config.prompt, sample_rate=sample_rate)
        for audio in audios
    ]
    tokenizer = getattr(processor, "tokenizer", None)
    prev_padding_side = getattr(tokenizer, "padding_side", None) if tokenizer is not None else None
    if tokenizer is not None:
        tokenizer.padding_side = "left"

    try:
        encoded = processor.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
    finally:
        if tokenizer is not None and prev_padding_side is not None:
            tokenizer.padding_side = prev_padding_side

    inputs: dict[str, Any] = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in encoded.items()
    }
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **build_asr_generation_kwargs(decoding_config),
        )

    sequences = outputs.sequences if hasattr(outputs, "sequences") else outputs
    results: list[str] = []
    for row_idx in range(len(audios)):
        gen_tokens = sequences[row_idx, prompt_len:]
        decoded = processor.decode(gen_tokens, skip_special_tokens=True)
        results.append(str(decoded).strip())
    return results


__all__ = [
    "LFM3_MODEL_ID",
    "apply_lora_and_freeze_audio",
    "build_asr_conversation",
    "build_asr_generation_kwargs",
    "build_optimizer_param_groups",
    "default_device_and_dtype",
    "freeze_audio_components",
    "load_lfm3_model_and_processor",
    "transcribe_audio_batch_greedy",
    "transcribe_audio_greedy",
]

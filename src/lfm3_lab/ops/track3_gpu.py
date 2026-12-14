"""diag-3a GPU runner: LFM3-Audio-2B (base or LoRA) on AudioFC and on the Part B SLURP clips.

AudioFC runs through the vendored official `audio_fc.interaction.predict`, so the system prompt,
conversation history, offered tools and sequential mock results are built by upstream code. The
model call mirrors the official `examples/lfm3_audio/model.py` client. Non-sequential scenarios
stop after the first response, which is all the official `limited` mode reads.

Every process writes one JSON line per finished item and skips items already written, so a
restarted job resumes where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import librosa
import pyarrow.parquet as pq
import torch
from audio_fc.interaction import predict
from safetensors.torch import load_file

from lfm3_lab.eval.audiofc_grade import AUDIOFC_REVISION, AUDIOFC_VERSION, CANDIDATE_COUNT
from lfm3_lab.eval.slurp_tools import SYSTEM_PROMPT as SLU_SYSTEM_PROMPT
from lfm3_lab.eval.tool_xml import parse_tool_output
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
)
from lfm3_lab.schemas import TrainConfig

System = Literal["base_default", "base_clarify", "arm_a", "urdu"]
Suite = Literal["audiofc", "partb"]
SYSTEMS: tuple[System, ...] = ("base_default", "base_clarify", "arm_a", "urdu")
AUDIOFC_MAX_NEW_TOKENS = 4096  # official examples/lfm3_audio/model.py
PARTB_MAX_NEW_TOKENS = 1024
SETTINGS: dict[str, Any] = {
    "do_sample": False,
    "suppress_mixed": True,
    "suppress_audio_out": True,
    "return_dict_in_generate": True,
}
CLARIFY_PROMPT = (
    "\nBefore calling a tool, check that the user gave every required argument. If a required "
    "argument is missing or ambiguous, call no tool and ask one concise question for it."
)
ADAPTER_FILES: dict[System, str] = {
    "arm_a": "adapters/arm_a/trainable_weights.pt",
    "urdu": "adapters/urdu/adapter_model.safetensors",
}


class _StopAfterFirstResponse(Exception):
    """Raised on a second model call for non-sequential tasks under the limited protocol."""


def _adapter_state(system: System, root: Path, model_keys: set[str]) -> dict[str, torch.Tensor]:
    path = root / ADAPTER_FILES[system]
    if path.suffix == ".pt":
        state: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    else:
        raw = load_file(str(path))
        state = {
            k.replace(".lora_A.weight", ".lora_A.default.weight").replace(
                ".lora_B.weight", ".lora_B.default.weight"
            ): v
            for k, v in raw.items()
        }
    unknown = sorted(set(state) - model_keys)
    if unknown:
        raise RuntimeError(f"{system}: adapter keys absent from model: {unknown[:5]}")
    return state


def load_system(system: System, root: Path) -> tuple[Any, Any, str]:
    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    if system in ADAPTER_FILES:
        peft_model = apply_lora_and_freeze_audio(model, TrainConfig())
        expected = {n for n, p in peft_model.named_parameters() if p.requires_grad}
        state = _adapter_state(system, root, set(peft_model.state_dict()))
        missing = sorted(expected - set(state))
        if missing:
            raise RuntimeError(f"{system}: adapter is missing LoRA tensors: {missing[:5]}")
        peft_model.load_state_dict(state, strict=False)
        model = peft_model.merge_and_unload()
    return model.eval(), processor, device


def generate(
    model: Any,
    processor: Any,
    conversation: list[dict[str, Any]],
    tools: Any,
    max_new_tokens: int,
) -> dict[str, Any]:
    """One greedy response, prompt-built exactly like the official LFM3 client."""
    conversation = deepcopy(conversation)
    conversation[0]["content"] += "\n\nList of tools:"
    for message in conversation:
        if isinstance(message["content"], list):
            for item in message["content"]:
                if item["type"] == "audio" and isinstance(item["audio"], dict):
                    item["audio"], _ = librosa.load(BytesIO(item["audio"]["bytes"]), sr=16_000)
    inputs = processor.apply_chat_template(
        conversation,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(**inputs, **SETTINGS, max_new_tokens=max_new_tokens)
    tokens = outputs.sequences[0, inputs["input_ids"].shape[1] :]
    text = processor.decode(tokens, skip_special_tokens=True)
    return {
        "text": text,
        "n_tokens": len(tokens),
        "seconds": time.perf_counter() - start,
        "truncated": len(tokens) >= max_new_tokens,
    }


def _official_response(
    raw: Mapping[str, Any], tools: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    parsed = parse_tool_output(str(raw["text"]), tools)
    meta: dict[str, Any] = {
        "finish_reason": "length" if raw["truncated"] else "stop",
        "n_tokens": raw["n_tokens"],
        "seconds": raw["seconds"],
        "raw_text": raw["text"],
    }
    if parsed.error is not None:
        meta["invalid_tool_calls"] = parsed.error
    return {
        "calls": [{"name": c.name, "arguments": c.arguments} for c in parsed.calls],
        "response_text": parsed.reply,
        "generation_meta": meta,
    }


def run_audiofc_item(
    model: Any, processor: Any, row: dict[str, Any], system: System
) -> dict[str, Any]:
    sequential = row["task"] == "sequential_dependent_calls"
    n_calls = 0

    async def invoke(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal n_calls
        n_calls += 1
        if n_calls > 1 and not sequential:
            raise _StopAfterFirstResponse("limited protocol: first response only")
        if system == "base_clarify":
            messages = deepcopy(messages)
            messages[0]["content"] += CLARIFY_PROMPT
        return _official_response(
            generate(model, processor, messages, tools, AUDIOFC_MAX_NEW_TOKENS), tools
        )

    return asyncio.run(
        predict(
            row,
            invoke,
            revision=AUDIOFC_REVISION,
            version=AUDIOFC_VERSION,
            candidate_count=CANDIDATE_COUNT,
        )
    )


def run_partb_item(
    model: Any, processor: Any, item: Mapping[str, Any], catalog: Mapping[str, Any], root: Path
) -> dict[str, Any]:
    tools = [catalog[name] for name in item["candidate_tools"]]
    audio = (root / item["audio_relpath"]).read_bytes()
    if hashlib.sha256(audio).hexdigest() != item["audio_sha256"]:
        raise RuntimeError(f"audio hash mismatch for {item['item_id']}")
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": SLU_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "audio", "audio": {"bytes": audio}}]},
    ]
    raw = generate(model, processor, conversation, tools, PARTB_MAX_NEW_TOKENS)
    return {"id": item["item_id"], **raw}


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("audiofc", "partb"), required=True)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="unpacked bundle root")
    parser.add_argument("--audiofc-parquet", type=Path)
    parser.add_argument("--sources", nargs="*", default=["slurp_en", "massive_ar", "slurp_tn"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="pilot: first N items per manifest")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    root: Path = args.root
    system: System = args.system
    args.out.mkdir(parents=True, exist_ok=True)

    model, processor, _ = load_system(system, root)
    if args.suite == "audiofc":
        manifest = [
            json.loads(x)
            for x in (root / "artifacts/track3/manifests/audiofc_slice.jsonl")
            .read_text()
            .splitlines()
        ]
        ids = [m["id"] for m in manifest][: args.limit or None][args.shard :: args.num_shards]
        table = pq.read_table(args.audiofc_parquet)
        rows = {r["id"]: r for r in table.to_pylist() if r["id"] in set(ids)}
        out = args.out / f"audiofc__{system}__shard{args.shard}.jsonl"
        done = _done_ids(out)
        with out.open("a", encoding="utf-8") as handle:
            for scenario_id in ids:
                if scenario_id in done:
                    continue
                record = run_audiofc_item(model, processor, rows[scenario_id], system)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
    else:
        catalog = json.loads(
            (root / "artifacts/track3/slurp_tool_catalog.json").read_text(encoding="utf-8")
        )
        for source in args.sources:
            path = root / f"artifacts/track3/manifests/partb_{source}.jsonl"
            items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
            items = items[: args.limit or None][args.shard :: args.num_shards]
            out = args.out / f"partb_{source}__native_{system}__shard{args.shard}.jsonl"
            done = _done_ids(out)
            with out.open("a", encoding="utf-8") as handle:
                for item in items:
                    if item["item_id"] in done:
                        continue
                    record = run_partb_item(
                        model, processor, item, catalog, root / "artifacts/track3"
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

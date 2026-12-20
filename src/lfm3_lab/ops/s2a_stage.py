"""s2a-3b box stages: LM-only LoRA SFT, tensor audit, locked Track 3A evaluation, ASR canary.

`train` runs the Track 2A Arm A recipe (frozen audio encoder, projector and depth decoder; LoRA
r=16 on the LM; lr 2e-4; cosine schedule) on the locked s2a manifest. `eval` runs the trained
adapter through the unchanged diag-3a runners (`track3_gpu`). `canary` transcribes
LibriSpeech test-clean[:500] for base, Arm A and s2a with the Track 2A decoding.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import librosa
import pyarrow.parquet as pq
import torch
from transformers import get_cosine_schedule_with_warmup

from lfm3_lab.data.audio import decode_and_validate_audio
from lfm3_lab.data.prepare_urdu import materialize_missing_audio_for_manifests
from lfm3_lab.data.qa import load_manifest_jsonl, write_manifest_jsonl
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    build_optimizer_param_groups,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
    transcribe_audio_greedy,
)
from lfm3_lab.ops.mixat_stage import save_trainable_weights_atomic
from lfm3_lab.ops.track3_gpu import run_audiofc_item, run_partb_item
from lfm3_lab.schemas import DecodingConfig, TrainConfig
from lfm3_lab.train.s2a_collator import ToolSFTExample, collate_tool_example
from lfm3_lab.train.trainer import DeterministicLazyBatchStream, PreparedBatch, SFTTrainer

ARM_NAME = "s2a-3b-lm-lora"
EPOCHS = 1  # measured: loss drops 1.55 -> 0.181 by step 173 (0.89 ep); 1 ep = 195 steps
WARMUP_FRACTION = 0.03
CONFIG = TrainConfig(
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    freeze_audio_encoder=True,
    freeze_audio_codec=True,
    unfreeze_projector=False,
    lr=2e-4,
    micro_batch_size=1,
    grad_accum=16,
    max_duration_s=30.0,
    seed=42,
    save_steps=50,
)
FROZEN_PARTS = ("audio_encoder", "audio_tower", "conformer", "audio_projector", "depth_decoder")
EN_ASR = DecodingConfig(
    prompt="Perform ASR in English.",
    max_new_tokens=256,
    do_sample=False,
    temperature=0.0,
    num_beams=1,
)
ADAPTERS = {
    "arm_a": "adapters/arm_a/trainable_weights.pt",
    "s2a": "adapters/s2a/trainable_weights.pt",
}


def resolve_tools(record: Mapping[str, Any], catalog: Mapping[str, Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for entry in record["tools"]:
        tool = json.loads(json.dumps(catalog[entry] if isinstance(entry, str) else entry))
        name = tool["function"]["name"]
        req = record["required"].get(name)
        if req:
            tool["function"]["parameters"]["required"] = list(req)
        tools.append(tool)
    return tools


def build_example(
    record: Mapping[str, Any], catalog: Mapping[str, Any], track3: Path
) -> ToolSFTExample:
    conversation: list[dict[str, Any]] = [{"role": "system", "content": record["system"]}]
    duration = 0.0
    if record["history"]:
        conversation.extend(record["history"])
    elif record["modality"] == "text":
        conversation.append({"role": "user", "content": record["user_text"]})
    else:
        decoded = decode_and_validate_audio(track3 / record["audio_relpath"], max_duration_s=30.0)
        duration = decoded.duration_s
        audio = librosa.resample(decoded.samples, orig_sr=decoded.sample_rate, target_sr=16_000)
        conversation.append({"role": "user", "content": [{"type": "audio", "audio": audio}]})
    return ToolSFTExample(
        id=record["id"],
        conversation=conversation,
        tools=resolve_tools(record, catalog),
        target=record["target"],
        audio_duration_s=duration,
    )


def audit_weights(path: Path) -> dict[str, Any]:
    state: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "tensors": len(state),
        "params": sum(int(t.numel()) for t in state.values()),
        "non_lora": sorted(k for k in state if "lora_" not in k),
        "frozen_part_tensors": sorted(k for k in state if any(p in k for p in FROZEN_PARTS)),
        "non_finite": sorted(k for k, t in state.items() if not torch.isfinite(t).all()),
    }


def train(root: Path, out: Path, max_steps_override: int) -> dict[str, Any]:
    track3 = root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    records = [
        json.loads(x) for x in (track3 / "s2a" / "train_manifest.jsonl").read_text().splitlines()
    ]
    device, dtype = default_device_and_dtype()
    base, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    base.config.use_cache = False
    model = apply_lora_and_freeze_audio(base, CONFIG)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(build_optimizer_param_groups(model, CONFIG))
    steps_per_epoch = math.ceil(len(records) / CONFIG.effective_batch_size)
    max_steps = max_steps_override or steps_per_epoch * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, int(WARMUP_FRACTION * max_steps)), steps_per_epoch * EPOCHS
    )

    def build_batch(chunk: Sequence[Mapping[str, Any]]) -> PreparedBatch:
        example = build_example(chunk[0], catalog, track3)
        tensors = collate_tool_example(processor, example)
        return PreparedBatch(
            tensors={k: v.to(device) for k, v in tensors.items()},
            audio_duration_s=example.audio_duration_s,
        )

    rows: Any = records  # the stream only indexes rows; s2a rows are manifest dicts
    builder: Any = build_batch
    stream = DeterministicLazyBatchStream(
        rows, micro_batch_size=1, seed=CONFIG.seed, shuffle=True, batch_builder=builder
    )
    trainer = SFTTrainer(
        config=CONFIG,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        output_dir=out / "checkpoints",
        heartbeat_path=out / "heartbeat.json",
    )
    start = time.monotonic()
    result = trainer.train(stream, max_steps=max_steps, resume=True)
    weights = save_trainable_weights_atomic(
        model,
        out / "s2a_weights",
        arm_name=ARM_NAME,
        step=result.global_step,
        loss=result.final_loss,
        config=CONFIG,
    )
    summary = {
        "arm": ARM_NAME,
        "examples": len(records),
        "epochs": EPOCHS,
        "max_steps": max_steps,
        "global_step": result.global_step,
        "final_loss": result.final_loss,
        "peak_vram_gb": result.peak_vram_gb,
        "train_seconds": time.monotonic() - start,
        "audit": audit_weights(weights),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_adapter_model(system: str, root: Path) -> tuple[Any, Any]:
    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    if system == "base":
        return model.eval(), processor
    peft_model = apply_lora_and_freeze_audio(model, CONFIG)
    state: dict[str, torch.Tensor] = torch.load(
        root / ADAPTERS[system], map_location="cpu", weights_only=True
    )
    expected = {n for n, p in peft_model.named_parameters() if p.requires_grad}
    unknown = set(state) - set(peft_model.state_dict())
    if unknown or expected - set(state):
        raise RuntimeError(f"{system}: adapter keys mismatch ({len(unknown)} unknown)")
    peft_model.load_state_dict(state, strict=False)
    return peft_model.merge_and_unload().eval(), processor


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}


def evaluate(root: Path, out: Path, parquet: Path, shard: int, num_shards: int) -> None:
    model, processor = load_adapter_model("s2a", root)
    track3 = root / "artifacts" / "track3"
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    mine = ids[shard::num_shards]
    rows = {r["id"]: r for r in pq.read_table(parquet).to_pylist() if r["id"] in set(mine)}
    path = out / f"audiofc__s2a__shard{shard}.jsonl"
    done = _done(path)
    with path.open("a", encoding="utf-8") as handle:
        for scenario_id in mine:
            if scenario_id not in done:
                record = run_audiofc_item(model, processor, rows[scenario_id], "base_default")
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    for source in ("slurp_en", "massive_ar", "slurp_tn"):
        items = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        path = out / f"partb_{source}__native_s2a__shard{shard}.jsonl"
        done = _done(path)
        with path.open("a", encoding="utf-8") as handle:
            for item in items[shard::num_shards]:
                if item["item_id"] not in done:
                    record = run_partb_item(model, processor, item, catalog, track3)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()


def canary(root: Path, out: Path, system: str, manifest: Path, n: int) -> None:
    rows = load_manifest_jsonl(manifest)[:n]
    local = out / f"_librispeech_canary_{system}.jsonl"
    write_manifest_jsonl(rows, local)
    materialize_missing_audio_for_manifests([local], repo_root=root)
    model, processor = load_adapter_model(system, root)
    device = str(model.device)
    path = out / f"librispeech_canary__{system}.jsonl"
    done = _done(path)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            if row.id in done:
                continue
            decoded = decode_and_validate_audio(root / row.audio_path)
            text = transcribe_audio_greedy(
                model,
                processor,
                decoded.samples,
                decoding_config=EN_ASR,
                device=device,
                sample_rate=decoded.sample_rate,
            )
            handle.write(json.dumps({"id": row.id, "prediction": text}, ensure_ascii=False) + "\n")
            handle.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval", "canary", "audit"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=0, help="pilot: stop after N steps")
    parser.add_argument("--audiofc-parquet", type=Path)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--system", choices=("base", "arm_a", "s2a"), default="s2a")
    parser.add_argument("--librispeech-manifest", type=Path)
    parser.add_argument("--canary-n", type=int, default=500)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        print(json.dumps(train(args.root, args.out, args.max_steps), indent=2))
    elif args.stage == "audit":
        print(json.dumps(audit_weights(args.root / ADAPTERS["s2a"]), indent=2))
    elif args.stage == "eval":
        evaluate(args.root, args.out, args.audiofc_parquet, args.shard, args.num_shards)
    else:
        canary(args.root, args.out, args.system, args.librispeech_manifest, args.canary_n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

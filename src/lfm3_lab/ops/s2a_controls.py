"""Track 3B controls: equal-ontology oracle_ft/cascade_ft, Arabic ASR canary, and LoRA merge sweep.

- `export-transcripts`: map every speech row in `train_manifest.jsonl` to its gold transcript.
- `text-control`: fine-tune `LFM3-1.7B` (LoRA r=16, 1 epoch = 195 steps, seed 42, thinking off) on
  the exact 3,115 `s2a-3b` rows using gold transcripts, then evaluate `oracle_ft` and `cascade_ft`
  on locked Part B (`SLURP en`, `Speech-MASSIVE ar-SA`, `SLURP-TN`).
- `ar-canary`: transcribe `FLEURS ar_eg` (416 clips, `"Perform ASR in Arabic."`) with `s2a`.
- `merge-eval`: evaluate linearly merged `(1 - alpha) * base + alpha * s2a` on AudioFC + Arabic/TN.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from lfm3_lab.data.audio import decode_and_validate_audio
from lfm3_lab.data.track3_sources import PART_B_SOURCES
from lfm3_lab.eval.comparators import (
    ARABIC_DECODING,
    _load_fleurs_ar_eg_items,
    _score_arabic_predictions,
)
from lfm3_lab.eval.slurp_tools import SYSTEM_PROMPT
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
    transcribe_audio_greedy,
)
from lfm3_lab.ops.mixat_stage import save_trainable_weights_atomic
from lfm3_lab.ops.s2a_prepare import iter_massive_train, iter_slurp_train
from lfm3_lab.ops.s2a_stage import ADAPTERS, CONFIG, EPOCHS, WARMUP_FRACTION, resolve_tools
from lfm3_lab.ops.track3_cascade import MAX_NEW_TOKENS, TEXT_MODEL, TEXT_REVISION
from lfm3_lab.ops.track3_gpu import run_audiofc_item, run_partb_item
from lfm3_lab.ops.track3_prepare import slurp_metadata
from lfm3_lab.train.s2a_collator import ToolSFTExample, collate_tool_example
from lfm3_lab.train.trainer import DeterministicLazyBatchStream, PreparedBatch, SFTTrainer


def scale_lora_state(state: Mapping[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    """Scale `lora_B` by alpha so `W_0 + (alpha * B) @ A == (1 - alpha) * W_0 + alpha * W_tuned`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return {k: (v * alpha if "lora_B" in k else v.clone()) for k, v in state.items()}


def load_merged_s2a(root: Path, alpha: float) -> tuple[Any, Any]:
    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    peft_model = apply_lora_and_freeze_audio(model, CONFIG)
    state: dict[str, torch.Tensor] = torch.load(
        root / ADAPTERS["s2a"], map_location="cpu", weights_only=True
    )
    peft_model.load_state_dict(scale_lora_state(state, alpha), strict=False)
    return peft_model.merge_and_unload().eval(), processor


def export_train_transcripts(root: Path, out: Path) -> int:
    track3 = root / "artifacts" / "track3"
    rows = [
        json.loads(x) for x in (track3 / "s2a" / "train_manifest.jsonl").read_text().splitlines()
    ]
    needed = {r["id"] for r in rows if r["modality"] == "speech"}
    by_item: dict[str, str] = {}
    meta = slurp_metadata(track3 / "audio")
    for u in iter_slurp_train(meta):
        by_item[u.item_id] = u.transcript
    for u in iter_massive_train():
        by_item[u.item_id] = u.transcript
    mapping: dict[str, str] = {}
    for r in rows:
        if r["modality"] != "speech":
            continue
        item_id = r["id"].split(":", 2)[2]
        if item_id not in by_item:
            raise RuntimeError(f"Missing gold transcript for {r['id']} ({item_id})")
        mapping[r["id"]] = by_item[item_id]
    assert set(mapping) == needed
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return len(mapping)


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}


def run_text_control(root: Path, out: Path, transcripts_path: Path, asr_dir: Path) -> None:
    track3 = root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    records = [
        json.loads(x) for x in (track3 / "s2a" / "train_manifest.jsonl").read_text().splitlines()
    ]
    speech_tx: dict[str, str] = json.loads(transcripts_path.read_text(encoding="utf-8"))

    device, dtype = default_device_and_dtype()
    tokenizer: Any = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    model_cls: Any = AutoModelForCausalLM
    base: Any = model_cls.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, dtype=dtype).to(
        device
    )
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        r=CONFIG.lora_r,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        target_modules=list(CONFIG.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(base, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=CONFIG.lr)
    steps = math.ceil(len(records) / CONFIG.effective_batch_size) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, max(1, int(WARMUP_FRACTION * steps)), steps
    )

    def build_batch(chunk: Sequence[Mapping[str, Any]]) -> PreparedBatch:
        r = chunk[0]
        conv: list[dict[str, Any]] = [{"role": "system", "content": r["system"]}]
        if r["history"]:
            conv.extend(r["history"])
        else:
            text = r["user_text"] if r["modality"] == "text" else speech_tx[r["id"]]
            conv.append({"role": "user", "content": text})
        ex = ToolSFTExample(
            id=r["id"], conversation=conv, tools=resolve_tools(r, catalog), target=r["target"]
        )
        tensors = collate_tool_example(tokenizer, ex, enable_thinking=False)
        return PreparedBatch(
            tensors={k: v.to(device) for k, v in tensors.items()}, audio_duration_s=0.0
        )

    rows_any: Any = records
    builder_any: Any = build_batch
    stream = DeterministicLazyBatchStream(
        rows_any, micro_batch_size=1, seed=CONFIG.seed, shuffle=True, batch_builder=builder_any
    )
    trainer = SFTTrainer(
        config=CONFIG,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        output_dir=out / "text_checkpoints",
        heartbeat_path=out / "text_heartbeat.json",
    )
    t0 = time.monotonic()
    res = trainer.train(stream, max_steps=steps, resume=False)
    save_trainable_weights_atomic(
        model,
        out / "text_weights",
        arm_name="lfm3-1.7b-s2a-text-control",
        step=res.global_step,
        loss=res.final_loss,
        config=CONFIG,
    )
    summary = {
        "model": TEXT_MODEL,
        "revision": TEXT_REVISION,
        "examples": len(records),
        "epochs": EPOCHS,
        "global_step": res.global_step,
        "final_loss": res.final_loss,
        "peak_vram_gb": res.peak_vram_gb,
        "train_seconds": time.monotonic() - t0,
    }
    (out / "text_train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    merged: Any = model.merge_and_unload().eval()
    merged.config.use_cache = True
    raw_out = out / "raw"
    raw_out.mkdir(parents=True, exist_ok=True)
    gold_tx = {
        r["id"]: r["transcript"]
        for r in map(
            json.loads, (track3 / "audio/partb/gold_transcripts.jsonl").read_text().splitlines()
        )
    }
    for mode in ("oracle_ft", "cascade_ft"):
        for source in PART_B_SOURCES:
            tx = (
                gold_tx
                if mode == "oracle_ft"
                else {
                    r["id"]: r["transcript"]
                    for r in map(
                        json.loads, (asr_dir / f"asr_{source}.jsonl").read_text().splitlines()
                    )
                }
            )
            items = [
                json.loads(x)
                for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
            ]
            path = raw_out / f"partb_{source}__{mode}.jsonl"
            done = _done(path)
            with path.open("a", encoding="utf-8") as handle:
                for item in items:
                    if item["item_id"] in done:
                        continue
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT + "\n\nList of tools:"},
                        {"role": "user", "content": tx[item["item_id"]]},
                    ]
                    ids = tokenizer.apply_chat_template(
                        messages,
                        tools=[catalog[n] for n in item["candidate_tools"]],
                        add_generation_prompt=True,
                        enable_thinking=False,
                        return_tensors="pt",
                        return_dict=True,
                    ).to(device)
                    s0 = time.perf_counter()
                    with torch.inference_mode():
                        gen = merged.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                    toks = gen[0, ids["input_ids"].shape[1] :]
                    rec = {
                        "id": item["item_id"],
                        "text": tokenizer.decode(toks, skip_special_tokens=True),
                        "n_tokens": len(toks),
                        "seconds": time.perf_counter() - s0,
                        "truncated": len(toks) >= MAX_NEW_TOKENS,
                    }
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()


def run_ar_canary(root: Path, out: Path) -> None:
    model, processor = load_merged_s2a(root, 1.0)
    device = str(model.device)
    ar_items = _load_fleurs_ar_eg_items(root / ".cache" / "fleurs_ar_eg")
    preds_path = out / "fleurs_ar_eg__s2a.jsonl"
    done_map = (
        {
            r["id"]: r["prediction"]
            for r in map(json.loads, preds_path.read_text().splitlines())
            if r
        }
        if preds_path.exists()
        else {}
    )
    with preds_path.open("a", encoding="utf-8") as handle:
        for it in ar_items:
            item_id = str(it["id"])
            if item_id in done_map:
                continue
            dec = decode_and_validate_audio(Path(str(it["audio_path"])))
            pred = transcribe_audio_greedy(
                model,
                processor,
                dec.samples,
                decoding_config=ARABIC_DECODING,
                device=device,
                sample_rate=dec.sample_rate,
            )
            done_map[item_id] = pred
            handle.write(json.dumps({"id": item_id, "prediction": pred}, ensure_ascii=False) + "\n")
            handle.flush()
    metrics = _score_arabic_predictions(ar_items, done_map)
    (out / "fleurs_ar_eg_summary.json").write_text(json.dumps(metrics, indent=2) + "\n")


def run_merge_eval(
    root: Path, out: Path, parquet: Path, alpha: float, shard: int, num_shards: int
) -> None:
    tag = f"s2a_a{round(alpha * 100)}"
    model, processor = load_merged_s2a(root, alpha)
    track3 = root / "artifacts" / "track3"
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    mine = ids[shard::num_shards]
    rows = {r["id"]: r for r in pq.read_table(parquet).to_pylist() if r["id"] in set(mine)}
    path = out / f"audiofc__{tag}__shard{shard}.jsonl"
    done = _done(path)
    with path.open("a", encoding="utf-8") as handle:
        for sid in mine:
            if sid not in done:
                rec = run_audiofc_item(model, processor, rows[sid], "base_default")
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    for source in ("massive_ar", "slurp_tn"):
        items = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        path = out / f"partb_{source}__native_{tag}__shard{shard}.jsonl"
        done = _done(path)
        with path.open("a", encoding="utf-8") as handle:
            for item in items[shard::num_shards]:
                if item["item_id"] not in done:
                    rec = run_partb_item(model, processor, item, catalog, track3)
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("export-transcripts", "text-control", "ar-canary", "merge-eval")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path)
    parser.add_argument("--asr-dir", type=Path)
    parser.add_argument("--audiofc-parquet", type=Path)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.stage == "export-transcripts":
        print(json.dumps({"exported": export_train_transcripts(args.root, args.out)}))
    elif args.stage == "text-control":
        args.out.mkdir(parents=True, exist_ok=True)
        run_text_control(args.root, args.out, args.transcripts, args.asr_dir)
    elif args.stage == "ar-canary":
        args.out.mkdir(parents=True, exist_ok=True)
        run_ar_canary(args.root, args.out)
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        run_merge_eval(
            args.root, args.out, args.audiofc_parquet, args.alpha, args.shard, args.num_shards
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

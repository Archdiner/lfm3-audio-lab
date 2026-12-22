"""Track 3B/4 controls: text control, B3 cascade_lfm3, H2 Part B ASR, merge sweep, and T4b.

- `export-transcripts`: map every speech row in `train_manifest.jsonl` to its gold transcript.
- `text-control`: fine-tune `LFM3-1.7B` (LoRA r=16, 1 epoch = 195 steps, seed 42, thinking off) on
  the exact 3,115 `s2a-3b` rows using gold transcripts, then evaluate `oracle_ft` and `cascade_ft`.
- `partb-asr`: transcribe locked Part B audio clips with LFM3 (`base`, `s2a`, or `t4b`) in greedy
  ASR mode (`Perform ASR in Arabic.` for `massive_ar`, `Perform ASR.` for `slurp_tn`,
  `Perform ASR in English.` for `slurp_en`).
- `text-cascade-eval`: run the saved `LFM3-1.7B-ft` LoRA checkpoint on any Part B ASR JSONL set
  (used for B3 `cascade_lfm3` and `cascade_ft` parity verification).
- `ar-canary` / `adapter-canaries`: run LibriSpeech EN[:500] and FLEURS ar_eg (416) ASR canaries.
- `merge-eval`: evaluate linearly merged `(1 - alpha) * base + alpha * adapter` on AudioFC + Part B.
- `t4b-train` / `t4b-audit`: train and audit Encoder+LM LoRA (`freeze_audio_encoder=False`).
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
from lfm3_lab.data.prepare_urdu import materialize_missing_audio_for_manifests
from lfm3_lab.data.qa import load_manifest_jsonl, write_manifest_jsonl
from lfm3_lab.data.track3_sources import PART_B_SOURCES, PartBSource
from lfm3_lab.eval.comparators import (
    ARABIC_DECODING,
    _load_fleurs_ar_eg_items,
    _score_arabic_predictions,
)
from lfm3_lab.eval.slurp_tools import SYSTEM_PROMPT
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    build_optimizer_param_groups,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
    transcribe_audio_greedy,
)
from lfm3_lab.ops.mixat_stage import MIXAT_DECODING, save_trainable_weights_atomic
from lfm3_lab.ops.s2a_prepare import iter_massive_train, iter_slurp_train
from lfm3_lab.ops.s2a_stage import (
    ADAPTERS,
    CONFIG,
    EN_ASR,
    EPOCHS,
    WARMUP_FRACTION,
    build_example,
    resolve_tools,
)
from lfm3_lab.ops.track3_cascade import MAX_NEW_TOKENS, TEXT_MODEL, TEXT_REVISION
from lfm3_lab.ops.track3_gpu import run_audiofc_item, run_partb_item
from lfm3_lab.ops.track3_prepare import slurp_metadata
from lfm3_lab.schemas import DecodingConfig, TrainConfig
from lfm3_lab.train.s2a_collator import ToolSFTExample, collate_tool_example
from lfm3_lab.train.trainer import DeterministicLazyBatchStream, PreparedBatch, SFTTrainer

T4B_ARM_NAME = "t4b-encoder-lm-lora"
T4B_CONFIG = TrainConfig(
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    freeze_audio_encoder=False,
    freeze_audio_codec=True,
    unfreeze_projector=False,
    lr=2e-4,
    micro_batch_size=1,
    grad_accum=16,
    max_duration_s=30.0,
    seed=42,
    save_steps=50,
)
T4B_FORBIDDEN_PARTS: tuple[str, ...] = (
    "audio_projector",
    "depth_decoder",
    "audio_codec",
    "codebook_embedding",
    "downsample",
)
PARTB_ASR_DECODING: dict[PartBSource, DecodingConfig] = {
    "massive_ar": ARABIC_DECODING,
    "slurp_tn": MIXAT_DECODING,
    "slurp_en": EN_ASR,
}


def scale_lora_state(state: Mapping[str, torch.Tensor], alpha: float) -> dict[str, torch.Tensor]:
    """Scale `lora_B` by alpha so `W_0 + (alpha * B) @ A == (1 - alpha) * W_0 + alpha * W_tuned`."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    return {k: (v * alpha if "lora_B" in k else v.clone()) for k, v in state.items()}


def load_adapter_merged(
    root: Path,
    adapter_path: Path | None,
    alpha: float,
    *,
    config: TrainConfig = CONFIG,
) -> tuple[Any, Any]:
    """Load LFM3-Audio-2B and optionally merge a scaled LoRA adapter into base weights."""
    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    if adapter_path is None or alpha == 0.0:
        return model.eval(), processor
    resolved = adapter_path if adapter_path.is_absolute() else root / adapter_path
    peft_model = apply_lora_and_freeze_audio(model, config)
    state: dict[str, torch.Tensor] = torch.load(resolved, map_location="cpu", weights_only=True)
    expected = {n for n, p in peft_model.named_parameters() if p.requires_grad}
    unknown = set(state) - set(peft_model.state_dict())
    missing = expected - set(state)
    if unknown or missing:
        raise RuntimeError(
            f"Adapter key mismatch for {resolved}: {len(unknown)} unknown, {len(missing)} missing"
        )
    peft_model.load_state_dict(scale_lora_state(state, alpha), strict=False)
    return peft_model.merge_and_unload().eval(), processor


def load_merged_s2a(root: Path, alpha: float) -> tuple[Any, Any]:
    return load_adapter_merged(root, Path(ADAPTERS["s2a"]), alpha, config=CONFIG)


def audit_t4b_weights(path: Path) -> dict[str, Any]:
    """Verify T4b weights: encoder + LM LoRA only, zero forbidden parts, finite, non-zero B."""
    state: dict[str, torch.Tensor] = torch.load(path, map_location="cpu", weights_only=True)
    encoder_keys = sorted(k for k in state if "audio_encoder" in k)
    lm_keys = sorted(k for k in state if "language_model" in k)
    enc_b_sq = sum(
        float(state[k].float().pow(2).sum().item()) for k in encoder_keys if "lora_B" in k
    )
    lm_b_sq = sum(float(state[k].float().pow(2).sum().item()) for k in lm_keys if "lora_B" in k)
    return {
        "tensors": len(state),
        "params": sum(int(t.numel()) for t in state.values()),
        "encoder_tensors": len(encoder_keys),
        "encoder_params": sum(int(state[k].numel()) for k in encoder_keys),
        "encoder_lora_b_l2": math.sqrt(enc_b_sq),
        "lm_tensors": len(lm_keys),
        "lm_params": sum(int(state[k].numel()) for k in lm_keys),
        "lm_lora_b_l2": math.sqrt(lm_b_sq),
        "non_lora": sorted(k for k in state if "lora_" not in k),
        "forbidden_part_tensors": sorted(
            k for k in state if any(part in k for part in T4B_FORBIDDEN_PARTS)
        ),
        "non_finite": sorted(k for k, t in state.items() if not torch.isfinite(t).all()),
    }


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


def _text_lora_config() -> LoraConfig:
    return LoraConfig(
        r=CONFIG.lora_r,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        target_modules=list(CONFIG.target_modules),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )


def _load_merged_text_ft(weights_path: Path, device: str, dtype: torch.dtype) -> tuple[Any, Any]:
    tokenizer: Any = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    model_cls: Any = AutoModelForCausalLM
    base: Any = model_cls.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, dtype=dtype).to(
        device
    )
    peft_model = get_peft_model(base, _text_lora_config())
    state: dict[str, torch.Tensor] = torch.load(weights_path, map_location="cpu", weights_only=True)
    expected = {n for n, p in peft_model.named_parameters() if p.requires_grad}
    unknown = set(state) - set(peft_model.state_dict())
    missing = expected - set(state)
    if unknown or missing:
        raise RuntimeError(
            f"Text adapter mismatch for {weights_path}: "
            f"{len(unknown)} unknown, {len(missing)} missing"
        )
    peft_model.load_state_dict(state, strict=False)
    merged: Any = peft_model.merge_and_unload().eval()
    merged.config.use_cache = True
    return merged, tokenizer


def _eval_text_model_on_partb(
    merged: Any,
    tokenizer: Any,
    track3: Path,
    catalog: Mapping[str, Any],
    tx_by_source: Mapping[PartBSource, Mapping[str, str]],
    raw_out: Path,
    mode_name: str,
    sources: Sequence[PartBSource],
    device: str,
) -> None:
    raw_out.mkdir(parents=True, exist_ok=True)
    for source in sources:
        tx = tx_by_source[source]
        items = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        path = raw_out / f"partb_{source}__{mode_name}.jsonl"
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


def _read_asr_transcripts(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        rec = json.loads(line)
        val = rec.get("transcript") if "transcript" in rec else rec.get("prediction", "")
        out[str(rec["id"])] = str(val or "")
    return out


def run_text_control(root: Path, out: Path, transcripts_path: Path, asr_dir: Path) -> None:
    track3 = root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    records = [
        json.loads(x) for x in (track3 / "s2a" / "train_manifest.jsonl").read_text().splitlines()
    ]
    speech_tx: dict[str, str] = json.loads(transcripts_path.read_text(encoding="utf-8"))

    device, dtype = default_device_and_dtype()
    weights_file = out / "text_weights" / "trainable_weights.pt"
    if weights_file.exists():
        merged, tokenizer = _load_merged_text_ft(weights_file, device, dtype)
    else:
        tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
        model_cls: Any = AutoModelForCausalLM
        base: Any = model_cls.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, dtype=dtype).to(
            device
        )
        base.config.use_cache = False
        model = get_peft_model(base, _text_lora_config())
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
        merged_any: Any = model.merge_and_unload().eval()
        merged_any.config.use_cache = True
        merged = merged_any

    gold_tx = {
        r["id"]: r["transcript"]
        for r in map(
            json.loads, (track3 / "audio/partb/gold_transcripts.jsonl").read_text().splitlines()
        )
    }
    _eval_text_model_on_partb(
        merged,
        tokenizer,
        track3,
        catalog,
        {s: gold_tx for s in PART_B_SOURCES},
        out / "raw",
        "oracle_ft",
        PART_B_SOURCES,
        device,
    )
    cohere_tx = {s: _read_asr_transcripts(asr_dir / f"asr_{s}.jsonl") for s in PART_B_SOURCES}
    _eval_text_model_on_partb(
        merged,
        tokenizer,
        track3,
        catalog,
        cohere_tx,
        out / "raw",
        "cascade_ft",
        PART_B_SOURCES,
        device,
    )


def run_text_cascade_eval(
    root: Path,
    out: Path,
    weights_path: Path,
    asr_dir: Path,
    asr_prefix: str,
    mode_name: str,
    sources: Sequence[PartBSource],
) -> None:
    """Run saved `LFM3-1.7B-ft` LoRA adapter over precomputed ASR transcripts (B3)."""
    track3 = root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    device, dtype = default_device_and_dtype()
    merged, tokenizer = _load_merged_text_ft(weights_path, device, dtype)
    tx_by_source = {s: _read_asr_transcripts(asr_dir / f"{asr_prefix}_{s}.jsonl") for s in sources}
    _eval_text_model_on_partb(
        merged, tokenizer, track3, catalog, tx_by_source, out, mode_name, sources, device
    )


def run_partb_asr(
    root: Path,
    out: Path,
    system: str,
    sources: Sequence[PartBSource],
    *,
    adapter_path: Path | None = None,
    alpha: float = 1.0,
    freeze_audio_encoder: bool = True,
) -> None:
    """Transcribe locked Part B clips with LFM3-Audio-2B (`base`, `s2a`, or `t4b`) greedily."""
    cfg = CONFIG if freeze_audio_encoder else T4B_CONFIG
    resolved_adapter = (
        None
        if system == "base"
        else (adapter_path if adapter_path is not None else Path(ADAPTERS["s2a"]))
    )
    model, processor = load_adapter_merged(root, resolved_adapter, alpha, config=cfg)
    device = str(model.device)
    track3 = root / "artifacts" / "track3"
    out.mkdir(parents=True, exist_ok=True)
    for source in sources:
        dec = PARTB_ASR_DECODING[source]
        items = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        path = out / f"asr_lfm3_{system}_{source}.jsonl"
        done = _done(path)
        with path.open("a", encoding="utf-8") as handle:
            for item in items:
                item_id = str(item["item_id"])
                if item_id in done:
                    continue
                decoded = decode_and_validate_audio(
                    track3 / item["audio_relpath"], max_duration_s=30.0
                )
                t0 = time.perf_counter()
                pred = transcribe_audio_greedy(
                    model,
                    processor,
                    decoded.samples,
                    decoding_config=dec,
                    device=device,
                    sample_rate=decoded.sample_rate,
                )
                rec = {
                    "id": item_id,
                    "transcript": pred,
                    "prompt": dec.prompt,
                    "seconds": time.perf_counter() - t0,
                }
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()


def train_t4b(root: Path, out: Path, max_steps_override: int) -> dict[str, Any]:
    """Train 1-seed Encoder+LM LoRA (T4b) on the exact locked 3,115 s2a-3b examples."""
    track3 = root / "artifacts" / "track3"
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    records = [
        json.loads(x) for x in (track3 / "s2a" / "train_manifest.jsonl").read_text().splitlines()
    ]
    device, dtype = default_device_and_dtype()
    base, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    base.config.use_cache = False
    model = apply_lora_and_freeze_audio(base, T4B_CONFIG)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    optimizer = torch.optim.AdamW(build_optimizer_param_groups(model, T4B_CONFIG))
    steps_per_epoch = math.ceil(len(records) / T4B_CONFIG.effective_batch_size)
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

    rows_any: Any = records
    builder_any: Any = build_batch
    stream = DeterministicLazyBatchStream(
        rows_any, micro_batch_size=1, seed=T4B_CONFIG.seed, shuffle=True, batch_builder=builder_any
    )
    trainer = SFTTrainer(
        config=T4B_CONFIG,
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
        out / "t4b_weights",
        arm_name=T4B_ARM_NAME,
        step=result.global_step,
        loss=result.final_loss,
        config=T4B_CONFIG,
    )
    audit = audit_t4b_weights(weights)
    if (
        audit["encoder_tensors"] <= 0
        or audit["lm_tensors"] <= 0
        or audit["non_lora"]
        or audit["forbidden_part_tensors"]
        or audit["non_finite"]
        or audit["encoder_lora_b_l2"] <= 0.0
    ):
        raise RuntimeError(f"T4b weight/gradient audit failed: {json.dumps(audit)}")
    summary = {
        "arm": T4B_ARM_NAME,
        "examples": len(records),
        "epochs": EPOCHS,
        "max_steps": max_steps,
        "global_step": result.global_step,
        "final_loss": result.final_loss,
        "peak_vram_gb": result.peak_vram_gb,
        "train_seconds": time.monotonic() - start,
        "audit": audit,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_ar_canary(
    root: Path,
    out: Path,
    *,
    tag: str = "s2a",
    adapter_path: Path | None = None,
    alpha: float = 1.0,
    freeze_audio_encoder: bool = True,
) -> None:
    cfg = CONFIG if freeze_audio_encoder else T4B_CONFIG
    resolved = adapter_path if adapter_path is not None else Path(ADAPTERS["s2a"])
    model, processor = load_adapter_merged(root, resolved, alpha, config=cfg)
    device = str(model.device)
    ar_items = _load_fleurs_ar_eg_items(root / ".cache" / "fleurs_ar_eg")
    preds_path = out / f"fleurs_ar_eg__{tag}.jsonl"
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
    (out / f"fleurs_ar_eg_summary__{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n")


def run_en_canary(
    root: Path,
    out: Path,
    manifest: Path,
    n: int,
    *,
    tag: str,
    adapter_path: Path,
    alpha: float = 1.0,
    freeze_audio_encoder: bool = True,
) -> None:
    rows = load_manifest_jsonl(manifest)[:n]
    local = out / f"_librispeech_canary_{tag}.jsonl"
    write_manifest_jsonl(rows, local)
    materialize_missing_audio_for_manifests([local], repo_root=root)
    cfg = CONFIG if freeze_audio_encoder else T4B_CONFIG
    model, processor = load_adapter_merged(root, adapter_path, alpha, config=cfg)
    device = str(model.device)
    path = out / f"librispeech_canary__{tag}.jsonl"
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


def run_merge_eval(
    root: Path,
    out: Path,
    parquet: Path,
    alpha: float,
    shard: int,
    num_shards: int,
    *,
    tag: str | None = None,
    adapter_path: Path | None = None,
    freeze_audio_encoder: bool = True,
    include_slurp_en: bool = False,
) -> None:
    resolved_tag = tag or f"s2a_a{round(alpha * 100)}"
    cfg = CONFIG if freeze_audio_encoder else T4B_CONFIG
    resolved_adapter = adapter_path if adapter_path is not None else Path(ADAPTERS["s2a"])
    model, processor = load_adapter_merged(root, resolved_adapter, alpha, config=cfg)
    track3 = root / "artifacts" / "track3"
    ids = [
        json.loads(x)["id"]
        for x in (track3 / "manifests/audiofc_slice.jsonl").read_text().splitlines()
    ]
    mine = ids[shard::num_shards]
    rows = {r["id"]: r for r in pq.read_table(parquet).to_pylist() if r["id"] in set(mine)}
    path = out / f"audiofc__{resolved_tag}__shard{shard}.jsonl"
    done = _done(path)
    with path.open("a", encoding="utf-8") as handle:
        for sid in mine:
            if sid not in done:
                rec = run_audiofc_item(model, processor, rows[sid], "base_default")
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                handle.flush()
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    sources: tuple[PartBSource, ...] = (
        ("slurp_en", "massive_ar", "slurp_tn") if include_slurp_en else ("massive_ar", "slurp_tn")
    )
    for source in sources:
        items = [
            json.loads(x)
            for x in (track3 / f"manifests/partb_{source}.jsonl").read_text().splitlines()
        ]
        path = out / f"partb_{source}__native_{resolved_tag}__shard{shard}.jsonl"
        done = _done(path)
        with path.open("a", encoding="utf-8") as handle:
            for item in items[shard::num_shards]:
                if item["item_id"] not in done:
                    rec = run_partb_item(model, processor, item, catalog, track3)
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()


def _parse_sources(raw: str) -> tuple[PartBSource, ...]:
    out: list[PartBSource] = []
    for tok in raw.split(","):
        s = tok.strip()
        if s not in PART_B_SOURCES:
            raise ValueError(f"Unknown Part B source: {s!r}")
        out.append(s)
    return tuple(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "export-transcripts",
            "text-control",
            "text-cascade-eval",
            "partb-asr",
            "ar-canary",
            "en-canary",
            "merge-eval",
            "t4b-train",
            "t4b-audit",
        ),
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path)
    parser.add_argument("--asr-dir", type=Path)
    parser.add_argument("--asr-prefix", type=str, default="asr_lfm3_base")
    parser.add_argument("--mode-name", type=str, default="cascade_lfm3")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--system", type=str, default="base")
    parser.add_argument("--sources", type=str, default="massive_ar,slurp_tn")
    parser.add_argument("--audiofc-parquet", type=Path)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument("--encoder-lora", action="store_true")
    parser.add_argument("--include-slurp-en", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--librispeech-manifest", type=Path)
    parser.add_argument("--canary-n", type=int, default=500)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args(argv)

    if args.stage == "export-transcripts":
        print(json.dumps({"exported": export_train_transcripts(args.root, args.out)}))
    elif args.stage == "text-control":
        args.out.mkdir(parents=True, exist_ok=True)
        run_text_control(args.root, args.out, args.transcripts, args.asr_dir)
    elif args.stage == "text-cascade-eval":
        args.out.mkdir(parents=True, exist_ok=True)
        run_text_cascade_eval(
            args.root,
            args.out,
            args.weights,
            args.asr_dir,
            args.asr_prefix,
            args.mode_name,
            _parse_sources(args.sources),
        )
    elif args.stage == "partb-asr":
        args.out.mkdir(parents=True, exist_ok=True)
        run_partb_asr(
            args.root,
            args.out,
            args.system,
            _parse_sources(args.sources),
            adapter_path=args.weights,
            alpha=args.alpha,
            freeze_audio_encoder=not args.encoder_lora,
        )
    elif args.stage == "ar-canary":
        args.out.mkdir(parents=True, exist_ok=True)
        run_ar_canary(
            args.root,
            args.out,
            tag=args.tag or "s2a",
            adapter_path=args.weights,
            alpha=args.alpha,
            freeze_audio_encoder=not args.encoder_lora,
        )
    elif args.stage == "en-canary":
        args.out.mkdir(parents=True, exist_ok=True)
        run_en_canary(
            args.root,
            args.out,
            args.librispeech_manifest,
            args.canary_n,
            tag=args.tag or "t4b",
            adapter_path=args.weights,
            alpha=args.alpha,
            freeze_audio_encoder=not args.encoder_lora,
        )
    elif args.stage == "t4b-train":
        args.out.mkdir(parents=True, exist_ok=True)
        print(json.dumps(train_t4b(args.root, args.out, args.max_steps), indent=2))
    elif args.stage == "t4b-audit":
        print(json.dumps(audit_t4b_weights(args.weights), indent=2))
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        run_merge_eval(
            args.root,
            args.out,
            args.audiofc_parquet,
            args.alpha,
            args.shard,
            args.num_shards,
            tag=args.tag,
            adapter_path=args.weights,
            freeze_audio_encoder=not args.encoder_lora,
            include_slurp_en=args.include_slurp_en,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Remote A100 stage runner invoked by barge/run_stage.sh for baseline/smoke/train/merge_eval."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch

from lfm3_lab.data.audio import decode_and_validate_audio, sha256_file
from lfm3_lab.data.prepare_urdu import materialize_missing_audio_for_manifests
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.eval.metrics import diagnose_top_errors
from lfm3_lab.eval.runner import (
    ManifestEvalOutput,
    evaluate_manifest_with_model,
    load_verified_eval_output,
    save_eval_outputs,
    verify_batched_eval_parity,
)
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
)
from lfm3_lab.ops.decision_tree import (
    MERGE_SWEEP_ALPHAS,
    MergeCandidate,
    next_oom_config,
    select_pareto_merge,
)
from lfm3_lab.ops.eval_lock import verify_eval_lock
from lfm3_lab.ops.state_machine import (
    StageName,
    StageResult,
    StageStatus,
    check_stage2_smoke_gate,
    check_stage3_train_gate,
)
from lfm3_lab.schemas import DecodingConfig, EvalReport, ManifestRow, TrainConfig
from lfm3_lab.train.collator import LFM3AudioTextSFTCollator, SFTExample
from lfm3_lab.train.trainer import (
    DeterministicLazyBatchStream,
    PreparedBatch,
    SFTTrainer,
    find_latest_complete_checkpoint,
    load_train_manifest,
    verify_checkpoint_reload_parity,
)

logger = logging.getLogger(__name__)

ADAPTER_WEIGHTS_FILENAME = "adapter_weights.pt"
ADAPTER_META_FILENAME = "adapter_meta.json"
STAGE3_ADAPTER_DIRNAME = "stage3_lora_adapter"

RemoteStageKey = Literal["baseline", "smoke", "train", "merge_eval"]

STAGE_REQUIRED_MANIFESTS: dict[RemoteStageKey, tuple[str, ...]] = {
    "baseline": (
        "fleurs_ur_pk_test.jsonl",
        "cv_ur_dev.jsonl",
        "cv_ur_test.jsonl",
        "librispeech_test_clean.jsonl",
    ),
    "smoke": (
        "cv_ur_train.jsonl",
        "cv_ur_dev.jsonl",
    ),
    "train": (
        "cv_ur_train.jsonl",
        "fleurs_ur_pk_test.jsonl",
    ),
    "merge_eval": (
        "fleurs_ur_pk_test.jsonl",
        "cv_ur_dev.jsonl",
        "cv_ur_test.jsonl",
        "librispeech_test_clean.jsonl",
    ),
}

REMOTE_STAGE_TO_DAG: dict[RemoteStageKey, StageName] = {
    "baseline": "STAGE_1_BASELINE",
    "smoke": "STAGE_2_SMOKE",
    "train": "STAGE_3_FULL_TRAIN",
    "merge_eval": "STAGE_4_MERGE_AND_RETENTION",
}

URDU_DECODING = DecodingConfig(prompt="Perform ASR in Urdu.")
ENGLISH_DECODING = DecodingConfig(prompt="Perform ASR in English.")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _write_stage_result(out_dir: Path, result: StageResult) -> Path:
    dest = out_dir / "stage_result.json"
    _atomic_write_text(dest, result.model_dump_json(indent=2) + "\n")
    return dest


def save_lora_adapter_atomic(
    model: torch.nn.Module,
    dest_dir: Path,
    *,
    step: int,
    loss: float,
    config: TrainConfig,
) -> Path:
    """Save compact LoRA/trainable adapter tensors atomically (~40 MB vs multi-GB full weights)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    trainable_names = {name for name, param in model.named_parameters() if param.requires_grad}
    adapter_state = {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.state_dict().items()
        if key in trainable_names or "lora_" in key
    }
    if not adapter_state:
        raise RuntimeError("No trainable or LoRA adapter tensors found in model state_dict")

    tmp_weights = dest_dir / f".{ADAPTER_WEIGHTS_FILENAME}.tmp.{os.getpid()}"
    torch.save(adapter_state, tmp_weights)
    with tmp_weights.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp_weights, dest_dir / ADAPTER_WEIGHTS_FILENAME)

    meta = {
        "step": step,
        "loss": loss,
        "tensor_count": len(adapter_state),
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
    }
    _atomic_write_text(dest_dir / ADAPTER_META_FILENAME, json.dumps(meta, indent=2) + "\n")
    return dest_dir


def scale_lora_adapter_state(
    adapter_state: dict[str, torch.Tensor],
    alpha: float,
) -> dict[str, torch.Tensor]:
    """Compute exact linear LoRA merge W_0 + alpha * (B @ A) by scaling lora_B tensors by alpha."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    scaled: dict[str, torch.Tensor] = {}
    has_lora_b = any("lora_b" in key.lower() for key in adapter_state)
    for key, tensor in adapter_state.items():
        if not torch.is_floating_point(tensor):
            scaled[key] = tensor.clone()
        elif has_lora_b:
            if "lora_b" in key.lower():
                scaled[key] = (tensor.to(torch.float32) * alpha).to(dtype=tensor.dtype)
            else:
                scaled[key] = tensor.clone()
        else:
            scaled[key] = (tensor.to(torch.float32) * alpha).to(dtype=tensor.dtype)
    return scaled


def load_adapter_weights_strict(
    model: torch.nn.Module,
    adapter_state: dict[str, torch.Tensor],
) -> None:
    """Load adapter weights into model after verifying every adapter key exists in model."""
    model_keys = set(model.state_dict().keys())
    unknown = sorted(set(adapter_state.keys()) - model_keys)
    if unknown:
        raise RuntimeError(f"Adapter checkpoint has unexpected keys: {unknown[:5]}")
    model.load_state_dict(adapter_state, strict=False)


def _collate_row_chunk(
    chunk: Sequence[ManifestRow],
    *,
    repo_root: Path,
    collator: LFM3AudioTextSFTCollator,
    max_duration_s: float,
    device: str,
) -> PreparedBatch:
    examples: list[SFTExample] = []
    total_dur = 0.0
    for row in chunk:
        audio_path = Path(row.audio_path)
        if not audio_path.is_absolute():
            audio_path = repo_root / audio_path
        decoded = decode_and_validate_audio(audio_path, max_duration_s=max_duration_s)
        total_dur += decoded.duration_s
        examples.append(
            SFTExample(
                id=row.id,
                audio=decoded.samples,
                sample_rate=decoded.sample_rate,
                duration_s=decoded.duration_s,
                gold_text=row.canonical_text,
                task="urdu_asr",
            )
        )
    collated = collator(examples)
    moved = {k: v.to(device) for k, v in collated.items()}
    return PreparedBatch(tensors=moved, audio_duration_s=total_dur)


def _build_lazy_batch_stream(
    rows: Sequence[ManifestRow],
    *,
    repo_root: Path,
    collator: LFM3AudioTextSFTCollator,
    micro_batch_size: int,
    max_duration_s: float,
    seed: int,
    device: str,
    shuffle: bool = True,
) -> DeterministicLazyBatchStream:
    """Create a lazy 1-micro-batch-at-a-time stream with deterministic (seed + epoch) shuffle."""
    eligible = [row for row in rows if row.duration_s <= max_duration_s]
    if not eligible:
        raise ValueError(f"No rows with duration_s <= {max_duration_s}")
    return DeterministicLazyBatchStream(
        eligible,
        micro_batch_size=micro_batch_size,
        seed=seed,
        shuffle=shuffle,
        batch_builder=lambda chunk: _collate_row_chunk(
            chunk,
            repo_root=repo_root,
            collator=collator,
            max_duration_s=max_duration_s,
            device=device,
        ),
    )


def _run_with_oom_fallback(
    initial_config: TrainConfig,
    train_rows: Sequence[ManifestRow],
    *,
    repo_root: Path,
    processor: Any,
    model: Any,
    output_dir: Path,
    heartbeat_path: Path,
    max_steps: int,
    overfit_n: int | None,
    resume: bool,
    device: str,
) -> tuple[TrainConfig, Any]:
    cfg: TrainConfig | None = initial_config
    audio_tid = getattr(processor, "audio_token_id", None)
    audio_tids = frozenset({int(audio_tid)}) if audio_tid is not None else frozenset()
    collator = LFM3AudioTextSFTCollator(processor, audio_token_ids=audio_tids)
    active_rows = list(train_rows[:overfit_n]) if overfit_n is not None else list(train_rows)

    while cfg is not None:
        try:
            stream = _build_lazy_batch_stream(
                active_rows,
                repo_root=repo_root,
                collator=collator,
                micro_batch_size=cfg.micro_batch_size,
                max_duration_s=cfg.max_duration_s,
                seed=cfg.seed,
                device=device,
                shuffle=(overfit_n is None),
            )
            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=cfg.lr,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_steps)
            trainer = SFTTrainer(
                config=cfg,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                output_dir=output_dir,
                heartbeat_path=heartbeat_path,
                heartbeat_interval_s=60.0,
            )
            metrics = trainer.train(
                stream,
                max_steps=max_steps,
                overfit_n=overfit_n,
                resume=resume,
            )
            del optimizer, scheduler, trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return cfg, metrics
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            fallback = next_oom_config(cfg)
            if fallback is None:
                raise
            logger.warning(
                "CUDA OOM; applying bounded OOM fallback -> mbs=%d grad_accum=%d max_dur=%.1f",
                fallback.micro_batch_size,
                fallback.grad_accum,
                fallback.max_duration_s,
            )
            cfg = fallback

    raise RuntimeError("Exhausted bounded OOM fallback chain")


def _resolve_verified_eval_batch_size(
    *,
    model: Any,
    processor: Any,
    parity_manifest: Path,
    repo_root: Path,
    device: str,
    out_dir: Path,
    requested_batch_size: int = 8,
) -> tuple[int, Path]:
    """Run 8-clip batch_size=8 vs batch_size=1 parity check; fall back to 1 on any drift."""
    parity = verify_batched_eval_parity(
        model=model,
        processor=processor,
        manifest_path=parity_manifest,
        repo_root=repo_root,
        decoding_config=URDU_DECODING,
        device=device,
        batch_size=requested_batch_size,
        n_clips=requested_batch_size,
    )
    parity_path = out_dir / "batch_parity_check.json"
    _atomic_write_text(
        parity_path,
        json.dumps(
            {
                "batch_size": parity.batch_size,
                "checked_clips": parity.checked_clips,
                "exact_matches": parity.exact_matches,
                "passed": parity.passed,
                "mismatches": parity.mismatches,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
    )
    return (requested_batch_size if parity.passed else 1), parity_path


def _try_reuse_precomputed_eval(
    *,
    precomputed_dir: Path,
    prefix: str,
    manifest_path: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]] | None:
    report_src = precomputed_dir / f"{prefix}_report.json"
    preds_src = precomputed_dir / f"{prefix}_predictions.jsonl"
    samples_src = precomputed_dir / f"{prefix}_samples_25.json"
    if not (report_src.is_file() and preds_src.is_file() and samples_src.is_file()):
        return None
    report = EvalReport.model_validate_json(report_src.read_text(encoding="utf-8"))
    expected_sha = sha256_file(manifest_path)
    if report.manifest_sha256 != expected_sha:
        logger.warning(
            "Ignoring precomputed %s: manifest_sha256 mismatch (%s != %s)",
            prefix,
            report.manifest_sha256,
            expected_sha,
        )
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}
    for suffix, src in (
        ("report", report_src),
        ("predictions", preds_src),
        ("samples_25", samples_src),
    ):
        dest = out_dir / src.name
        shutil.copy2(src, dest)
        artifacts[f"{prefix}_{suffix}"] = str(dest)
    logger.info("Reused verified precomputed %s (wer=%.4f)", prefix, report.wer)
    return report.model_dump(mode="json"), artifacts


def run_baseline_stage(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    heartbeat_path: Path,
) -> StageResult:
    """STAGE_1_BASELINE: zero-shot LFM3-Audio-2B on FLEURS ur_pk, CV dev/test, and LibriSpeech."""
    started_at = datetime.now(UTC).isoformat()
    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    manifests_dir = artifacts_dir / "manifests"
    precomputed_dir = artifacts_dir / "precomputed_baseline"

    eval_bs, parity_path = _resolve_verified_eval_batch_size(
        model=model,
        processor=processor,
        parity_manifest=manifests_dir / "fleurs_ur_pk_test.jsonl",
        repo_root=repo_root,
        device=device,
        out_dir=out_dir,
        requested_batch_size=8,
    )

    eval_specs: list[tuple[str, Path, DecodingConfig, Literal["ur_v1", "en_v1"]]] = [
        ("fleurs_ur_pk_test", manifests_dir / "fleurs_ur_pk_test.jsonl", URDU_DECODING, "ur_v1"),
        ("cv_ur_dev", manifests_dir / "cv_ur_dev.jsonl", URDU_DECODING, "ur_v1"),
        ("cv_ur_test", manifests_dir / "cv_ur_test.jsonl", URDU_DECODING, "ur_v1"),
        (
            "librispeech_test_clean",
            manifests_dir / "librispeech_test_clean.jsonl",
            ENGLISH_DECODING,
            "en_v1",
        ),
    ]

    metrics_payload: dict[str, Any] = {}
    artifacts: dict[str, str] = {"batch_parity_check": str(parity_path)}
    for key, manifest_path, decoding_cfg, norm_ver in eval_specs:
        reused = _try_reuse_precomputed_eval(
            precomputed_dir=precomputed_dir,
            prefix=f"baseline_{key}",
            manifest_path=manifest_path,
            out_dir=out_dir,
        )
        if reused is not None:
            rep_dict, saved = reused
            artifacts.update(saved)
            metrics_payload[key] = rep_dict
            continue

        out = evaluate_manifest_with_model(
            model=model,
            processor=processor,
            manifest_path=manifest_path,
            repo_root=repo_root,
            decoding_config=decoding_cfg,
            normalizer_version=norm_ver,
            device=device,
            eval_batch_size=eval_bs,
            heartbeat_path=heartbeat_path,
            heartbeat_interval_s=60.0,
        )
        saved = save_eval_outputs(out, out_dir, prefix=f"baseline_{key}")
        artifacts.update(saved)
        metrics_payload[key] = out.report.model_dump(mode="json")

    baseline_path = out_dir / "baseline_metrics.json"
    _atomic_write_text(baseline_path, json.dumps(metrics_payload, indent=2) + "\n")
    artifacts["baseline_metrics"] = str(baseline_path)

    return StageResult(
        stage="STAGE_1_BASELINE",
        status="passed",
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        gate_passed=True,
        metrics={
            "eval_batch_size": eval_bs,
            "fleurs_ur_pk_wer": metrics_payload["fleurs_ur_pk_test"]["wer"],
            "cv_ur_dev_wer": metrics_payload["cv_ur_dev"]["wer"],
            "cv_ur_test_wer": metrics_payload["cv_ur_test"]["wer"],
            "librispeech_en_wer": metrics_payload["librispeech_test_clean"]["wer"],
        },
        artifacts=artifacts,
    )


def run_smoke_stage(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    heartbeat_path: Path,
    baseline_metrics_path: Path,
) -> StageResult:
    """STAGE_2_SMOKE: --overfit-n 32 (<0.1) + 200-step pilot + reload parity + >=5% WER gain."""
    started_at = datetime.now(UTC).isoformat()
    baseline = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    baseline_dev_wer = float(baseline["cv_ur_dev"]["wer"])

    device, dtype = default_device_and_dtype()
    train_rows = load_train_manifest(artifacts_dir / "manifests" / "cv_ur_train.jsonl")
    base_cfg = TrainConfig(save_steps=50)

    # 1) --overfit-n 32 wiring check (keep checkpoints off /w/out so wait --get stays compact)
    overfit_ckpt_dir = repo_root / "checkpoints" / "smoke_overfit"
    overfit_base, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    overfit_model = apply_lora_and_freeze_audio(overfit_base, base_cfg)
    _, overfit_metrics = _run_with_oom_fallback(
        base_cfg,
        train_rows[:32],
        repo_root=repo_root,
        processor=processor,
        model=overfit_model,
        output_dir=overfit_ckpt_dir,
        heartbeat_path=heartbeat_path,
        max_steps=80,
        overfit_n=32,
        resume=False,
        device=device,
    )
    del overfit_model, overfit_base
    shutil.rmtree(overfit_ckpt_dir, ignore_errors=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) 200-step pilot
    pilot_base, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    pilot_model = apply_lora_and_freeze_audio(pilot_base, base_cfg)
    pilot_ckpt_dir = repo_root / "checkpoints" / "smoke_pilot"
    used_cfg, pilot_metrics = _run_with_oom_fallback(
        base_cfg,
        train_rows,
        repo_root=repo_root,
        processor=processor,
        model=pilot_model,
        output_dir=pilot_ckpt_dir,
        heartbeat_path=heartbeat_path,
        max_steps=200,
        overfit_n=None,
        resume=True,
        device=device,
    )

    latest_ckpt = find_latest_complete_checkpoint(pilot_ckpt_dir)
    if latest_ckpt is None:
        raise RuntimeError(f"Pilot finished with no complete checkpoint in {pilot_ckpt_dir}")

    # 3) Forced checkpoint reload parity check (single lazy clip)
    audio_tid = getattr(processor, "audio_token_id", None)
    audio_tids = frozenset({int(audio_tid)}) if audio_tid is not None else frozenset()
    sample_batch = _collate_row_chunk(
        train_rows[:1],
        repo_root=repo_root,
        collator=LFM3AudioTextSFTCollator(processor, audio_token_ids=audio_tids),
        max_duration_s=used_cfg.max_duration_s,
        device=device,
    ).tensors
    parity_inputs = {k: v for k, v in sample_batch.items() if k != "labels"}

    def _fresh_pilot_factory() -> Any:
        m, _ = load_lfm3_model_and_processor(device=device, dtype=dtype)
        return apply_lora_and_freeze_audio(m, used_cfg)

    parity_diff = verify_checkpoint_reload_parity(
        pilot_model,
        _fresh_pilot_factory,
        latest_ckpt,
        parity_inputs,
        atol=1e-4,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4) Dev eval + hard Stage 2 gate (verify batch_size=8 parity on 8 clips first)
    eval_bs, _ = _resolve_verified_eval_batch_size(
        model=pilot_model,
        processor=processor,
        parity_manifest=artifacts_dir / "manifests" / "cv_ur_dev.jsonl",
        repo_root=repo_root,
        device=device,
        out_dir=out_dir,
        requested_batch_size=8,
    )
    dev_eval = evaluate_manifest_with_model(
        model=pilot_model,
        processor=processor,
        manifest_path=artifacts_dir / "manifests" / "cv_ur_dev.jsonl",
        repo_root=repo_root,
        decoding_config=URDU_DECODING,
        normalizer_version="ur_v1",
        device=device,
        eval_batch_size=eval_bs,
        heartbeat_path=heartbeat_path,
        heartbeat_interval_s=60.0,
    )
    saved_eval = save_eval_outputs(dev_eval, out_dir, prefix="smoke_cv_ur_dev")

    gate_ok, diagnosis = check_stage2_smoke_gate(
        overfit_loss=overfit_metrics.final_loss,
        reload_parity_max_diff=parity_diff,
        baseline_dev_wer=baseline_dev_wer,
        pilot_dev_wer=dev_eval.report.wer,
    )
    status: StageStatus = "passed" if gate_ok else "halted_clean_red"
    return StageResult(
        stage="STAGE_2_SMOKE",
        status=status,
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        gate_passed=gate_ok,
        metrics={
            "overfit_loss": overfit_metrics.final_loss,
            "pilot_loss": pilot_metrics.final_loss,
            "reload_parity_max_diff": parity_diff,
            "baseline_dev_wer": baseline_dev_wer,
            "pilot_dev_wer": dev_eval.report.wer,
            "peak_vram_gb": pilot_metrics.peak_vram_gb,
            "audio_min_per_gpu_min": pilot_metrics.audio_min_per_gpu_min,
        },
        artifacts={**saved_eval, "pilot_checkpoint": str(latest_ckpt)},
        diagnosis=diagnosis,
    )


def run_full_train_stage(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    heartbeat_path: Path,
    baseline_metrics_path: Path,
    epochs: int = 2,
) -> StageResult:
    """STAGE_3_FULL_TRAIN: Full CV Urdu SFT (1-2 epochs, save every 100 steps) + >=15% WER gate."""
    started_at = datetime.now(UTC).isoformat()
    baseline = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    baseline_fleurs_wer = float(baseline["fleurs_ur_pk_test"]["wer"])

    device, dtype = default_device_and_dtype()
    train_rows = load_train_manifest(artifacts_dir / "manifests" / "cv_ur_train.jsonl")
    cfg = TrainConfig(save_steps=100)
    steps_per_epoch = max(1, len(train_rows) // cfg.effective_batch_size)
    max_steps = steps_per_epoch * max(1, epochs)

    base_model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    model = apply_lora_and_freeze_audio(base_model, cfg)
    # Keep full resumable checkpoints on persistent /w/checkpoints, and export compact LoRA adapter
    # into out/stage3_lora_adapter/ for clean Stage 3 -> Stage 4 handoff.
    ckpt_dir = repo_root / "checkpoints" / "stage3"

    _, train_metrics = _run_with_oom_fallback(
        cfg,
        train_rows,
        repo_root=repo_root,
        processor=processor,
        model=model,
        output_dir=ckpt_dir,
        heartbeat_path=heartbeat_path,
        max_steps=max_steps,
        overfit_n=None,
        resume=True,
        device=device,
    )
    latest_ckpt = find_latest_complete_checkpoint(ckpt_dir)
    if latest_ckpt is None:
        raise RuntimeError(f"Full training produced no complete checkpoint in {ckpt_dir}")

    adapter_dir = save_lora_adapter_atomic(
        model,
        out_dir / STAGE3_ADAPTER_DIRNAME,
        step=train_metrics.global_step,
        loss=train_metrics.final_loss,
        config=cfg,
    )

    fleurs_manifest = artifacts_dir / "manifests" / "fleurs_ur_pk_test.jsonl"
    eval_bs, _ = _resolve_verified_eval_batch_size(
        model=model,
        processor=processor,
        parity_manifest=fleurs_manifest,
        repo_root=repo_root,
        device=device,
        out_dir=out_dir,
        requested_batch_size=8,
    )
    fleurs_eval = evaluate_manifest_with_model(
        model=model,
        processor=processor,
        manifest_path=fleurs_manifest,
        repo_root=repo_root,
        decoding_config=URDU_DECODING,
        normalizer_version="ur_v1",
        device=device,
        eval_batch_size=eval_bs,
        heartbeat_path=heartbeat_path,
        heartbeat_interval_s=60.0,
    )
    saved_eval = save_eval_outputs(fleurs_eval, out_dir, prefix="stage3_fleurs_ur_pk")

    plateau = check_stage3_train_gate(
        baseline_eval_wer=baseline_fleurs_wer,
        tuned_eval_wer=fleurs_eval.report.wer,
    )
    artifacts: dict[str, str] = {
        **saved_eval,
        "full_train_checkpoint": str(latest_ckpt),
        "stage3_lora_adapter": str(adapter_dir),
    }
    if not plateau.passed:
        fleurs_rows = load_manifest_jsonl(fleurs_manifest)
        top_errors = diagnose_top_errors(
            fleurs_rows,
            fleurs_eval.predictions_by_id,
            normalizer_version="ur_v1",
            top_k=30,
        )
        diag_path = out_dir / "stage3_top30_errors.json"
        _atomic_write_text(
            diag_path,
            json.dumps([err.__dict__ for err in top_errors], ensure_ascii=False, indent=2) + "\n",
        )
        artifacts["plateau_diagnostic"] = str(diag_path)

    status: StageStatus = "passed" if plateau.passed else "halted_clean_red"
    return StageResult(
        stage="STAGE_3_FULL_TRAIN",
        status=status,
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        gate_passed=plateau.passed,
        metrics={
            "global_step": train_metrics.global_step,
            "final_loss": train_metrics.final_loss,
            "baseline_fleurs_wer": baseline_fleurs_wer,
            "tuned_fleurs_wer": fleurs_eval.report.wer,
            "relative_wer_gain": plateau.relative_gain,
            "peak_vram_gb": train_metrics.peak_vram_gb,
            "audio_min_per_gpu_min": train_metrics.audio_min_per_gpu_min,
        },
        artifacts=artifacts,
        diagnosis=plateau.reason,
    )


def run_merge_eval_stage(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    heartbeat_path: Path,
    baseline_metrics_path: Path,
    checkpoint_dir: Path,
) -> StageResult:
    """STAGE_4_MERGE_AND_RETENTION: Evaluate full FT + English retention + Pareto merge sweep."""
    started_at = datetime.now(UTC).isoformat()
    baseline = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    base_en_wer = float(baseline["librispeech_test_clean"]["wer"])

    device, dtype = default_device_and_dtype()
    cfg = TrainConfig()
    base_model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    model = apply_lora_and_freeze_audio(base_model, cfg)

    adapter_weights_path = checkpoint_dir / ADAPTER_WEIGHTS_FILENAME
    if not adapter_weights_path.is_file():
        raise FileNotFoundError(
            f"Missing Stage 3 LoRA adapter weights at {adapter_weights_path}; "
            "ensure stage3-checkpoint.tgz was uploaded and extracted."
        )
    tuned_adapter: dict[str, torch.Tensor] = torch.load(
        adapter_weights_path, map_location="cpu", weights_only=True
    )
    load_adapter_weights_strict(model, tuned_adapter)

    manifests_dir = artifacts_dir / "manifests"
    fleurs_manifest = manifests_dir / "fleurs_ur_pk_test.jsonl"
    en_manifest = manifests_dir / "librispeech_test_clean.jsonl"
    cv_dev_manifest = manifests_dir / "cv_ur_dev.jsonl"
    cv_test_manifest = manifests_dir / "cv_ur_test.jsonl"

    eval_bs, _ = _resolve_verified_eval_batch_size(
        model=model,
        processor=processor,
        parity_manifest=fleurs_manifest,
        repo_root=repo_root,
        device=device,
        out_dir=out_dir,
        requested_batch_size=8,
    )

    ft_fleurs = load_verified_eval_output(
        out_dir=out_dir,
        prefix="final_fleurs_ur_pk_test",
        manifest_path=fleurs_manifest,
        decoding_config=URDU_DECODING,
        normalizer_version="ur_v1",
    )
    if ft_fleurs is not None:
        logger.info(
            "Reusing verified on-disk Stage 4 eval for fleurs_ur_pk_test (wer=%.4f)",
            ft_fleurs.report.wer,
        )
    else:
        ft_fleurs = evaluate_manifest_with_model(
            model=model,
            processor=processor,
            manifest_path=fleurs_manifest,
            repo_root=repo_root,
            decoding_config=URDU_DECODING,
            normalizer_version="ur_v1",
            device=device,
            eval_batch_size=eval_bs,
            heartbeat_path=heartbeat_path,
        )

    ft_en = load_verified_eval_output(
        out_dir=out_dir,
        prefix="final_librispeech_test_clean",
        manifest_path=en_manifest,
        decoding_config=ENGLISH_DECODING,
        normalizer_version="en_v1",
    )
    if ft_en is not None:
        logger.info(
            "Reusing verified on-disk Stage 4 eval for librispeech_test_clean (wer=%.4f)",
            ft_en.report.wer,
        )
    else:
        ft_en = evaluate_manifest_with_model(
            model=model,
            processor=processor,
            manifest_path=en_manifest,
            repo_root=repo_root,
            decoding_config=ENGLISH_DECODING,
            normalizer_version="en_v1",
            device=device,
            eval_batch_size=eval_bs,
            heartbeat_path=heartbeat_path,
        )

    eval_cache: dict[str, dict[str, ManifestEvalOutput]] = {
        str(adapter_weights_path): {
            "fleurs_ur_pk_test": ft_fleurs,
            "librispeech_test_clean": ft_en,
        }
    }

    candidates: list[MergeCandidate] = []
    if (ft_en.report.wer - base_en_wer) * 100.0 > 1.0:
        for alpha in MERGE_SWEEP_ALPHAS:
            merged_adapter = scale_lora_adapter_state(tuned_adapter, alpha=alpha)
            load_adapter_weights_strict(model, merged_adapter)
            m_fleurs = evaluate_manifest_with_model(
                model=model,
                processor=processor,
                manifest_path=fleurs_manifest,
                repo_root=repo_root,
                decoding_config=URDU_DECODING,
                normalizer_version="ur_v1",
                device=device,
                eval_batch_size=eval_bs,
                heartbeat_path=heartbeat_path,
            )
            m_en = evaluate_manifest_with_model(
                model=model,
                processor=processor,
                manifest_path=en_manifest,
                repo_root=repo_root,
                decoding_config=ENGLISH_DECODING,
                normalizer_version="en_v1",
                device=device,
                eval_batch_size=eval_bs,
                heartbeat_path=heartbeat_path,
            )
            merged_ckpt = out_dir / f"merged_adapter_alpha_{round(alpha * 100):03d}.pt"
            merged_ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save(merged_adapter, merged_ckpt)
            eval_cache[str(merged_ckpt)] = {
                "fleurs_ur_pk_test": m_fleurs,
                "librispeech_test_clean": m_en,
            }
            candidates.append(
                MergeCandidate(
                    alpha=alpha,
                    target_wer=m_fleurs.report.wer,
                    english_wer=m_en.report.wer,
                    checkpoint_path=str(merged_ckpt),
                )
            )

    decision = select_pareto_merge(
        base_english_wer=base_en_wer,
        ft_target_wer=ft_fleurs.report.wer,
        ft_english_wer=ft_en.report.wer,
        ft_checkpoint=str(adapter_weights_path),
        candidates=candidates,
    )

    # Load selected adapter and save full final eval suite for Stage 5 REPORT.md,
    # reusing already-computed FLEURS & LibriSpeech outputs for the selected checkpoint.
    selected_state: dict[str, torch.Tensor] = torch.load(
        decision.selected_checkpoint, map_location="cpu", weights_only=True
    )
    load_adapter_weights_strict(model, selected_state)

    selected_cache = eval_cache.get(decision.selected_checkpoint, {})
    final_reports: dict[str, EvalReport] = {}
    artifacts: dict[str, str] = {"selected_checkpoint": decision.selected_checkpoint}
    final_eval_specs: list[tuple[str, Path, DecodingConfig, Literal["ur_v1", "en_v1"]]] = [
        ("fleurs_ur_pk_test", fleurs_manifest, URDU_DECODING, "ur_v1"),
        ("librispeech_test_clean", en_manifest, ENGLISH_DECODING, "en_v1"),
        ("cv_ur_dev", cv_dev_manifest, URDU_DECODING, "ur_v1"),
        ("cv_ur_test", cv_test_manifest, URDU_DECODING, "ur_v1"),
    ]
    for key, m_path, dec, nver in final_eval_specs:
        cached = selected_cache.get(key)
        if cached is not None:
            logger.info("Reusing cached Stage 4 eval for %s (wer=%.4f)", key, cached.report.wer)
            res = cached
        else:
            disk_cached = (
                load_verified_eval_output(
                    out_dir=out_dir,
                    prefix=f"final_{key}",
                    manifest_path=m_path,
                    decoding_config=dec,
                    normalizer_version=nver,
                )
                if not decision.merge_triggered
                else None
            )
            if disk_cached is not None:
                logger.info(
                    "Reusing verified on-disk Stage 4 eval for %s (wer=%.4f)",
                    key,
                    disk_cached.report.wer,
                )
                res = disk_cached
            else:
                res = evaluate_manifest_with_model(
                    model=model,
                    processor=processor,
                    manifest_path=m_path,
                    repo_root=repo_root,
                    decoding_config=dec,
                    normalizer_version=nver,
                    device=device,
                    eval_batch_size=eval_bs,
                    heartbeat_path=heartbeat_path,
                )
        artifacts.update(save_eval_outputs(res, out_dir, prefix=f"final_{key}"))
        final_reports[key] = res.report

    decision_path = out_dir / "merge_decision.json"
    _atomic_write_text(decision_path, decision.model_dump_json(indent=2) + "\n")
    artifacts["merge_decision"] = str(decision_path)

    final_metrics_path = out_dir / "final_metrics.json"
    _atomic_write_text(
        final_metrics_path,
        json.dumps({k: v.model_dump(mode="json") for k, v in final_reports.items()}, indent=2)
        + "\n",
    )
    artifacts["final_metrics"] = str(final_metrics_path)

    return StageResult(
        stage="STAGE_4_MERGE_AND_RETENTION",
        status="passed",
        started_at=started_at,
        finished_at=datetime.now(UTC).isoformat(),
        gate_passed=True,
        metrics={
            "selected_alpha": decision.selected_alpha,
            "merge_triggered": decision.merge_triggered,
            "english_degradation_pp": decision.english_degradation_pp,
            "satisfies_retention_gate": decision.satisfies_retention_gate,
            "final_fleurs_wer": final_reports["fleurs_ur_pk_test"].wer,
            "final_en_wer": final_reports["librispeech_test_clean"].wer,
        },
        artifacts=artifacts,
        diagnosis=decision.reason,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute a remote GPU stage (baseline/smoke/train/merge_eval) on Barge."
    )
    parser.add_argument(
        "--stage",
        choices=("baseline", "smoke", "train", "merge_eval"),
        required=True,
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/urdu"))
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--heartbeat-path", type=Path, default=Path("out/heartbeat.json"))
    parser.add_argument(
        "--baseline-metrics",
        type=Path,
        default=Path("artifacts/urdu/baseline_metrics.json"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("artifacts/urdu") / STAGE3_ADAPTER_DIRNAME,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    repo_root = Path.cwd().resolve()
    artifacts_dir = (
        args.artifacts_dir if args.artifacts_dir.is_absolute() else (repo_root / args.artifacts_dir)
    )
    out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)
    heartbeat_path = (
        args.heartbeat_path
        if args.heartbeat_path.is_absolute()
        else (repo_root / args.heartbeat_path)
    )

    # Anti-cheat invariant: verify immutable eval_lock.json before touching any model or dataset.
    verify_eval_lock(repo_root=repo_root, lock_path=artifacts_dir / "eval_lock.json")

    stage: RemoteStageKey = args.stage
    required_manifests = [
        artifacts_dir / "manifests" / name for name in STAGE_REQUIRED_MANIFESTS[stage]
    ]
    hydrated = materialize_missing_audio_for_manifests(required_manifests, repo_root=repo_root)
    if hydrated > 0:
        logger.info("Hydrated %d verified 16 kHz WAV clip(s) on remote box.", hydrated)

    if stage == "baseline":
        result = run_baseline_stage(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            heartbeat_path=heartbeat_path,
        )
    elif stage == "smoke":
        result = run_smoke_stage(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            heartbeat_path=heartbeat_path,
            baseline_metrics_path=args.baseline_metrics,
        )
    elif stage == "train":
        result = run_full_train_stage(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            heartbeat_path=heartbeat_path,
            baseline_metrics_path=args.baseline_metrics,
        )
    else:
        ckpt_dir = (
            args.checkpoint_dir
            if args.checkpoint_dir.is_absolute()
            else (repo_root / args.checkpoint_dir)
        )
        result = run_merge_eval_stage(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            heartbeat_path=heartbeat_path,
            baseline_metrics_path=args.baseline_metrics,
            checkpoint_dir=ckpt_dir,
        )

    _write_stage_result(out_dir, result)
    print(result.model_dump_json(indent=2))
    return 0 if result.gate_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ADAPTER_META_FILENAME",
    "ADAPTER_WEIGHTS_FILENAME",
    "REMOTE_STAGE_TO_DAG",
    "STAGE3_ADAPTER_DIRNAME",
    "STAGE_REQUIRED_MANIFESTS",
    "RemoteStageKey",
    "build_arg_parser",
    "load_adapter_weights_strict",
    "main",
    "run_baseline_stage",
    "run_full_train_stage",
    "run_merge_eval_stage",
    "run_smoke_stage",
    "save_lora_adapter_atomic",
    "scale_lora_adapter_state",
]

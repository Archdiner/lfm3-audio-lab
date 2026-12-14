"""Track 2A remote stage runner for Mixat Arabic-English CS sanity check and 2-way ablation."""

from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from lfm3_lab.data.audio import decode_and_validate_audio, sha256_file
from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.data.prepare_mixat import materialize_missing_mixat_audio
from lfm3_lab.data.prepare_urdu import materialize_missing_audio_for_manifests
from lfm3_lab.data.qa import load_manifest_jsonl, write_manifest_jsonl
from lfm3_lab.eval.comparators import (
    ARABIC_DECODING,
    _load_fleurs_ar_eg_items,
    _score_arabic_predictions,
)
from lfm3_lab.eval.metrics import evaluate_asr, evaluate_code_switching, is_code_switched_text
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    build_optimizer_param_groups,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
    transcribe_audio_greedy,
)
from lfm3_lab.ops.eval_lock import verify_eval_lock
from lfm3_lab.schemas import DecodingConfig, ManifestRow, TrainConfig
from lfm3_lab.train.collator import LFM3AudioTextSFTCollator, SFTExample
from lfm3_lab.train.trainer import DeterministicLazyBatchStream, PreparedBatch, SFTTrainer

logger = logging.getLogger(__name__)

MIXAT_SYSTEM_PROMPT = "Perform ASR."
MIXAT_DECODING = DecodingConfig(
    prompt=MIXAT_SYSTEM_PROMPT,
    max_new_tokens=256,
    do_sample=False,
    temperature=0.0,
    num_beams=1,
)
TRAINABLE_WEIGHTS_FILENAME = "trainable_weights.pt"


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


def _select_sample_outputs(
    rows: Sequence[ManifestRow],
    preds: dict[str, str],
    *,
    n_samples: int = 10,
) -> list[dict[str, str]]:
    """Select up to n_samples outputs prioritizing CS utterances (up to 7 CS + 3 mono)."""
    cs_rows = [r for r in rows if is_code_switched_text(normalize_text(r.raw_text, "ar_en_cs_v1"))]
    mono_rows = [
        r for r in rows if not is_code_switched_text(normalize_text(r.raw_text, "ar_en_cs_v1"))
    ]
    n_cs = min(len(cs_rows), 7)
    n_mono = min(len(mono_rows), n_samples - n_cs)
    chosen = [*cs_rows[:n_cs], *mono_rows[:n_mono]]
    if len(chosen) < n_samples:
        remaining = [r for r in rows if r.id not in {c.id for c in chosen}]
        chosen.extend(remaining[: n_samples - len(chosen)])

    samples: list[dict[str, str]] = []
    for row in chosen[:n_samples]:
        hyp_raw = preds[row.id]
        samples.append(
            {
                "id": row.id,
                "language": row.language,
                "duration_s": f"{row.duration_s:.2f}",
                "raw_ref": row.raw_text,
                "norm_ref": normalize_text(row.raw_text, "ar_en_cs_v1"),
                "raw_hyp": hyp_raw,
                "norm_hyp": normalize_text(hyp_raw, "ar_en_cs_v1"),
            }
        )
    return samples


def _write_eval_heartbeat(
    heartbeat_path: Path,
    *,
    step: int,
    audio_s: float,
    elapsed_s: float,
) -> None:
    vram_gb = (
        float(torch.cuda.max_memory_allocated()) / float(1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    payload = {
        "step": step,
        "loss": 0.0,
        "vram_gb": vram_gb,
        "audio_min_per_gpu_min": (audio_s / 60.0) / max(elapsed_s / 60.0, 1e-6),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    _atomic_write_text(heartbeat_path, json.dumps(payload, indent=2) + "\n")


def run_mixat_sanity_eval(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    max_clips: int = 50,
    output_prefix: str = "sanity_50",
) -> dict[str, Any]:
    """Run greedy bs=1 base LFM3-Audio-2B eval on first N clips (or all if <=0) of Mixat Part 2."""
    lock = verify_eval_lock(repo_root=repo_root, lock_path=artifacts_dir / "eval_lock.json")
    manifest_path = artifacts_dir / "manifests" / "mixat_p2_test.jsonl"
    all_rows = load_manifest_jsonl(manifest_path)
    rows = all_rows[:max_clips] if max_clips > 0 else all_rows
    if not rows:
        raise ValueError("Mixat Part 2 manifest is empty")

    materialize_missing_mixat_audio(rows, repo_root=repo_root)

    device, dtype = default_device_and_dtype()
    model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=True)
    heartbeat_path = out_dir / "heartbeat.json"
    preds: dict[str, str] = {}
    t0 = time.monotonic()
    last_hb = 0.0
    total_audio_s = 0.0
    for idx, row in enumerate(rows, start=1):
        audio_path = Path(row.audio_path)
        if not audio_path.is_absolute():
            audio_path = repo_root / audio_path
        decoded = decode_and_validate_audio(audio_path)
        total_audio_s += decoded.duration_s
        preds[row.id] = transcribe_audio_greedy(
            model,
            processor,
            decoded.samples,
            decoding_config=MIXAT_DECODING,
            device=device,
            sample_rate=decoded.sample_rate,
        )
        now = time.monotonic()
        if idx == 1 or idx % 50 == 0 or idx == len(rows):
            rate = float(idx) / max(now - t0, 1e-6)
            logger.info(
                "Mixat %s eval progress: %d/%d (%.2f utt/s, bs=1)",
                output_prefix,
                idx,
                len(rows),
                rate,
            )
        if idx == 1 or idx == len(rows) or (now - last_hb) >= 60.0:
            _write_eval_heartbeat(
                heartbeat_path, step=idx, audio_s=total_audio_s, elapsed_s=now - t0
            )
            last_hb = now

    report, dual_scores = evaluate_asr(
        rows,
        preds,
        manifest_sha256=sha256_file(manifest_path),
        normalizer_version="ar_en_cs_v1",
        decoding_config=MIXAT_DECODING,
        ci_grouping="utterance",
    )
    cs_metrics = evaluate_code_switching(
        rows,
        preds,
        normalizer_version="ar_en_cs_v1",
        ci_grouping="utterance",
    )
    samples = _select_sample_outputs(rows, preds, n_samples=10)

    summary: dict[str, Any] = {
        "stage": output_prefix,
        "timestamp": datetime.now(UTC).isoformat(),
        "eval_lock_normalizer_sha256": lock.normalizer_sha256,
        "eval_lock_metrics_sha256": lock.metrics_sha256,
        "clips_evaluated": len(rows),
        "total_manifest_clips": len(all_rows),
        "ci_note": (
            "Mixat Part 2 (ThinkWithHessa) is a single female speaker; "
            "95% bootstrap CIs are computed at the utterance level."
        ),
        "report": report.model_dump(mode="json"),
        "dual_scores": asdict(dual_scores),
        "code_switching": asdict(cs_metrics),
        "samples_10": samples,
    }
    _atomic_write_text(
        out_dir / f"{output_prefix}_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(
        out_dir / f"{output_prefix}_samples_10.json",
        json.dumps(samples, ensure_ascii=False, indent=2) + "\n",
    )
    pred_lines = [
        json.dumps({"id": k, "prediction": v}, ensure_ascii=False) for k, v in sorted(preds.items())
    ]
    _atomic_write_text(out_dir / f"{output_prefix}_predictions.jsonl", "\n".join(pred_lines) + "\n")
    return summary


def save_trainable_weights_atomic(
    model: torch.nn.Module,
    out_dir: Path,
    *,
    arm_name: str,
    step: int,
    loss: float,
    config: TrainConfig,
) -> Path:
    """Atomically save ALL trainable tensors (LM LoRA + optionally unfrozen audio_projector)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trainable = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not trainable:
        raise RuntimeError("No trainable parameters found when saving Track 2A checkpoint")
    weights_path = out_dir / TRAINABLE_WEIGHTS_FILENAME
    tmp_path = out_dir / f".{TRAINABLE_WEIGHTS_FILENAME}.tmp"
    torch.save(trainable, tmp_path)
    os.replace(tmp_path, weights_path)

    meta = {
        "arm_name": arm_name,
        "step": step,
        "loss": loss,
        "tensor_count": len(trainable),
        "param_count": sum(int(t.numel()) for t in trainable.values()),
        "unfreeze_projector": config.unfreeze_projector,
        "lr": config.lr,
        "projector_lr": config.projector_lr if config.unfreeze_projector else None,
        "lora_r": config.lora_r,
        "lora_alpha": config.lora_alpha,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
    }
    _atomic_write_text(out_dir / "checkpoint_meta.json", json.dumps(meta, indent=2) + "\n")
    return weights_path


def run_mixat_ablation_arm(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    out_dir: Path,
    arm_name: str,
    unfreeze_projector: bool,
    epochs: int = 2,
) -> dict[str, Any]:
    """Train Arm A (frozen projector) or Arm B (unfrozen projector, differential lr=5e-5) & eval."""
    verify_eval_lock(repo_root=repo_root, lock_path=artifacts_dir / "eval_lock.json")
    train_manifest = artifacts_dir / "manifests" / "mixat_p1_train.jsonl"
    test_manifest = artifacts_dir / "manifests" / "mixat_p2_test.jsonl"
    train_rows = load_manifest_jsonl(train_manifest)
    test_rows = load_manifest_jsonl(test_manifest)

    materialize_missing_mixat_audio([*train_rows, *test_rows], repo_root=repo_root)

    cfg = TrainConfig(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        freeze_audio_encoder=True,
        freeze_audio_codec=True,
        unfreeze_projector=unfreeze_projector,
        lr=2e-4,
        projector_lr=5e-5,
        micro_batch_size=2,
        grad_accum=8,
        max_duration_s=20.0,
        seed=42,
        save_steps=100,
    )

    device, dtype = default_device_and_dtype()
    base_model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    model = apply_lora_and_freeze_audio(base_model, cfg)
    param_groups = build_optimizer_param_groups(model, cfg)
    param_group_stats: dict[str, dict[str, float | int]] = {}
    for grp in param_groups:
        gname = str(grp["group_name"])
        gparams = list(grp["params"])
        param_group_stats[gname] = {
            "tensors": len(gparams),
            "params": sum(int(p.numel()) for p in gparams),
            "lr": float(grp["lr"]),
        }
        logger.info(
            "Arm %s optimizer group %s: tensors=%d, params=%d, lr=%g",
            arm_name,
            gname,
            param_group_stats[gname]["tensors"],
            param_group_stats[gname]["params"],
            param_group_stats[gname]["lr"],
        )
    optimizer = torch.optim.AdamW(param_groups)
    collator = LFM3AudioTextSFTCollator(processor)

    def _collate_chunk(chunk: Sequence[ManifestRow]) -> PreparedBatch:
        examples: list[SFTExample] = []
        total_dur = 0.0
        for row in chunk:
            ap = Path(row.audio_path)
            if not ap.is_absolute():
                ap = repo_root / ap
            dec = decode_and_validate_audio(ap, max_duration_s=cfg.max_duration_s)
            total_dur += dec.duration_s
            examples.append(
                SFTExample(
                    id=row.id,
                    audio=dec.samples,
                    sample_rate=dec.sample_rate,
                    duration_s=dec.duration_s,
                    gold_text=row.canonical_text,
                    task="ar_en_cs_asr",
                )
            )
        collated = collator(examples)
        return PreparedBatch(
            tensors={k: v.to(device) for k, v in collated.items()},
            audio_duration_s=total_dur,
        )

    stream = DeterministicLazyBatchStream(
        train_rows,
        micro_batch_size=cfg.micro_batch_size,
        seed=cfg.seed,
        shuffle=True,
        batch_builder=_collate_chunk,
    )
    steps_per_epoch = max(1, len(train_rows) // cfg.effective_batch_size)
    max_steps = steps_per_epoch * epochs

    ckpt_root = out_dir / "checkpoints"
    trainer = SFTTrainer(
        config=cfg,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        output_dir=ckpt_root,
        heartbeat_path=out_dir / "heartbeat.json",
    )
    train_res = trainer.train(stream, max_steps=max_steps, resume=True)
    save_trainable_weights_atomic(
        model,
        out_dir / f"{arm_name}_weights",
        arm_name=arm_name,
        step=train_res.global_step,
        loss=train_res.final_loss,
        config=cfg,
    )

    model.eval()
    eval_hb_path = out_dir / "heartbeat.json"
    preds: dict[str, str] = {}
    t0 = time.monotonic()
    last_hb = 0.0
    total_audio_s = 0.0
    for idx, row in enumerate(test_rows, start=1):
        ap = Path(row.audio_path)
        if not ap.is_absolute():
            ap = repo_root / ap
        dec = decode_and_validate_audio(ap)
        total_audio_s += dec.duration_s
        preds[row.id] = transcribe_audio_greedy(
            model,
            processor,
            dec.samples,
            decoding_config=MIXAT_DECODING,
            device=device,
            sample_rate=dec.sample_rate,
        )
        now = time.monotonic()
        if idx == 1 or idx % 50 == 0 or idx == len(test_rows):
            rate = float(idx) / max(now - t0, 1e-6)
            logger.info(
                "%s eval progress: %d/%d (%.2f utt/s, bs=1)",
                arm_name,
                idx,
                len(test_rows),
                rate,
            )
        if idx == 1 or idx == len(test_rows) or (now - last_hb) >= 60.0:
            _write_eval_heartbeat(eval_hb_path, step=idx, audio_s=total_audio_s, elapsed_s=now - t0)
            last_hb = now

    report, dual_scores = evaluate_asr(
        test_rows,
        preds,
        manifest_sha256=sha256_file(test_manifest),
        normalizer_version="ar_en_cs_v1",
        decoding_config=MIXAT_DECODING,
        ci_grouping="utterance",
    )
    cs_metrics = evaluate_code_switching(
        test_rows,
        preds,
        normalizer_version="ar_en_cs_v1",
        ci_grouping="utterance",
    )
    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "unfreeze_projector": unfreeze_projector,
        "param_groups": param_group_stats,
        "global_step": train_res.global_step,
        "final_loss": train_res.final_loss,
        "peak_vram_gb": train_res.peak_vram_gb,
        "audio_min_per_gpu_min": train_res.audio_min_per_gpu_min,
        "report": report.model_dump(mode="json"),
        "dual_scores": asdict(dual_scores),
        "code_switching": asdict(cs_metrics),
        "samples_10": _select_sample_outputs(test_rows, preds, n_samples=10),
    }
    _atomic_write_text(
        out_dir / f"{arm_name}_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(
        out_dir / f"{arm_name}_predictions.jsonl",
        "\n".join(
            json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
            for k, v in sorted(preds.items())
        )
        + "\n",
    )
    return summary


def run_mixat_retention_eval(
    *,
    repo_root: Path,
    weights_path: Path,
    arm_name: str,
    unfreeze_projector: bool,
    librispeech_manifest: Path,
    librispeech_canary_n: int,
    cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Evaluate a Track 2A arm on FLEURS ar_eg (416 utt) + LibriSpeech test-clean canary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        freeze_audio_encoder=True,
        freeze_audio_codec=True,
        unfreeze_projector=unfreeze_projector,
        lr=2e-4,
        projector_lr=5e-5,
    )
    device, dtype = default_device_and_dtype()
    base_model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    model = apply_lora_and_freeze_audio(base_model, cfg)

    saved_state: dict[str, torch.Tensor] = torch.load(
        weights_path, map_location="cpu", weights_only=True
    )
    model_keys = set(model.state_dict().keys())
    unknown = sorted(set(saved_state.keys()) - model_keys)
    if unknown:
        raise RuntimeError(f"Unexpected keys in {weights_path}: {unknown[:5]}")
    expected_trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    missing = sorted(expected_trainable - set(saved_state.keys()))
    if missing:
        raise RuntimeError(f"Missing trainable keys in {weights_path}: {missing[:5]}")
    model.load_state_dict(saved_state, strict=False)
    model.eval()

    # 1. FLEURS ar_eg (416 utt, ar_v1, "Perform ASR in Arabic.")
    ar_items = _load_fleurs_ar_eg_items(cache_dir)
    ar_preds: dict[str, str] = {}
    t0 = time.monotonic()
    for idx, it in enumerate(ar_items, start=1):
        dec = decode_and_validate_audio(Path(str(it["audio_path"])))
        ar_preds[str(it["id"])] = transcribe_audio_greedy(
            model,
            processor,
            dec.samples,
            decoding_config=ARABIC_DECODING,
            device=device,
            sample_rate=dec.sample_rate,
        )
        if idx == 1 or idx % 50 == 0 or idx == len(ar_items):
            rate = float(idx) / max(time.monotonic() - t0, 1e-6)
            logger.info(
                "%s FLEURS ar_eg progress: %d/%d (%.2f utt/s)", arm_name, idx, len(ar_items), rate
            )
    ar_metrics = _score_arabic_predictions(ar_items, ar_preds)

    # 2. LibriSpeech test-clean canary (first N rows, en_v1, "Perform ASR in English.")
    all_en_rows = load_manifest_jsonl(librispeech_manifest)
    en_rows = all_en_rows[:librispeech_canary_n] if librispeech_canary_n > 0 else all_en_rows
    canary_manifest = out_dir / "_librispeech_canary.jsonl"
    write_manifest_jsonl(en_rows, canary_manifest)
    materialize_missing_audio_for_manifests([canary_manifest], repo_root=repo_root)
    en_decoding = DecodingConfig(
        prompt="Perform ASR in English.",
        max_new_tokens=256,
        do_sample=False,
        temperature=0.0,
        num_beams=1,
    )
    en_preds: dict[str, str] = {}
    t1 = time.monotonic()
    for idx, row in enumerate(en_rows, start=1):
        ap = Path(row.audio_path)
        if not ap.is_absolute():
            ap = repo_root / ap
        dec = decode_and_validate_audio(ap)
        en_preds[row.id] = transcribe_audio_greedy(
            model,
            processor,
            dec.samples,
            decoding_config=en_decoding,
            device=device,
            sample_rate=dec.sample_rate,
        )
        if idx == 1 or idx % 50 == 0 or idx == len(en_rows):
            rate = float(idx) / max(time.monotonic() - t1, 1e-6)
            logger.info(
                "%s LibriSpeech canary progress: %d/%d (%.2f utt/s)",
                arm_name,
                idx,
                len(en_rows),
                rate,
            )
    canary_manifest.unlink(missing_ok=True)

    en_report, en_dual = evaluate_asr(
        en_rows,
        en_preds,
        manifest_sha256=sha256_file(librispeech_manifest),
        normalizer_version="en_v1",
        decoding_config=en_decoding,
        ci_grouping="speaker",
    )

    summary: dict[str, Any] = {
        "arm_name": arm_name,
        "unfreeze_projector": unfreeze_projector,
        "loaded_tensor_count": len(saved_state),
        "fleurs_ar_eg": ar_metrics,
        "librispeech_canary": {
            "canary_n": len(en_rows),
            "report": en_report.model_dump(mode="json"),
            "dual_scores": asdict(en_dual),
        },
    }
    _atomic_write_text(
        out_dir / f"{arm_name}_retention_summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(
        out_dir / f"{arm_name}_fleurs_ar_eg_predictions.jsonl",
        "\n".join(
            json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
            for k, v in sorted(ar_preds.items())
        )
        + "\n",
    )
    _atomic_write_text(
        out_dir / f"{arm_name}_librispeech_canary_predictions.jsonl",
        "\n".join(
            json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
            for k, v in sorted(en_preds.items())
        )
        + "\n",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Track 2A Mixat sanity check & ablation runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_san = sub.add_parser("sanity", help="Run N-clip base LFM3-Audio-2B sanity eval on Mixat P2.")
    p_san.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/mixat"))
    p_san.add_argument("--out-dir", type=Path, default=Path("out"))
    p_san.add_argument("--max-clips", type=int, default=50)
    p_san.add_argument("--output-prefix", type=str, default="sanity_50")

    p_arm = sub.add_parser("train-arm", help="Run Arm A or Arm B training + full Mixat P2 eval.")
    p_arm.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/mixat"))
    p_arm.add_argument("--out-dir", type=Path, default=Path("out"))
    p_arm.add_argument("--arm-name", type=str, required=True)
    p_arm.add_argument("--unfreeze-projector", action="store_true")
    p_arm.add_argument("--epochs", type=int, default=2)

    p_ret = sub.add_parser(
        "retention", help="Evaluate a trained Mixat arm on FLEURS ar_eg + LibriSpeech canary."
    )
    p_ret.add_argument("--weights", type=Path, required=True)
    p_ret.add_argument("--arm-name", type=str, required=True)
    p_ret.add_argument("--unfreeze-projector", action="store_true")
    p_ret.add_argument(
        "--librispeech-manifest",
        type=Path,
        default=Path("artifacts/urdu/manifests/librispeech_test_clean.jsonl"),
    )
    p_ret.add_argument("--librispeech-canary-n", type=int, default=500)
    p_ret.add_argument("--cache-dir", type=Path, default=Path("/w/.cache/fleurs_ar_eg"))
    p_ret.add_argument("--out-dir", type=Path, default=Path("out"))

    args = parser.parse_args(list(argv) if argv is not None else None)
    repo_root = Path.cwd().resolve()
    out_dir = args.out_dir if args.out_dir.is_absolute() else (repo_root / args.out_dir)

    if args.cmd == "sanity":
        artifacts_dir = (
            args.artifacts_dir
            if args.artifacts_dir.is_absolute()
            else (repo_root / args.artifacts_dir)
        )
        summary = run_mixat_sanity_eval(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            max_clips=args.max_clips,
            output_prefix=args.output_prefix,
        )
        print(json.dumps(summary["code_switching"], indent=2))
        return 0
    if args.cmd == "train-arm":
        artifacts_dir = (
            args.artifacts_dir
            if args.artifacts_dir.is_absolute()
            else (repo_root / args.artifacts_dir)
        )
        summary = run_mixat_ablation_arm(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
            arm_name=args.arm_name,
            unfreeze_projector=bool(args.unfreeze_projector),
            epochs=int(args.epochs),
        )
        print(json.dumps(summary["code_switching"], indent=2))
        return 0
    if args.cmd == "retention":
        w_path = args.weights if args.weights.is_absolute() else (repo_root / args.weights)
        ls_path = (
            args.librispeech_manifest
            if args.librispeech_manifest.is_absolute()
            else (repo_root / args.librispeech_manifest)
        )
        summary = run_mixat_retention_eval(
            repo_root=repo_root,
            weights_path=w_path,
            arm_name=args.arm_name,
            unfreeze_projector=bool(args.unfreeze_projector),
            librispeech_manifest=ls_path,
            librispeech_canary_n=int(args.librispeech_canary_n),
            cache_dir=args.cache_dir,
            out_dir=out_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MIXAT_DECODING",
    "MIXAT_SYSTEM_PROMPT",
    "TRAINABLE_WEIGHTS_FILENAME",
    "run_mixat_ablation_arm",
    "run_mixat_retention_eval",
    "run_mixat_sanity_eval",
    "save_trainable_weights_atomic",
]

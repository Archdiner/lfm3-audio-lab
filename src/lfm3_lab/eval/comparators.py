"""Same-split Whisper comparator and same-script Arabic (FLEURS ar_eg) retention evals."""

from __future__ import annotations

import argparse
import json
import logging
import re
import tarfile
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from jiwer import cer as jiwer_cer
from jiwer import wer as jiwer_wer
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from lfm3_lab.data.audio import decode_and_validate_audio, sha256_file
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.eval.metrics import evaluate_asr, evaluate_code_switching
from lfm3_lab.modeling import (
    apply_lora_and_freeze_audio,
    default_device_and_dtype,
    load_lfm3_model_and_processor,
    transcribe_audio_greedy,
)
from lfm3_lab.schemas import DecodingConfig, EvalReport, TrainConfig

logger = logging.getLogger(__name__)

FLEURS_REPO_ID = "google/fleurs"
ARABIC_DECODING = DecodingConfig(
    prompt="Perform ASR in Arabic.",
    max_new_tokens=256,
    do_sample=False,
    temperature=0.0,
    num_beams=1,
)

_AR_TASHKEEL_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


_AR_CHAR_MAP = str.maketrans(
    {
        "\u0623": "\u0627",  # ALEF WITH HAMZA ABOVE -> ALEF
        "\u0625": "\u0627",  # ALEF WITH HAMZA BELOW -> ALEF
        "\u0622": "\u0627",  # ALEF WITH MADDA ABOVE -> ALEF
        "\u0671": "\u0627",  # ALEF WASLA -> ALEF
        "\u0649": "\u064a",  # ALEF MAKSURA -> YEH
        "\u0629": "\u0647",  # TEH MARBUTA -> HEH
    }
)


def normalize_ar_v1(text: str) -> str:
    """Symmetric Arabic normalizer (ar_v1): NFC, strip tashkeel/tatweel, unify alef/yeh, punct."""
    out = unicodedata.normalize("NFC", text)
    out = _AR_TASHKEEL_RE.sub("", out)
    out = out.translate(_AR_CHAR_MAP)
    out = _PUNCT_RE.sub(" ", out)
    out = _WHITESPACE_RE.sub(" ", out).strip()
    return out


def _paired_bootstrap_ci(
    refs: Sequence[str],
    hyps: Sequence[str],
    speakers: Sequence[str],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    by_spk: dict[str, list[int]] = {}
    for idx, spk in enumerate(speakers):
        by_spk.setdefault(spk, []).append(idx)
    spk_keys = sorted(by_spk.keys())
    if not spk_keys:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    wers: list[float] = []
    for _ in range(n_resamples):
        chosen = rng.choice(len(spk_keys), size=len(spk_keys), replace=True)
        r_sample: list[str] = []
        h_sample: list[str] = []
        for c in chosen:
            for idx in by_spk[spk_keys[int(c)]]:
                r_sample.append(refs[idx])
                h_sample.append(hyps[idx])
        wers.append(float(jiwer_wer(r_sample, h_sample)))
    return float(np.percentile(wers, 2.5)), float(np.percentile(wers, 97.5))


def evaluate_whisper_on_manifest(
    *,
    manifest_path: Path,
    repo_root: Path,
    model_id: str = "openai/whisper-small",
    language: str = "urdu",
    out_dir: Path,
) -> EvalReport:
    """Run zero-shot Whisper on a locked manifest and score with frozen ur_v1 evaluate_asr."""
    rows = load_manifest_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    logger.info("Loading %s on device=%s dtype=%s ...", model_id, device, dtype)
    processor: Any = AutoProcessor.from_pretrained(model_id)  # type: ignore[no-untyped-call]
    model: Any = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    predictions_by_id: dict[str, str] = {}
    for idx, row in enumerate(rows, start=1):
        audio_path = Path(row.audio_path)
        if not audio_path.is_absolute():
            audio_path = repo_root / audio_path
        decoded = decode_and_validate_audio(audio_path)
        inputs = processor(
            decoded.samples,
            sampling_rate=decoded.sample_rate,
            return_tensors="pt",
        )
        input_features = inputs["input_features"].to(device=device, dtype=dtype)
        with torch.inference_mode():
            gen_ids = model.generate(
                input_features,
                language=language,
                task="transcribe",
                do_sample=False,
                num_beams=1,
            )
        text = str(processor.batch_decode(gen_ids, skip_special_tokens=True)[0]).strip()
        predictions_by_id[row.id] = text
        if idx == 1 or idx % 50 == 0 or idx == len(rows):
            logger.info("Whisper %s progress: %d/%d", model_id, idx, len(rows))

    decoding_cfg = DecodingConfig(
        prompt=f"{model_id} (language={language}, task=transcribe)",
        max_new_tokens=256,
        do_sample=False,
        temperature=0.0,
        num_beams=1,
    )
    report, scores = evaluate_asr(
        rows,
        predictions_by_id,
        manifest_sha256=manifest_sha,
        normalizer_version="ur_v1",
        decoding_config=decoding_cfg,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.replace("/", "__")
    (out_dir / f"{slug}_report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"{slug}_summary.json").write_text(
        json.dumps(
            {
                "model_id": model_id,
                "manifest": str(manifest_path),
                "manifest_sha256": manifest_sha,
                "normalizer_version": "ur_v1",
                "utterance_count": report.utterance_count,
                "word_count": report.word_count,
                "norm_wer": report.wer,
                "norm_cer": report.cer,
                "raw_wer": scores.raw_wer,
                "raw_cer": scores.raw_cer,
                "ci_95_low": report.ci_95_low,
                "ci_95_high": report.ci_95_high,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    pred_lines = [
        json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
        for k, v in sorted(predictions_by_id.items())
    ]
    (out_dir / f"{slug}_predictions.jsonl").write_text(
        "\n".join(pred_lines) + "\n", encoding="utf-8"
    )
    return report


def _load_fleurs_ar_eg_items(cache_dir: Path) -> list[dict[str, Any]]:
    tsv_path = Path(
        hf_hub_download(
            repo_id=FLEURS_REPO_ID,
            filename="data/ar_eg/test.tsv",
            repo_type="dataset",
        )
    )
    tar_path = Path(
        hf_hub_download(
            repo_id=FLEURS_REPO_ID,
            filename="data/ar_eg/audio/test.tar.gz",
            repo_type="dataset",
        )
    )
    audio_dir = cache_dir / "fleurs_ar_eg_test_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    needed: dict[str, tuple[str, str]] = {}
    with tsv_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            spk_id, fname, raw_text = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if fname and raw_text:
                needed[fname] = (spk_id, raw_text)

    extracted: dict[str, Path] = {}
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive.getmembers():
            if not member.isfile():
                continue
            base = Path(member.name).name
            if base not in needed:
                continue
            dest = audio_dir / base
            if not dest.is_file():
                fobj = archive.extractfile(member)
                if fobj is None:
                    continue
                dest.write_bytes(fobj.read())
            extracted[base] = dest

    items: list[dict[str, Any]] = []
    for fname in sorted(extracted.keys()):
        spk_id, raw_text = needed[fname]
        audio_path = extracted[fname]
        try:
            decoded = decode_and_validate_audio(audio_path)
        except Exception:
            continue
        norm_ref = normalize_ar_v1(raw_text)
        if not norm_ref:
            continue
        items.append(
            {
                "id": f"fleurs_ar_eg_test_{Path(fname).stem}",
                "speaker_group": f"fleurs_ar:{spk_id}",
                "audio_path": str(audio_path),
                "duration_s": decoded.duration_s,
                "raw_text": raw_text,
                "canonical_text": norm_ref,
            }
        )
    return items


def _score_arabic_predictions(
    items: Sequence[dict[str, Any]],
    preds: dict[str, str],
) -> dict[str, Any]:
    raw_refs = [str(it["raw_text"]) for it in items]
    raw_hyps = [preds[str(it["id"])] for it in items]
    norm_refs = [str(it["canonical_text"]) for it in items]
    norm_hyps = [normalize_ar_v1(preds[str(it["id"])]) for it in items]
    speakers = [str(it["speaker_group"]) for it in items]

    norm_wer = float(jiwer_wer(norm_refs, norm_hyps))
    norm_cer = float(jiwer_cer(norm_refs, norm_hyps))
    raw_wer = float(jiwer_wer(raw_refs, raw_hyps))
    raw_cer = float(jiwer_cer(raw_refs, raw_hyps))
    ci_low, ci_high = _paired_bootstrap_ci(norm_refs, norm_hyps, speakers)
    word_count = sum(len(r.split()) for r in norm_refs)
    return {
        "normalizer_version": "ar_v1",
        "utterance_count": len(items),
        "word_count": word_count,
        "wer": norm_wer,
        "cer": norm_cer,
        "raw_wer": raw_wer,
        "raw_cer": raw_cer,
        "ci_95_low": ci_low,
        "ci_95_high": ci_high,
    }


def evaluate_fleurs_ar_eg_retention(
    *,
    adapter_weights_path: Path,
    cache_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compare zero-shot LFM3-Audio-2B vs Urdu LoRA adapter on FLEURS ar_eg test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _load_fleurs_ar_eg_items(cache_dir)
    logger.info("Loaded %d valid FLEURS ar_eg test utterances", len(items))

    device, dtype = default_device_and_dtype()
    base_model, processor = load_lfm3_model_and_processor(device=device, dtype=dtype)
    base_model.eval()

    base_preds: dict[str, str] = {}
    for idx, it in enumerate(items, start=1):
        dec = decode_and_validate_audio(Path(str(it["audio_path"])))
        base_preds[str(it["id"])] = transcribe_audio_greedy(
            base_model,
            processor,
            dec.samples,
            decoding_config=ARABIC_DECODING,
            device=device,
            sample_rate=dec.sample_rate,
        )
        if idx == 1 or idx % 50 == 0 or idx == len(items):
            logger.info("Baseline FLEURS ar_eg progress: %d/%d", idx, len(items))

    base_metrics = _score_arabic_predictions(items, base_preds)
    logger.info("Baseline FLEURS ar_eg WER=%.4f CER=%.4f", base_metrics["wer"], base_metrics["cer"])

    cfg = TrainConfig()
    tuned_model = apply_lora_and_freeze_audio(base_model, cfg)
    adapter_state: dict[str, torch.Tensor] = torch.load(
        adapter_weights_path, map_location="cpu", weights_only=True
    )
    model_keys = set(tuned_model.state_dict().keys())
    unknown = sorted(set(adapter_state.keys()) - model_keys)
    if unknown:
        raise RuntimeError(f"Adapter checkpoint has unexpected keys: {unknown[:5]}")
    tuned_model.load_state_dict(adapter_state, strict=False)
    tuned_model.eval()

    tuned_preds: dict[str, str] = {}
    for idx, it in enumerate(items, start=1):
        dec = decode_and_validate_audio(Path(str(it["audio_path"])))
        tuned_preds[str(it["id"])] = transcribe_audio_greedy(
            tuned_model,
            processor,
            dec.samples,
            decoding_config=ARABIC_DECODING,
            device=device,
            sample_rate=dec.sample_rate,
        )
        if idx == 1 or idx % 50 == 0 or idx == len(items):
            logger.info("Tuned FLEURS ar_eg progress: %d/%d", idx, len(items))

    tuned_metrics = _score_arabic_predictions(items, tuned_preds)
    logger.info("Tuned FLEURS ar_eg WER=%.4f CER=%.4f", tuned_metrics["wer"], tuned_metrics["cer"])

    summary = {
        "benchmark": "fleurs_ar_eg_test",
        "decoding_config": ARABIC_DECODING.model_dump(mode="json"),
        "baseline": base_metrics,
        "tuned": tuned_metrics,
        "wer_delta_pp": (tuned_metrics["wer"] - base_metrics["wer"]) * 100.0,
        "cer_delta_pp": (tuned_metrics["cer"] - base_metrics["cer"]) * 100.0,
    }
    (out_dir / "fleurs_ar_eg_retention.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "fleurs_ar_eg_baseline_predictions.jsonl").write_text(
        "\n".join(
            json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
            for k, v in sorted(base_preds.items())
        )
        + "\n",
        encoding="utf-8",
    )
    (out_dir / "fleurs_ar_eg_tuned_predictions.jsonl").write_text(
        "\n".join(
            json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
            for k, v in sorted(tuned_preds.items())
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def evaluate_cohere_transcribe_on_manifest(
    *,
    manifest_path: Path,
    repo_root: Path,
    model_id: str = "CohereLabs/cohere-transcribe-2.0-nano",
    language: str | None = None,
    out_dir: Path,
) -> dict[str, Any]:
    """Run Cohere Transcribe 2 Nano on a locked Mixat manifest and score with frozen ar_en_cs_v1."""
    rows = load_manifest_jsonl(manifest_path)
    manifest_sha = sha256_file(manifest_path)

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    logger.info(
        "Loading %s on device=%s dtype=%s (language=%r) ...", model_id, device, dtype, language
    )
    processor: Any = AutoProcessor.from_pretrained(model_id)  # type: ignore[no-untyped-call]
    model: Any = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    predictions_by_id: dict[str, str] = {}
    for idx, row in enumerate(rows, start=1):
        audio_path = Path(row.audio_path)
        if not audio_path.is_absolute():
            audio_path = repo_root / audio_path
        decoded = decode_and_validate_audio(audio_path)
        inputs = processor.apply_transcription_request(decoded.samples, language=language)
        inputs = inputs.to(device=device, dtype=dtype)
        with torch.inference_mode():
            outputs = model.generate(**inputs)
        decoded_texts = processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        predictions_by_id[row.id] = str(decoded_texts[0]).strip()
        if idx == 1 or idx % 100 == 0 or idx == len(rows):
            logger.info("Cohere %s progress: %d/%d", model_id, idx, len(rows))

    decoding_cfg = DecodingConfig(
        prompt=f"{model_id} (language={language or 'auto'})",
        max_new_tokens=256,
        do_sample=False,
        temperature=0.0,
        num_beams=1,
    )
    report, dual_scores = evaluate_asr(
        rows,
        predictions_by_id,
        manifest_sha256=manifest_sha,
        normalizer_version="ar_en_cs_v1",
        decoding_config=decoding_cfg,
        ci_grouping="utterance",
    )
    cs_metrics = evaluate_code_switching(
        rows,
        predictions_by_id,
        normalizer_version="ar_en_cs_v1",
        ci_grouping="utterance",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.replace("/", "__")
    summary: dict[str, Any] = {
        "model_id": model_id,
        "language": language or "auto",
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "normalizer_version": "ar_en_cs_v1",
        "report": report.model_dump(mode="json"),
        "dual_scores": asdict(dual_scores),
        "code_switching": asdict(cs_metrics),
    }
    (out_dir / f"{slug}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pred_lines = [
        json.dumps({"id": k, "prediction": v}, ensure_ascii=False)
        for k, v in sorted(predictions_by_id.items())
    ]
    (out_dir / f"{slug}_predictions.jsonl").write_text(
        "\n".join(pred_lines) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Run Whisper/Cohere comparators or FLEURS ar_eg retention."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_w = sub.add_parser("whisper", help="Evaluate openai/whisper-small on a locked manifest.")
    p_w.add_argument("--manifest", type=Path, required=True)
    p_w.add_argument("--repo-root", type=Path, default=Path("."))
    p_w.add_argument("--model-id", type=str, default="openai/whisper-small")
    p_w.add_argument("--language", type=str, default="urdu")
    p_w.add_argument("--out-dir", type=Path, required=True)

    p_c = sub.add_parser(
        "cohere-transcribe", help="Evaluate CohereLabs/cohere-transcribe-2.0-nano on Mixat."
    )
    p_c.add_argument("--manifest", type=Path, required=True)
    p_c.add_argument("--repo-root", type=Path, default=Path("."))
    p_c.add_argument("--model-id", type=str, default="CohereLabs/cohere-transcribe-2.0-nano")
    p_c.add_argument("--language", type=str, default=None)
    p_c.add_argument("--out-dir", type=Path, required=True)

    p_ar = sub.add_parser("fleurs-ar-eg", help="Evaluate baseline vs Urdu LoRA on FLEURS ar_eg.")
    p_ar.add_argument("--adapter-weights", type=Path, required=True)
    p_ar.add_argument("--cache-dir", type=Path, default=Path("/tmp/fleurs_ar_eg_cache"))
    p_ar.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.cmd == "whisper":
        rep = evaluate_whisper_on_manifest(
            manifest_path=args.manifest,
            repo_root=args.repo_root,
            model_id=args.model_id,
            language=args.language,
            out_dir=args.out_dir,
        )
        print(rep.model_dump_json(indent=2))
        return 0
    if args.cmd == "cohere-transcribe":
        summary = evaluate_cohere_transcribe_on_manifest(
            manifest_path=args.manifest,
            repo_root=args.repo_root,
            model_id=args.model_id,
            language=args.language,
            out_dir=args.out_dir,
        )
        print(json.dumps(summary["code_switching"], indent=2))
        return 0
    if args.cmd == "fleurs-ar-eg":
        summary = evaluate_fleurs_ar_eg_retention(
            adapter_weights_path=args.adapter_weights,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
        )
        print(json.dumps(summary, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ARABIC_DECODING",
    "_load_fleurs_ar_eg_items",
    "_score_arabic_predictions",
    "evaluate_cohere_transcribe_on_manifest",
    "evaluate_fleurs_ar_eg_retention",
    "evaluate_whisper_on_manifest",
    "normalize_ar_v1",
]

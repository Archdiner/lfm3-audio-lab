"""diag-3a text-side runners: Cohere ASR, then LFM3-1.7B on gold or ASR transcripts.

`asr` transcribes every Part B clip with cohere-transcribe-2.0-nano (language auto).
`text` runs LFM3-1.7B (thinking off, greedy) on either the gold transcript (oracle) or the ASR
transcript (cascade), with the same system prompt, tool catalog and candidate tools as the
native audio run. Outputs are resumable JSON lines keyed by item id.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import librosa
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    AutoTokenizer,
)

from lfm3_lab.data.track3_sources import PART_B_SOURCES
from lfm3_lab.eval.slurp_tools import SYSTEM_PROMPT

TEXT_MODEL = "LiquidAI/LFM3-1.7B"
TEXT_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
ASR_MODEL = "CohereLabs/cohere-transcribe-2.0-nano"
MAX_NEW_TOKENS = 512


def _device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return ("mps" if torch.backends.mps.is_available() else "cpu"), torch.float32


def _manifest(track3: Path, source: str) -> list[dict[str, Any]]:
    path = track3 / "manifests" / f"partb_{source}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line
    }


def run_asr(track3: Path, out_dir: Path, sources: Sequence[str], limit: int) -> None:
    device, dtype = _device()
    processor: Any = AutoProcessor.from_pretrained(ASR_MODEL)  # type: ignore[no-untyped-call]
    model: Any = AutoModelForSpeechSeq2Seq.from_pretrained(ASR_MODEL, dtype=dtype).to(device)
    model.eval()
    for source in sources:
        out = out_dir / f"asr_{source}.jsonl"
        done = _done(out)
        with out.open("a", encoding="utf-8") as handle:
            for item in _manifest(track3, source)[: limit or None]:
                if item["item_id"] in done:
                    continue
                samples, _ = librosa.load(track3 / item["audio_relpath"], sr=16_000)
                inputs = processor.apply_transcription_request(samples, language=None)
                inputs = inputs.to(device=device, dtype=dtype)
                with torch.inference_mode():
                    outputs = model.generate(**inputs)
                text = processor.decode(
                    outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
                )
                record = {"id": item["item_id"], "transcript": str(text[0]).strip()}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()


def run_text(track3: Path, out_dir: Path, sources: Sequence[str], mode: str, limit: int) -> None:
    device, dtype = _device()
    tokenizer: Any = AutoTokenizer.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION)
    model_cls: Any = AutoModelForCausalLM
    model: Any = model_cls.from_pretrained(TEXT_MODEL, revision=TEXT_REVISION, dtype=dtype).to(
        device
    )
    model.eval()
    catalog = json.loads((track3 / "slurp_tool_catalog.json").read_text(encoding="utf-8"))
    for source in sources:
        path = (
            track3 / "audio" / "partb" / "gold_transcripts.jsonl"
            if mode == "oracle"
            else out_dir / f"asr_{source}.jsonl"
        )
        lines = path.read_text(encoding="utf-8").splitlines()
        transcripts = {r["id"]: r["transcript"] for r in map(json.loads, lines)}
        out = out_dir / f"partb_{source}__{mode}.jsonl"
        done = _done(out)
        with out.open("a", encoding="utf-8") as handle:
            for item in _manifest(track3, source)[: limit or None]:
                if item["item_id"] in done:
                    continue
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT + "\n\nList of tools:"},
                    {"role": "user", "content": transcripts[item["item_id"]]},
                ]
                ids = tokenizer.apply_chat_template(
                    messages,
                    tools=[catalog[name] for name in item["candidate_tools"]],
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_tensors="pt",
                    return_dict=True,
                ).to(device)
                start = time.perf_counter()
                with torch.inference_mode():
                    output = model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                tokens = output[0, ids["input_ids"].shape[1] :]
                record = {
                    "id": item["item_id"],
                    "text": tokenizer.decode(tokens, skip_special_tokens=True),
                    "n_tokens": len(tokens),
                    "seconds": time.perf_counter() - start,
                    "truncated": len(tokens) >= MAX_NEW_TOKENS,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("asr", "oracle", "cascade"))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--sources", nargs="*", default=list(PART_B_SOURCES))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="pilot: first N items per source")
    args = parser.parse_args(argv)
    track3 = args.repo_root / "artifacts" / "track3"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step == "asr":
        run_asr(track3, args.out, args.sources, args.limit)
    else:
        run_text(track3, args.out, args.sources, args.step, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

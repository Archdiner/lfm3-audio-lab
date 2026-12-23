# lfm3-audio-lab

Controlled adaptation and diagnostic study of [`LiquidAI/LFM3-Audio-2B`](https://huggingface.co/LiquidAI/LFM3-Audio-2B) (`58b8831d`) across Urdu ASR, Gulf Arabic–English code-switching, and native speech-to-action (S2A) tool calling in English, Saudi Arabic, and Tunisian Arabic–English code-switching. Every metric is locked before GPU execution via `eval_lock.json`, evaluated without an LLM judge, and verified with speaker-grouped paired bootstrap confidence intervals (`n=1,000`, `seed=42`).

**Write-up:** [*Ears, Not Weights: Where a 2B Speech Model Breaks on Arabic, Urdu, and Code-Switched Tool Calling*](https://www.carneasado.com/writing/ears-not-weights/)
**Adapters:** [Hugging Face (`carneasado`)](https://huggingface.co/carneasado) (`urdu-t1-v6` · `mixat-2a-arm-a` · `s2a-3b` · `t4b-enc-lm`)

---

## Hero Results (`d7687f0`)

| Track | Benchmark (Locked Split) | Baseline | Best Native Adapter | Comparator / Control | Key Finding |
| --- | --- | ---: | ---: | ---: | --- |
| **Track 1** (Urdu ASR) | FLEURS `ur_pk` (`n=295`) / CV `ur` test (`n=5,079`) | `93.91%` / `92.90%` WER | **`41.82%`** / **`39.90%`** WER (`urdu-t1-v6`, `15.7M` LM LoRA) | `whisper-small`: `42.86%` WER (`p=0.374`) | `-52.09 pp` OOD Urdu gain; EN `+0.20 pp`; same-script `ar_eg` `+13.04 pp` worse |
| **Track 2A** (Gulf CS ASR) | Mixat Part 2 (`n=1,558`, `801` CS) | `104.47%` WER (`62.42%` collapse) | **`55.37%`** WER / **`22.10%`** collapse (`arm_a`, frozen proj) | `Cohere Transcribe 2 Nano`: `17.27%` WER / `45.94%` collapse | Unfreezing projector (`arm_b`) is null (`-0.55 pp`, `p=0.149`); switching is an LM problem |
| **Track 3A** (Zero-Shot Tool Calling) | AudioFC (`n=400`) + SLURP / `ar-SA` / `SLURP-TN` (`3×300`) | `63.7%` AudioFC; `16.3%` `ar-SA`; `23.3%` `TN` | `arm_a`: `63.2%` AudioFC, `18.0%` `ar-SA`, `23.7%` `TN` | `base_clarify` prompt: `11.7% → 13.3%` clar. | ASR LoRA preserves AudioFC (`-0.5 pp`) but gives `+0` Arabic tool transfer; prompting fails clarification |
| **Track 3B** (Native S2A LoRA) | `ar-SA` (`n=300`) / zero-shot `SLURP-TN` (`n=300`) | `16.3%` / `23.3%` tool acc | **`43.7%`** / **`63.3%`** tool acc (`s2a`, `15.7M` LM LoRA) | Equal-ontology `cascade_ft`: `73.0%` `ar-SA` / `61.0%` `TN` | Native ties fine-tuned cascade on `SLURP-TN` (`+2.3 pp`, `p=0.510`), trails `-29.3 pp` on `ar-SA` |
| **Track 3B** (`$0` Linear Merge) | AudioFC (`n=400`) + `ar-SA` / `SLURP-TN` | `63.7%` gate (`2.8%` false abs) | **`s2a_a50`** (`α=0.5`): **`65.5%`** gate (`1.4%` false abs) | `s2a` (`α=1.0`): `47.2%` gate (verbatim bleed) | Half-weight merge fixes AudioFC format bleed at `$0` while keeping `41.3%` `ar-SA` / `54.7%` `TN`; `α=0.3` over-merges |
| **Track 4** (B3 / H2 / `T4b`) | `cascade_lfm3` + Encoder+LM LoRA (`19.2M`) | `s2a`: `43.7%` `ar-SA`, `63.51%` `ar_eg` WER | **`t4b`**: `44.3%` `ar-SA` (`p=0.802`), **`59.49%`** `ar_eg` WER | `cascade_lfm3`: `43.3%` `ar-SA` (`-29.7 pp` vs `cascade_ft`) | H1 confirmed (`-29.7 pp` lives in ears); H2 shows `+22.2 pp` (`p<0.001`) intent bypass on `TN`; 43 min enc LoRA improves ASR, not `ar-SA` tools |

*Canonical `SLURP-TN` `s2a` tool accuracy is **`63.3%`** (`190/300`, RTX 4080 stack shared by every equal-ontology control, merge, and `T4b` run; RTX 4000 Ada `c668b67` scored `62.3%`, `187/300`, `+3` bf16 rounding items).*

---

## Verification & Reproduction

Every code contract, type check, import boundary, unit test, and eval lock runs on CPU in seconds:

```bash
# 1. Static analysis, formatting, strict mypy, architecture contracts, and 111 CPU tests
make verify

# 2. Verify Track 3/4 manifests, tool catalog, scorer code, and Part B audio SHA-256 locks
uv run python -m lfm3_lab.ops.track3_prepare --verify
```

### Pinned Integrity Locks

| Track | Eval Lock Path | Report Path |
| --- | --- | --- |
| Track 1 (`urdu-t1-v6`) | `artifacts/urdu/eval_lock.json` | `artifacts/urdu/runs/urdu-t1-v6/REPORT.md` |
| Track 2A (`mixat-2a`) | `artifacts/mixat/eval_lock.json` | `artifacts/mixat/runs/mixat-2a/REPORT.md` |
| Track 3A (`diag-3a`) | `artifacts/track3/eval_lock.json` | `artifacts/track3/runs/diag-3a/REPORT.md` |
| Track 3B / 4 (`s2a-3b`, `t4b`) | `artifacts/track3/eval_lock.json` | `artifacts/track3/runs/s2a-3b/REPORT.md` |

All training and evaluation runs pin `LiquidAI/LFM3-Audio-2B@58b8831d765fdb2e68e67595b0ff638616c7f8ce`, `LiquidAI/LFM3-1.7B@f382538cba9c99c6706a608e91c567c7b530b751`, `Liquid4All/audio-fc@14871d48c967ee2adff5ffff497bb8bb1329aa25`, and `seed=42`.

---

## Compute Cost Summary (Akash / Barge)

Every GPU run executed on Akash Network via [`barge`](https://github.com/Archdiner/runbarge) under explicit hourly and total spend caps. Local M4 Apple Silicon handled dataset preparation, lock verification, `whisper-small` / Cohere Mixat evals, H2 quadrant scoring, and lineage audits (`$0.00`).

| Track | Clean Boxes / Total | Clean Single-Pass (USD) | Retries / Evictions / Debug (USD) | Gross Billed (USD) |
| --- | ---: | ---: | ---: | ---: |
| Track 1 pre-v6 debug (`v1`–`v5`) | 0 / 10 | `$0.0000` | `$1.1301` | `$1.1301` |
| Track 1 — Urdu ASR (`urdu-t1-v6`) | 5 / 9 | `$3.0035` | `$2.0841` | `$5.0876` |
| Track 2A — Gulf CS (`mixat-2a`) | 6 / 6 | `$1.9391` | `$0.0000` | `$1.9391` |
| Track 3A — Zero-Shot Diagnostic (`diag-3a`) | 1 / 1 | `$0.2310` | `$0.0000` | `$0.2310` |
| Track 3B — S2A + Controls + Merges | 3 / 13 | `$0.9414` | `$0.7524` | `$1.6938` |
| Track 3B/4 Finale — B3 + H2 + `T4b` + `a30` | 1 / 1 | `$0.6694` | `$0.0000` | `$0.6694` |
| **Grand Total** | **16 / 40** | **`$6.7844`** | **`$3.9666`** | **`$10.7510`** |

---

## Licensing & Data Provenance

| Component | Upstream Source | License / Policy |
| --- | --- | --- |
| Base models | `LiquidAI/LFM3-Audio-2B`, `LiquidAI/LFM3-1.7B` | **LFM Open License v1.0** |
| Track 1 Urdu ASR data | `fsicoli/common_voice_22_0`, `google/fleurs`, `openslr/librispeech_asr` | **CC0 1.0** / **CC BY 4.0** |
| Track 2A Gulf CS data | `sqrk/mixat-tri` | **CC BY-NC-SA 4.0** (non-commercial research, share-alike) |
| Track 3B Arabic / EN SLU data | `FBK-MT/Speech-MASSIVE`, `marcel-gohsen/slurp`, `NousResearch/hermes-function-calling-v1` | **CC BY-NC-SA 4.0** / **CC BY-NC 4.0** / **Apache 2.0** |
| Track 3A / 3B Out-of-Ontology Eval | `LiquidAI/audio-fc` (`Liquid4All/audio-fc`) | **Apache 2.0** / **LFM Open** |
| Zero-Shot Tunisian CS Eval | `Elyadata/SLURP-TN` | **CC BY-NC-ND 4.0 — Eval-only, strictly NOT redistributed.** Tracked manifests store only row indices, speaker IDs, audio SHA-256 hashes, and candidate tool lists (zero audio, zero transcripts, zero gold labels). |

Adapters trained on `sqrk/mixat-tri`, `FBK-MT/Speech-MASSIVE`, or `SLURP` inherit non-commercial research-only restrictions (`CC BY-NC-SA 4.0` / `CC BY-NC 4.0`) alongside the `LFM Open License v1.0` base model notice.

---

## Citation

```bibtex
@misc{rizvi2026earsnotweights,
  author       = {Rizvi, Asad},
  title        = {Ears, Not Weights: Where a 2B Speech Model Breaks on Arabic, Urdu, and Code-Switched Tool Calling},
  year         = {2026},
  howpublished = {\url{https://www.carneasado.com/writing/ears-not-weights/}},
  note         = {Code and locked evaluation harness: lfm3-audio-lab (commit d7687f0)}
}
```

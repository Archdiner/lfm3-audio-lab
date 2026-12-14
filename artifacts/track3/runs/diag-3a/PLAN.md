# diag-3a plan and decision trail

Resumed 2026-12-13 from the Antigravity session `f98f3ff6`, which stopped on a Gemini quota
error after drafting `src/lfm3_lab/eval/track3_grader.py`. Nothing else for Track 3 existed:
no manifests, no lock, no GPU spend. Speech-MASSIVE-test gating was accepted by the user.

## Facts that shaped the design

| Fact | Source | Consequence |
| --- | --- | --- |
| LFM3-Audio-2B `58b8831d` and the official AudioFC harness pin `2d6c1f99` have byte-identical weights, code and chat template | HF blob ids | Our pin is the official evaluation model. |
| Model card: AudioFC limited 58.1, continued 51.8 (1,000 scenarios, 20 tools, GPT-5.4 judge) | `.eval_results/audiofc-v1.0.yaml` | Primary AudioFC protocol is `limited`. |
| Official scorer `score_local` is fully deterministic and only defers free-text meaning to the judge | `Liquid4All/audio-fc@14871d4` `scoring.py` | Our zero-judge AudioFC metric is the official local gate (an upper bound on the official score), vendored verbatim. |
| Official LFM3 client appends `"\n\nList of tools:"` to the system prompt and decodes greedily with `suppress_mixed`, `suppress_audio_out` | `examples/lfm3_audio/model.py` | Every Track 3 system uses that exact prompt convention and parser semantics. |
| LFM3-1.7B template defaults `enable_thinking=true`; LFM3-Audio-2B template has no thinking | chat templates | Oracle and cascade run with `enable_thinking=False` so the text LM decodes like the audio model. |
| SLURP, Speech-MASSIVE and SLURP-TN share the SLURP ontology (`scenario_action` intents, bracketed slots) | dataset schemas | One converter: intent becomes the tool, slots become string parameters. |
| SLURP-TN is CC BY-NC-ND 4.0; slot spans carry Tunisian clitics (`لمريم`) | dataset card, rows | Committed manifests store only row indices, hashes and gold-call hashes. Gold is rebuilt from the cached upstream parquet at grading time. Exact match has a clitic floor that hits every system equally. |
| Track 2A Arm A and Track 1 Urdu adapters are both 284-tensor LM-only LoRA (r=16) | local weights | Both forgetting probes load through one adapter path. |

## Protocol

**Part A (AudioFC, 400 scenarios).** All 60 clarification, 40 confirmation, 40 no-applicable-tool,
100 sequential; 160 call scenarios split by largest remainder over the four single/parallel/multi-turn
tasks (67/42/30/21), ranked by `sha256("diag-3a:" + id)`. 20 candidate tools (official default).
Non-sequential scenarios get one generation (the `limited` protocol). Sequential scenarios run the
official interaction loop with mock lookup results. Systems: base default prompt, base plus explicit
clarification instruction, Arm A, Track 1 Urdu.

**Part B (SLURP ontology, 3 x 300 clips).** SLURP en test (headset mic, one recording per sentence),
Speech-MASSIVE ar-SA test, SLURP-TN test. Fixed-seed sha256 ranking, utterances with repeated slot
types excluded. 15 candidate tools per utterance: gold, every same-scenario sibling (polarity
confusers such as `iot_hue_lightoff` vs `iot_hue_lighton`), and seeded random fill. Systems: oracle
(gold transcript to LFM3-1.7B), cascade (cohere-transcribe-2.0-nano to LFM3-1.7B), native LFM3-Audio-2B,
plus Arm A on ar-SA and TN if the cap allows.

**Metrics (zero LLM judge).** AudioFC: official local gate pass, decision accuracy, abstention accuracy
and false-abstention rate, structured-argument exact match (enum, integer, number, boolean, date,
date-time, id), numeric subset, negation subset (tools whose action is delete/remove/stop/cancel).
Part B: tool-name accuracy, exact call match under one symmetric slot normalizer, slot micro-F1,
numeric/temporal slot accuracy, negative-polarity intent subset. Paired bootstrap (n=1000, seed=42),
grouped by speaker for Part B and by scenario for AudioFC.

**Spend.** Hard cap $1.00. A pilot on the first box measures seconds per scenario before the full
runs launch. Priority order if the projection exceeds the cap: drop Part B Arm A, then Track 1 Urdu
on AudioFC.

## Deviations recorded during execution

| Spec | Run | Reason |
| --- | --- | --- |
| Oracle and cascade on the local M4 | On the GPU box | Measured MPS prefill of a 2,239-token tool prompt: 12.5 s, so about 6 h for 1,800 runs. The box costs cents and puts all systems on one CUDA bf16 stack. |
| Cohere ASR local | On the box | Local transformers 5.24.1 cannot load `cohere_asr_v2`; the box pins 5.27.1, which loads both Cohere and LFM3. |
| AudioFC `max_new_tokens` | 4,096 (official) | Parity with `examples/lfm3_audio/model.py`. Part B uses 1,024; its calls are about 30 tokens. |

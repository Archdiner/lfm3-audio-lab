# s2a-3b: Native Speech-to-Action LoRA vs Prompting & ASR LoRA (Track 3B)

Direct speech-to-action (S2A) LM-only LoRA fine-tuning of `LiquidAI/LFM3-Audio-2B` (rev `58b8831d`,
frozen audio encoder, frozen audio projector, frozen depth decoder; exact `284`-tensor /
`15,747,840`-param parity with Track 2A Arm A) trained for **1 epoch (`195` steps)** on `3,115`
locked anti-shortcut examples (`2,265` speech clips + `850` text replay), evaluated on the unchanged
locked `diag-3a` suites (`eval_lock.json`, zero LLM judge).

- **Codebase & Manifest Commit**: `e40f6c4` (`train_manifest.jsonl` SHA-256:
  `14869cb034654f754710d57667e45d5f4cc46b1a71e113ad45e67b56f9ea7b51`)
- **Zero-Leakage Audit**: `0` audio overlap, `0` Arabic speaker overlap, `0` SLURP-TN / AudioFC /
  test-split rows (`en_speaker_overlap_flagged = 1,645` disclosed; SLURP splits by sentence, not
  speaker). All `2,265` speech clips pass `decode_and_validate_audio`.
- **Compute & Spend**: **$1.2210** total verified across all Barge/Akash `rtx4000ada` leases
  (`$0.5477` evicted 2-epoch attempt + `$0.5522` completed 1-epoch train + AudioFC/Part B eval +
  `$0.1211` LibriSpeech 500 canary; clean single-pass cost is **`$0.63`**). `barge ls` reports `0`
  active boxes.

---

## Executive Verdict

**Does native S2A beat prompting (`base_clarify`) and ASR LoRA (`Arm A`) with a frozen audio
encoder?**

**Yes—decisively on multilingual spoken tool calling and abstention decision boundaries, with one
clean, diagnosable trade-off on out-of-ontology JSON-Schema formatting:**

1. **Zero-shot Tunisian Arabic–English code-switching (`SLURP-TN`, unseen dialect & dataset; `6`
   scenarios / `13` intents, `11` speakers)**:
   Native `s2a` reaches **`62.3%` tool accuracy** (`+39.0 pp ✓` `[+25.9, +52.5]` vs base `23.3%`,
   **`+38.7 pp ✓` vs Track 2A ASR LoRA `Arm A` `23.7%`**), **`24.7%` exact call** (`+22.0 pp ✓` vs
   `Arm A`), and **`17.0%` Arabic-script slot preservation** (`0.0% → 17.0%`). Zero-shot text
   reference baselines (`oracle` `43.0%`, Cohere `cascade` `29.7%`) are shown for context; equal-
   ontology fine-tuned text controls (`oracle_ft` / `cascade_ft`) are queued next so cascade
   comparisons do not conflate SLURP ontology adaptation with audio-to-action transfer. Note that
   `SLURP-TN` covers `6` of `18` SLURP domains (`13` intents) across `11` speakers, so `62.3%` vs
   `ar-SA`'s `43.7%` reflects a narrower label space and wider CI rather than Tunisian being easier.
2. **Speaker-disjoint Saudi Arabic (`Speech-MASSIVE ar-SA`, `18` scenarios / `54` intents, `0`
   speaker overlap)**:
   With only `505` positive Saudi Arabic speech clips (~43 min total Arabic audio) and a **frozen
   audio encoder**, native `s2a` jumps from `16.3%` (base) and `18.0%` (`Arm A`) to **`43.7%` tool
   accuracy** (`+25.7 pp ✓` vs `Arm A`, matching the zero-shot Cohere cascade reference at `40.7%`,
   `+3.0 pp`, n.s.), **`11.0%` exact call** (`+9.3 pp ✓` vs `Arm A`), and **`18.5%` Arabic-script
   slot preservation** (`0.0% → 18.5%`). Tool routing and Arabic-script preservation broke through
   first; full slot recall remains early-stage (`65.5%` marginal slot omission across `n=93`
   correct-tool items vs base `79.5%` on `n=39`; paired `−26.8 pp ✓` on the `n=28` common
   correct-tool intersection).
3. **English ASR retention (`LibriSpeech test-clean[:500]`)**:
   **`2.11% → 2.11%` WER (`+0.00 pp`, `p = 1.000`, CER `0.83% → 0.79%`)**—zero catastrophic English
   ASR forgetting, significantly cleaner than `Arm A` (`2.66%`, `s2a − Arm A = −0.55 pp ✓`,
   `p = 0.000`). *Note*: English ASR retention does not guarantee Arabic ASR retention; `FLEURS
   ar_eg` (`416` clips) is queued next alongside `oracle_ft` / `cascade_ft`.
4. **Out-of-ontology AudioFC (`400` scenarios) — Decision boundary up, strict JSON formatting down**:
   - **Anti-shortcut decision learning worked**: `decision_accuracy` rose **`78.2% → 83.2%`
     (`+5.0 pp ✓`, `p = 0.002`)**, `abstention_accuracy` jumped **`32.5% → 50.4%` (`+17.9 pp ✓`)**,
     `no_applicable_tool` jumped **`75.0% → 97.5%`** (`39/40`), and `false_abstention_rate` held
     flat at **`2.8% → 3.2%` (`+0.4 pp`, `p = 0.870`)**.
   - **Clarification cliff**: `clarification_gate_pass` rose **`11.7% → 33.3%` (`+21.7 pp ✓`)** vs
     `base_clarify` (`13.3%`). Our deterministic `clarification_grounded_pass` scorer caught that `8`
     of `20` passes were generic `"no available tool"` refusals (7 on vehicle `level` tools,
     reflecting stronger refusal eagerness), leaving **`12/60 = 20.0%` genuinely grounded
     missing-parameter questions** (`+8.3 pp`, `95% CI [−3.3, +21.7]`, `p = 0.196`—encouraging
     directional zero-shot transfer to unseen parameter names like `departure_date`,
     `relative_humidity_percent`, `check_out`, and `position_percent`, not yet statistically
     significant on `n=60`).
   - **Honest negative finding (`local_gate_pass`: `63.7% → 47.2%`, `−16.5 pp ✓`)**:
     `structured_args_all_exact` dropped `66.8% → 42.1%` (`−24.7 pp ✓`), and parallel/sequential/
     confirmation tasks dropped (`single_turn_parallel_calls` `70.0% → 30.0%`,
     `multi_turn_parallel_calls` `81.0% → 19.0%`, `confirmation_required` `60.0% → 27.5%`,
     `sequential_dependent_calls` `60.0% → 39.0%`). Inspection of the failed calls exposes two
     clean causes: (1) **SLURP's verbatim lowercase spoken strings** (`"october twelve"`,
     `"tomorrow at nine thirty am"`, `"four"`, `"usd"`, `"wh-2026-8847"`) bled into the AudioFC
     harness prompt, failing strict JSON-Schema validators (`format: "date"`, `type: "integer"`,
     `^[A-Z]{3}$`), and (2) the training mix had zero confirmation turns and zero sequential
     tool-chaining traces.

---

## Training & Anti-Shortcut Refactor Summary

Before launching GPU compute, we refactored `s2a_prepare.py` (`a1491a6`, `c5f905b`, `e40f6c4`) to
eliminate two confounders in the initial `af2db78` draft:

1. **Killed the `"required"` syntactic shortcut**: Computed empirical core slots (`>=15%`
   training-pool rate, `53` intents) instead of noisy catalog unions; populated `"required"` on
   ~75% of distractor tools across all `harness` rows (median `10` tools with `"required"` across
   `positive`, `clarify`, and `no_tool`, matching AudioFC's 8–20); and marked spoken slots as
   `"required"` on `560` speech `positive` rows (vs `293` speech `clarify` rows) so `"required"` no
   longer correlated with abstaining.
2. **Removed the `partb` prompt contradiction**: `clarify` and `no_tool` rows exclusively use the
   AudioFC `harness` prompt; `partb` (*"calling exactly one of the supplied tools"*) is strictly
   paired with `positive` calls (`required={}`).
3. **Audio QA & training**: Gated out `6` silent clips in `Speech-MASSIVE dev` (`3,115` total
   examples: `2,265` speech = `1,650` EN + `615` AR, `850` text = `450` SLURP + `400` Hermes).
   Trained `1` epoch (`195` steps, `bs=1×16`, `lr=2e-4`, cosine schedule, gradient checkpointing) in
   `65.3` min (`final_loss = 0.1782`, `peak_vram_gb = 10.83 GB`).

---

## Results Tables

### Part B: Multilingual Spoken Tool Calling (`3 × 300` clips, speaker-grouped 95% bootstrap CIs)

#### Zero-Shot Tunisian Arabic–English Code-Switching (`SLURP-TN`, `n=300`, `11` speakers)

| System | Tool Acc (%) | Exact Call (%) | Arabic-Script Slots (%) | Slot Omission (%) | Parse OK (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle` (gold text → LFM3-1.7B) | 43.0 | 16.7 | 13.5 | 59.5 | 100.0 |
| `cascade` (Cohere ASR → LFM3-1.7B) | 29.7 | 10.0 | 9.9 | 67.3 | 100.0 |
| `base` (native LFM3-Audio-2B) | 23.3 | 5.0 | 0.0 | 77.8 | 100.0 |
| `arm_a` (Track 2A Gulf ASR LoRA) | 23.7 | 2.7 | 1.4 | 75.7 | 100.0 |
| **`s2a` (Track 3B native S2A LoRA)** | **62.3** | **24.7** | **17.0** | **67.7** | **100.0** |

| Comparison (`SLURP-TN`) | Tool Acc Δ (95% CI, p) | Exact Call Δ (95% CI, p) | Arabic-Script Δ (95% CI, p) |
| --- | --- | --- | --- |
| `s2a − base` | **`+39.0 pp ✓`** `[+25.9, +52.5]`, `p=0.000` | **`+19.7 pp ✓`** `[+8.9, +30.8]`, `p=0.000` | **`+17.0 pp ✓`** `[+12.1, +22.8]`, `p=0.000` |
| `s2a − arm_a` | **`+38.7 pp ✓`** `[+27.4, +51.8]`, `p=0.000` | **`+22.0 pp ✓`** `[+9.7, +34.9]`, `p=0.000` | **`+15.6 pp ✓`** `[+9.2, +21.9]`, `p=0.000` |
| `s2a − cascade` | **`+32.7 pp ✓`** `[+25.5, +40.9]`, `p=0.000` | **`+14.7 pp ✓`** `[+6.3, +23.5]`, `p=0.000` | **`+7.1 pp ✓`** `[+2.1, +13.3]`, `p=0.012` |

#### Speaker-Disjoint Saudi Arabic (`Speech-MASSIVE ar-SA`, `n=300`, `37` speakers)

| System | Tool Acc (%) | Exact Call (%) | Arabic-Script Slots (%) | Slot Omission (%) | Parse OK (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle` (gold text → LFM3-1.7B) | 48.0 | 14.3 | 17.4 | 53.8 | 99.3 |
| `cascade` (Cohere ASR → LFM3-1.7B) | 40.7 | 10.0 | 11.3 | 57.9 | 100.0 |
| `base` (native LFM3-Audio-2B) | 16.3 | 1.0 | 0.0 | 79.5 | 100.0 |
| `arm_a` (Track 2A Gulf ASR LoRA) | 18.0 | 1.7 | 1.0 | 86.6 | 100.0 |
| **`s2a` (Track 3B native S2A LoRA)** | **43.7** | **11.0** | **18.5** | **65.5** | **100.0** |

| Comparison (`Speech-MASSIVE ar-SA`) | Tool Acc Δ (95% CI, p) | Exact Call Δ (95% CI, p) | Arabic-Script Δ (95% CI, p) |
| --- | --- | --- | --- |
| `s2a − base` | **`+27.3 pp ✓`** `[+20.7, +33.7]`, `p=0.000` | **`+10.0 pp ✓`** `[+6.6, +13.6]`, `p=0.000` | **`+18.5 pp ✓`** `[+12.8, +24.0]`, `p=0.000` |
| `s2a − arm_a` | **`+25.7 pp ✓`** `[+20.4, +31.4]`, `p=0.000` | **`+9.3 pp ✓`** `[+5.9, +13.0]`, `p=0.000` | **`+17.4 pp ✓`** `[+11.3, +23.2]`, `p=0.000` |
| `s2a − cascade` | `+3.0 pp` `[−4.4, +10.1]`, `p=0.490` | `+1.0 pp` `[−3.2, +5.2]`, `p=0.722` | **`+7.2 pp ✓`** `[+0.5, +14.4]`, `p=0.050` |

#### English In-Domain (`SLURP en`, `n=300`, `107` speakers; 99.8% speaker overlap disclosed)

| System | Tool Acc (%) | Exact Call (%) | Numeric Slots (%) | Neg-Polarity Acc (%) | Parse OK (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oracle` | 64.7 | 28.3 | 11.6 | 65.0 | 99.7 |
| `cascade` | 59.7 | 23.3 | 5.8 | 55.0 | 99.3 |
| `base` | 60.7 | 17.3 | 23.2 | 35.0 | 100.0 |
| **`s2a`** | **87.0** | **45.3** | **49.3** | **75.0** | **100.0** |

*Caveat*: `SLURP en` shares speakers and ontology with `SLURP` train (`1,645` overlapping speaker rows); read `SLURP-TN`, `Speech-MASSIVE ar-SA`, and `AudioFC` as the primary generalization tests.

---

### Part A: Out-of-Ontology AudioFC (`n=400`, zero LLM judge)

| System | `local_gate_pass` | `decision_acc` | `abstention_acc` | `false_abs` | `struct_args` | `clar_gate` | `clar_grounded` | `seq_gate` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **63.7** | 78.2 | 32.5 | **2.8** | **66.8** | 11.7 | 11.7 | **60.0** |
| `base_clarify` | 62.0 | 77.5 | 33.3 | 4.2 | 65.2 | 13.3 | 11.7 | 56.0 |
| `arm_a` | 63.2 | 77.2 | 36.8 | 6.0 | 64.0 | 18.3 | 16.7 | 55.0 |
| **`s2a`** | 47.2 | **83.2** | **50.4** | 3.2 | 42.1 | **33.3** | **20.0** | 39.0 |

#### AudioFC By-Task `local_gate_pass` (%)

| Task (`n`) | `base` | `base_clarify` | `arm_a` | `s2a` | Δ (`s2a − base`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `no_applicable_tool` (`40`) | 75.0 | 75.0 | 77.5 | **97.5** | `+22.5` |
| `clarification_required` (`60`) | 11.7 | 13.3 | 18.3 | **33.3** (`20.0` grounded) | `+21.7` (`+8.3` grounded) |
| `single_turn_single_call` (`67`) | 88.1 | 86.6 | 89.6 | 64.2 | `−23.9` |
| `multi_turn_single_call` (`42`) | 88.1 | 85.7 | 85.7 | 57.1 | `−31.0` |
| `sequential_dependent_calls` (`100`) | 60.0 | 56.0 | 55.0 | 39.0 | `−21.0` |
| `confirmation_required` (`40`) | 60.0 | 57.5 | 52.5 | 27.5 | `−32.5` |
| `single_turn_parallel_calls` (`30`) | 70.0 | 66.7 | 73.3 | 30.0 | `−40.0` |
| `multi_turn_parallel_calls` (`21`) | 81.0 | 81.0 | 81.0 | 19.0 | `−62.0` |

---

### English ASR Retention Canary (`LibriSpeech test-clean[:500]`, `en_v1`, speaker-grouped CI)

| System | WER (%) | CER (%) | Paired Δ WER vs Ref (95% CI, p) |
| --- | ---: | ---: | --- |
| `base` (`urdu-t1-v6` baseline, CUDA bf16) | 2.11 | 0.83 | — |
| `arm_a` (`mixat-2a` Gulf ASR LoRA, CUDA bf16) | 2.66 | 0.83 | `+0.55 pp ✓` vs base |
| **`s2a` (Track 3B native S2A LoRA, CUDA bf16)** | **2.11** | **0.79** | **`+0.00 pp` `[−0.07, +0.06]`, `p=1.000` vs base**; **`−0.55 pp ✓` vs `arm_a`** |

---

## Qualitative Examples (Wins & Honest Root-Cause Misses)

1. **Saudi Arabic exact match in native script** (`massive_ar_11563`, `"ايش أقدر أسوي في الرياض"`,
   gold `recommendation_events(place_name="الرياض")`): Base wrote `business_name="Riyadh"` (wrong
   slot, translated); cascade emitted prose with Chinese `"推荐"` and no tool call; **`s2a` emitted
   `recommendation_events(place_name="الرياض")` verbatim**.
2. **Saudi Arabic temporal slot in Arabic** (`massive_ar_11322`, `"اش هي أفضل البودكاست اليوم"`,
   gold `play_podcasts(date="اليوم")`): Base translated `date="today"`; cascade omitted `date`;
   **`s2a` emitted `play_podcasts(date="اليوم")`**.
3. **Zero-shot Tunisian CS exact match** (`slurp_tn_229`, gold `email_query(person="احمد")`): Base
   hallucinated `business_name="Ahmed's Bath"`; cascade invented unoffered `email_search`; **`s2a`
   emitted `email_query(person="أحمد")`**.
4. **Zero-shot AudioFC grounded clarification** (`afc-487`, missing `relative_humidity_percent`,
   base called tool with invented arg): **`s2a` asked *"What relative humidity percentage would you
   like me to use?"*** (`afc-0`, `afc-261`, `afc-680`: *"Could you tell me the departure date?"*;
   `afc-855`: *"Could you tell me the check-out date?"*).
5. **Honest AudioFC regression (SLURP verbatim string bleed)**: On `afc-126`, `s2a` called the right
   parallel tools (`rail_journey_search` + `restaurant_search`) with the right spoken values, but
   wrote `departure_date="october twelve"` instead of `"2026-10-12"`; on `afc-132`, `party_size="four"`
   instead of integer `4`; on `afc-112`, `currency="usd"` instead of `"USD"`.
6. **Honest Arabic acoustic miss**: On `massive_ar_10080` (`"دعونا نطبخ مجدرة"`), cascade called
   `cooking_recipe()` while `s2a` called `weather_query(weather_descriptor="ضباب")`, showing where
   the frozen audio encoder's acoustic ceiling still bites on unfamiliar dialectal vocabulary.

---

## Clear Next Architectural Steps (Controls First, Then Track 3C)

This experiment establishes cleanly that **native speech-to-action post-training with a frozen audio
encoder is decisively superior to ASR-only LoRA (`+25.7 pp` Saudi Arabic, `+38.7 pp` zero-shot
Tunisian CS, `0.00 pp` English ASR loss)**. Before launching Track 3C, run two cheap controls
(already wired in `src/lfm3_lab/ops/s2a_controls.py` and `barge/s2a_run.sh`):

1. **Equal-ontology text control (`oracle_ft` & `cascade_ft`, ~$0.20)**: Fine-tune `LFM3-1.7B`
   (text-only LoRA, 1 epoch = 195 steps) on the exact 3,115 `s2a-3b` gold transcripts and score on
   locked Part B gold and `diag-3a` Cohere ASR transcripts, removing the zero-shot ontology confound.
2. **Bilingual Arabic ASR canary (`FLEURS ar_eg`, 416 clips) + Linear Merge Sweep (`alpha ∈ {0.5,
   0.7}`, ~$0.20)**: Verify whether `s2a` preserves Arabic ASR on demand and measure how much of
   AudioFC's `63.7%` gate recovers for free via weight merging.
3. **Track 3C (only if needed after merge sweep)**: Strictly separate prompt contracts (`partb` =
   SLURP verbatim strings only; zero SLURP positives under `harness`) and add text-only
   strictly-typed JSON-Schema replay (ISO-8601 dates, native ints/bools, enums, uppercase IDs,
   parallel/sequential chains, confirmation turns) before investing in any synthetic TTS.

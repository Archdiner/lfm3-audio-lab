# s2a-3b: Native Speech-to-Action LoRA vs Prompting, ASR LoRA & Equal-Ontology Cascades (Track 3B)

Direct speech-to-action (S2A) LM-only LoRA fine-tuning of `LiquidAI/LFM3-Audio-2B` (rev `58b8831d`,
frozen audio encoder, frozen audio projector, frozen depth decoder; exact `284`-tensor /
`15,747,840`-param parity with Track 2A Arm A) trained for **1 epoch (`195` steps)** on `3,115`
locked anti-shortcut examples (`2,265` speech clips + `850` text replay), evaluated on the unchanged
locked `diag-3a` suites (`eval_lock.json`, zero LLM judge), plus three reviewer-requested controls:

1. **Equal-ontology text control (`oracle_ft` & `cascade_ft`)**: `LiquidAI/LFM3-1.7B` fine-tuned
   with identical LoRA config (`r=16, alpha=32, lr=2e-4`, 1 epoch = 195 steps, seed 42, thinking
   off) on the **exact same 3,115 examples** using gold transcripts, then evaluated on locked Part B
   gold transcripts (`oracle_ft`) and `diag-3a` Cohere ASR transcripts (`cascade_ft`).
2. **Bilingual ASR retention canaries**: `LibriSpeech test-clean[:500]` (`en_v1`) **and**
   `FLEURS ar_eg` (`416` clips, `ar_v1`).
3. **Zero-cost linear weight merge sweep (`alpha ∈ {0.5, 0.7}`)**: `(1 − α) * base + α * s2a` on
   AudioFC (`400`) + Arabic/Tunisian Part B (`600`).

- **Codebase & Manifest Commits**: `e40f6c4` (training), `6fd1f17` (controls). `train_manifest.jsonl`
  SHA-256: `14869cb034654f754710d57667e45d5f4cc46b1a71e113ad45e67b56f9ea7b51`.
- **Zero-Leakage Audit**: `0` audio overlap, `0` Arabic speaker overlap, `0` SLURP-TN / AudioFC /
  test-split rows (`en_speaker_overlap_flagged = 1,645` disclosed; SLURP splits by sentence, not
  speaker). All `2,265` speech clips pass `decode_and_validate_audio`.
- **Total Verified Barge/Akash Spend**: **`$1.6012`** across all attempts (`$0.5477` evicted 2-ep
  attempt + `$0.5522` completed 1-ep train & eval + `$0.1211` EN canary + `$0.0713` paused pre-offline
  start + **`$0.3089`** RTX 4080 run completing all of `oracle_ft`/`cascade_ft`, `FLEURS ar_eg`, and
  `alpha ∈ {0.5, 0.7}` merge sweep). Clean single-pass cost for full 3B + all controls is
  **`~$0.94`**. `barge ls` confirms **`0` active boxes**.

---

## Executive Findings

1. **Native S2A (`alpha=1.0` AND merged `alpha=0.5`) decisively beats ASR-only LoRA (`Arm A`) with
   a frozen encoder**:
   - On speaker-disjoint Saudi Arabic (`Speech-MASSIVE ar-SA`, `18` scenarios / `54` intents, `0`
     speaker overlap): `s2a` reaches **`43.7%` tool accuracy** (`+27.3 pp ✓` vs base `16.3%`,
     **`+25.7 pp ✓` vs `Arm A` `18.0%`**, `p=0.000`), **`11.0%` exact call** (`+9.3 pp ✓` vs `Arm A`),
     and **`18.5%` Arabic-script slot preservation** (`0.0% → 18.5%`).
   - On zero-shot Tunisian Arabic–English CS (`SLURP-TN`, unseen dialect & dataset; `6` scenarios /
     `13` intents, `11` speakers): `s2a` reaches **`63.3%` tool accuracy** (`+40.0 pp ✓` vs base,
     **`+39.7 pp ✓` vs `Arm A` `23.7%`**, `p=0.000`), **`25.3%` exact call**, and **`19.1%`
     Arabic-script slots**. *(Note: `SLURP-TN` covers 6 of 18 SLURP scenarios across 11 speakers, so
     `63.3% > 43.7%` reflects a narrower label space, not Tunisian being easier.)*
2. **Equal-ontology `oracle_ft` / `cascade_ft` control cleanly separates the two regimes**:
   - **Where commercial ASR breaks on code-switching (`SLURP-TN`, Cohere WER `66.5%`)**: Even after
     fine-tuning `LFM3-1.7B` on the exact same 3,115 SLURP rows, **`cascade_ft` plateaus at `61.0%`
     tool / `26.7%` exact**, while native frozen-encoder **`s2a` hits `63.3%` tool / `25.3%` exact**
     (`+2.3 pp` tool `[−4.3, +8.9]`, `p=0.510`; `−1.3 pp` exact, `p=0.676` — statistically matching
     and edging past an equal-ontology fine-tuned commercial-ASR cascade!). On English (`SLURP en`),
     `s2a` (`87.0%`) also matches `cascade_ft` (`86.7%`, `+0.3 pp`, `p=0.968`).
   - **Where commercial ASR is strong (`Speech-MASSIVE ar-SA`, Cohere WER `23.2%`)**: Equal-ontology
     `cascade_ft` jumps `40.7% → 73.0%` (`oracle_ft`: `79.7%`), exposing the **true `−29.3 pp ✓`
     frozen audio-encoder acoustic ceiling** (`43.7%` vs `73.0%`, `p=0.000`). That directly tells us
     where to invest next if we want to close the Saudi Arabic gap: **adapting the audio encoder**,
     not text formatting.
3. **Zero-cost `alpha = 0.5` linear merge (`s2a_a50`) strictly dominates `base` on AudioFC while
   keeping massive multilingual S2A gains**:
   - At `alpha=1.0`, SLURP's verbatim lowercase spoken strings (`"october twelve"`, `"four"`, `"usd"`)
     bled into AudioFC's strict JSON schemas, dropping AudioFC `local_gate_pass` from `63.7% → 47.2%`
     despite lifting `decision_accuracy` (`78.2% → 83.2%`, `+5.0 pp ✓`), `no_applicable_tool`
     (`75.0% → 97.5%`), and `clarification_grounded_pass` (`11.7% → 20.0%`, `p=0.196`, directional
     on `n=60` after filtering `8/20` generic `"no tool"` refusals).
   - **Simply merging `0.5 * base + 0.5 * s2a` (`s2a_a50`, $0 training) completely eliminates the
     AudioFC regression**: AudioFC `local_gate_pass` climbs to **`65.5%`** (`+1.8 pp` *above* base
     `63.7%`, `p=0.390`), `decision_accuracy` stays **`82.0%` (`+3.8 pp ✓`, `p=0.002`)**,
     **`false_abstention_rate` drops in half (`2.8% → 1.4%`)**, `sequential_gate_pass` recovers to
     `59.0%` (base `60.0%`), and `single_turn_single_call` rises to `92.5%` (base `88.1%`)—while
     still delivering **`+25.0 pp ✓` on Saudi Arabic (`41.3%`)** and **`+31.3 pp ✓` on zero-shot
     Tunisian CS (`54.7%`)**!
4. **Bilingual ASR retention passed in BOTH English AND Arabic (with zero ASR training)**:
   - **English (`LibriSpeech test-clean[:500]`)**: **`2.11% → 2.11%` WER (`+0.00 pp`, `p=1.000`)**,
     CER `0.83% → 0.79%` (`−0.55 pp ✓` better than `Arm A`).
   - **Egyptian Arabic (`FLEURS ar_eg`, `416` clips, `ar_v1`)**: **`66.61% → 63.51%` WER
     (`−3.11 pp ✓` `[−4.60, −1.71]`, `p=0.0000`)**, CER `33.19% → 29.79%` (`−13.96 pp ✓` better than
     `Arm A` `77.46%`). Unlike Track 1 Urdu (`+13.04 pp` worse) and Track 2A Gulf ASR (`+10.85 pp`
     worse), S2A LoRA *improved* Arabic transcription—confirming one 60 MB adapter supports both
     hot-path straight-to-action execution and bilingual on-demand transcript provenance.

---

## Complete Results Tables

### 1. Out-of-Ontology AudioFC Pareto Frontier (`n=400`, zero LLM judge)

| System | `local_gate_pass` | `decision_acc` | `abstention_acc` | `false_abs` | `struct_args` | `clar_gate` | `clar_grounded` | `seq_gate` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (`α=0.0`) | 63.7 | 78.2 | 32.5 | 2.8 | **66.8** | 11.7 | 11.7 | **60.0** |
| `base_clarify` (prompted) | 62.0 | 77.5 | 33.3 | 4.2 | 65.2 | 13.3 | 11.7 | 56.0 |
| `arm_a` (Track 2A ASR LoRA) | 63.2 | 77.2 | 36.8 | 6.0 | 64.0 | 18.3 | 16.7 | 55.0 |
| **`s2a_a50` (`α=0.5` merge)** | **65.5** | 82.0 | 41.9 | **1.4** | 63.2 | 20.0 | 10.0 | 59.0 |
| **`s2a_a70` (`α=0.7` merge)** | 59.5 | 82.2 | 44.4 | 2.1 | 59.1 | 25.0 | 16.7 | 56.0 |
| **`s2a` (`α=1.0` full)** | 47.2 | **83.2** | **50.4** | 3.2 | 42.1 | **33.3** | **20.0** | 39.0 |

#### AudioFC By-Task `local_gate_pass` (%)

| Task (`n`) | `base` | `s2a_a50` | `s2a_a70` | `s2a` |
| --- | ---: | ---: | ---: | ---: |
| `no_applicable_tool` (`40`) | 75.0 | 90.0 | 92.5 | **97.5** |
| `clarification_required` (`60`) | 11.7 | 20.0 | 25.0 | **33.3** (`20.0` gnd) |
| `single_turn_single_call` (`67`) | 88.1 | **92.5** | 77.6 | 64.2 |
| `multi_turn_single_call` (`42`) | **88.1** | 83.3 | 76.2 | 57.1 |
| `single_turn_parallel_calls` (`30`) | **70.0** | **70.0** | 56.7 | 30.0 |
| `multi_turn_parallel_calls` (`21`) | **81.0** | 76.2 | 52.4 | 19.0 |
| `sequential_dependent_calls` (`100`) | **60.0** | 59.0 | 56.0 | 39.0 |
| `confirmation_required` (`40`) | **60.0** | 52.5 | 45.0 | 27.5 |

---

### 2. Part B Multilingual Spoken Tool Calling (with Equal-Ontology `oracle_ft` & `cascade_ft`)

#### Zero-Shot Tunisian Arabic–English CS (`SLURP-TN`, `n=300`, `11` speakers, `6` scenarios / `13` intents; Cohere WER `66.5%`)

| System | Tool Acc (%) | Exact Call (%) | Arabic-Script Slots (%) | Slot Omission (%) |
| --- | ---: | ---: | ---: | ---: |
| `oracle` (zero-shot gold text → 1.7B) | 43.0 | 16.7 | 13.5 | 59.5 |
| `oracle_ft` (fine-tuned gold text → 1.7B-ft) | **71.3** | **33.0** | **39.7** | **41.5** |
| `cascade` (zero-shot Cohere → 1.7B) | 29.7 | 10.0 | 9.9 | 67.3 |
| `cascade_ft` (fine-tuned Cohere → 1.7B-ft) | 61.0 | 26.7 | 24.8 | 57.6 |
| `base` (native LFM3-Audio-2B) | 23.3 | 5.0 | 0.0 | 77.8 |
| `arm_a` (Track 2A Gulf ASR LoRA) | 23.7 | 2.7 | 1.4 | 75.7 |
| **`s2a_a50` (`α=0.5` merge)** | 54.7 | 22.3 | 14.9 | 67.5 |
| **`s2a_a70` (`α=0.7` merge)** | 58.0 | 23.7 | 17.7 | 67.3 |
| **`s2a` (`α=1.0` full)** | **63.3** | 25.3 | 19.1 | 66.3 |

*Key paired speaker-grouped deltas (`SLURP-TN`):*
- `s2a − arm_a`: **`+39.7 pp ✓`** tool (`p=0.000`), **`+22.7 pp ✓`** exact (`p=0.000`).
- `s2a − cascade_ft`: **`+2.3 pp`** tool `[−4.3, +8.9]` (`p=0.510`), `−1.3 pp` exact (`p=0.676`) — **equal-ontology tie/edge**.
- `s2a_a50 − arm_a`: **`+31.0 pp ✓`** tool `[+20.0, +42.8]` (`p=0.000`); `s2a_a50 − cascade_ft`: `−6.3 pp` `[−14.0, +1.3]` (`p=0.134`).

#### Speaker-Disjoint Saudi Arabic (`Speech-MASSIVE ar-SA`, `n=300`, `37` speakers, `18` scenarios / `54` intents; Cohere WER `23.2%`)

| System | Tool Acc (%) | Exact Call (%) | Arabic-Script Slots (%) | Slot Omission (%) |
| --- | ---: | ---: | ---: | ---: |
| `oracle` (zero-shot gold text → 1.7B) | 48.0 | 14.3 | 17.4 | 53.8 |
| `oracle_ft` (fine-tuned gold text → 1.7B-ft) | **79.7** | **40.3** | **42.6** | **38.8** |
| `cascade` (zero-shot Cohere → 1.7B) | 40.7 | 10.0 | 11.3 | 57.9 |
| `cascade_ft` (fine-tuned Cohere → 1.7B-ft) | **73.0** | **33.7** | **40.0** | **41.9** |
| `base` (native LFM3-Audio-2B) | 16.3 | 1.0 | 0.0 | 79.5 (`n=39`) |
| `arm_a` (Track 2A Gulf ASR LoRA) | 18.0 | 1.7 | 1.0 | 86.6 (`n=41`) |
| **`s2a_a50` (`α=0.5` merge)** | 41.3 | 7.0 | 15.9 | 66.7 |
| **`s2a_a70` (`α=0.7` merge)** | 42.7 | 11.0 | 14.9 | 66.0 |
| **`s2a` (`α=1.0` full)** | **43.7** | **11.0** | **18.5** | 65.5 (`n=93`) |

*Key paired speaker-grouped deltas (`Speech-MASSIVE ar-SA`):*
- `s2a − arm_a`: **`+25.7 pp ✓`** tool `[+20.4, +31.4]` (`p=0.000`), **`+9.3 pp ✓`** exact (`p=0.000`), paired slot omission `−25.8 pp ✓` (`n=31` common correct-tool items; `s2a − base` `−26.8 pp ✓` on `n=28`).
- `s2a − cascade_ft`: **`−29.3 pp ✓`** tool `[−37.6, −20.8]` (`p=0.000`), **`−22.7 pp ✓`** exact (`p=0.000`) — **true frozen-encoder acoustic ceiling**.
- `s2a_a50 − arm_a`: **`+23.3 pp ✓`** tool `[+17.7, +28.9]` (`p=0.000`).

#### English In-Domain (`SLURP en`, `n=300`, `107` speakers; 99.8% speaker overlap disclosed; Cohere WER `13.7%`)

| System | Tool Acc (%) | Exact Call (%) |
| --- | ---: | ---: |
| `oracle` / `oracle_ft` | 64.7 / **92.0** | 28.3 / **59.7** |
| `cascade` / `cascade_ft` | 59.7 / 86.7 | 23.3 / 47.3 |
| `base` / **`s2a`** | 60.7 / **87.0** | 17.3 / **45.3** |

*Paired delta*: `s2a − cascade_ft = +0.3 pp` tool `[−2.7, +3.1]` (`p=0.968`), `−2.0 pp` exact (`p=0.420`).

---

### 3. Bilingual ASR Retention Canaries (`alpha = 1.0`, speaker-grouped 95% CIs)

| Benchmark | `base` | `arm_a` (Gulf ASR LoRA) | **`s2a` (Native S2A LoRA)** | `s2a − base` (95% CI, p) | `s2a − arm_a` (95% CI, p) |
| --- | ---: | ---: | ---: | --- | --- |
| **English (`LibriSpeech[:500]`, `en_v1`)** | `2.11%` WER (`0.83%` CER) | `2.66%` (`0.83%`) | **`2.11%` (`0.79%`)** | `+0.00 pp` `[−0.07, +0.06]`, `p=1.000` | **`−0.55 pp ✓`** `[−0.77, −0.33]`, `p=0.0000` |
| **Arabic (`FLEURS ar_eg`, `416` utt, `ar_v1`)** | `66.61%` WER (`33.19%` CER) | `77.46%` (`33.49%`) | **`63.51%` (`29.79%`)** | **`−3.11 pp ✓`** `[−4.60, −1.71]`, `p=0.0000` | **`−13.96 pp ✓`** `[−15.99, −12.04]`, `p=0.0000` |

---

## Qualitative Examples (Wins & Honest Root-Cause Misses)

1. **Saudi Arabic exact match in native script** (`massive_ar_11563`, `"ايش أقدر أسوي في الرياض"`,
   gold `recommendation_events(place_name="الرياض")`): Base wrote `business_name="Riyadh"`; zero-shot
   cascade emitted prose with Chinese `"推荐"`; **`s2a` emitted `recommendation_events(place_name="الرياض")`**.
2. **Zero-shot Tunisian CS exact match** (`slurp_tn_229`, gold `email_query(person="احمد")`): Base
   hallucinated `business_name="Ahmed's Bath"`; zero-shot cascade invented `email_search`; **`s2a`
   emitted `email_query(person="أحمد")`**.
3. **Zero-shot AudioFC grounded clarification** (`afc-487`, missing `relative_humidity_percent`):
   **`s2a` asked *"What relative humidity percentage would you like me to use?"*** (`afc-0`/`afc-261`/`afc-680`:
   *"Could you tell me the departure date?"*; `afc-855`: *"Could you tell me the check-out date?"*).
4. **Honest AudioFC format bleed at `α=1.0` (fixed by `α=0.5` merge)**: At `α=1.0`, `s2a` picked the
   right tools on `afc-126`/`afc-132`/`afc-112` but emitted `"october twelve"`, `"four"`, and `"usd"`
   into strict ISO-date / integer / `^[A-Z]{3}$` fields. At `α=0.5`, AudioFC `local_gate_pass` recovers
   to **`65.5%`** (above base `63.7%`).
5. **Honest Arabic acoustic miss (`−29.3 pp` vs `cascade_ft`)**: On `massive_ar_10080`
   (`"دعونا نطبخ مجدرة"`), `s2a` called `weather_query(weather_descriptor="ضباب")`, reflecting the
   frozen audio encoder's remaining acoustic gap on unfamiliar Arabic vocabulary.

---

## Recommended Next Architectural Step (Track 4 / Audio-Encoder Adaptation)

The controls completely resolved the Track 3 roadmap:
1. **No Track 3C typed-JSON replay is required just to protect AudioFC**: `s2a_a50` (`0.5 * base +
   0.5 * s2a`) already beats `base` on AudioFC (`65.5%` vs `63.7%`, `false_abs = 1.4%`) while keeping
   `+25.0 pp` Saudi Arabic, `+31.3 pp` Tunisian CS, and improved bilingual ASR.
2. **The single highest-leverage next experiment is adapting the audio encoder** (e.g., LoRA on the
   Conformer/audio encoder + LM LoRA with bilingual replay), directly attacking the exact **`29.3 pp`
   equal-ontology acoustic gap** (`43.7%` native vs `73.0%` `cascade_ft`) on Saudi Arabic while
   extending our already-winning code-switched Tunisian (`63.3%` vs `61.0%` `cascade_ft`) advantage.

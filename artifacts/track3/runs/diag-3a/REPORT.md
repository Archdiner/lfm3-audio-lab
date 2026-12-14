# diag-3a: spoken tool calling diagnostic (Track 3A)

Zero-shot diagnostic of `LiquidAI/LFM3-Audio-2B` (rev `58b8831d`, byte-identical to the official
AudioFC harness pin) on spoken tool calling. No model was trained. No LLM judge was used. GPU spend
was **$0.231** of the $1.00 cap (one RTX 3090 on Akash, 68 min). `barge canary` reports 0 active
boxes. Inputs were locked in `artifacts/track3/eval_lock.json` before any GPU time. Design and
deviations are in `PLAN.md`.

## Answers

**Q1a. Does ASR LoRA fine-tuning break native tool calling? No.**
On the 400-scenario AudioFC slice, neither adapter moves the official local gate. Track 2A Arm A:
−0.5 pp [−3.0, +2.2]. Track 1 Urdu: −0.2 pp [−2.3, +1.8]. Arm A does shift the decision boundary
toward asking. It answers more abstention targets correctly (+4.3 pp [+0.9, +8.5]) and also abstains
more often when a call was expected (+3.2 pp [+1.4, +5.3]). The two effects cancel in the headline.

**Q1b. How much of the clarification cliff does a $0 system prompt fix? None.**
Base clears 11.7% of the 60 clarification scenarios. Adding an explicit "ask for missing required
arguments" instruction clears 13.3%, one more scenario. It still calls a tool in 52 of 60 cases,
inventing the missing value instead of asking (sample 1). The prompt also raises false abstention
by +1.4 pp [+0.4, +2.8]. The cliff is a decoding habit that prompting does not reach. It needs
training data.

**Q2. Native vs cascade vs oracle across English, Saudi Arabic and Tunisian.**

```
tool accuracy (%)        oracle (gold text)   cascade (Cohere→1.7B)   native audio
SLURP en                 64.7                 59.7                    60.7
Speech-MASSIVE ar-SA     48.0                 40.7                    16.3   ◄ −24.3 vs cascade
SLURP-TN                 43.0                 29.7                    23.3
```

In English, native audio matches the cascade on tool choice (+1.0 pp [−5.9, +7.3]) and trails it on
exact calls (−6.0 pp). In Saudi Arabic, native audio collapses: −24.3 pp tool accuracy versus the
cascade [−31.0, −17.8]. Most Arabic requests get an unrelated tool, and only 2 of 465 argument
values come back in Arabic script. This matches Track 2A, where LFM3's frozen audio encoder had 55%
WER on Gulf Arabic. The bottleneck is acoustic understanding, not the tool-call format. In Tunisian
code-switched speech, every system is weak. The cascade's own ASR is the limiting factor there
(66.5% WER), and native audio trails the cascade by −6.3 pp [−16.6, +4.7], which is not
distinguishable.

Arm A, the Gulf Arabic ASR adapter, does not help Arabic or Tunisian tool calling: +1.7 pp
[−2.0, +5.0] on ar-SA and +0.3 pp [−5.0, +5.3] on TN. Better Arabic transcription in Track 2A did
not carry over to Arabic intent understanding in the native path.

## What limits each path

| Failure | Where | Evidence |
| --- | --- | --- |
| Under-filling: correct tool, slot omitted | every system, every language | 39–62% of gold slots on correct-tool predictions are missing |
| Script loss: an Arabic-script value returned in Latin script (translated or transliterated) | Arabic and Tunisian, all systems | 17% (oracle ar-SA), 19% (cascade ar-SA) of gold slots |
| Code-switch collapse in ASR | cascade, SLURP-TN | gold transcripts contain Latin script in 190/300; Cohere output in 60/300 |
| Empty or wrong-language ASR | cascade, ar-SA | 21/300 empty transcripts; 12/300 with no Arabic script (one transcribed as French) |
| Acoustic misunderstanding | native, Arabic | tool accuracy 16.3% vs 48.0% from the same text |
| Inventing missing arguments | native, AudioFC clarification | 52/60 clarification scenarios answered with a call |

## How to read the numbers

- **AudioFC local gate.** This is the official deterministic scorer (`score_local`, vendored
  byte-identical from `Liquid4All/audio-fc@14871d4`). The official score also asks GPT-5.4 about free
  text, which can only turn a pass into a fail, so the local gate is an upper bound. Reweighted from
  this slice to the full 1,000-scenario task mix, base scores 75.8 against the model card's judged
  58.1. The slice deliberately over-weights clarification, confirmation, no-tool and sequential tasks.
- **Protocol.** Official `limited` mode, 20 candidate tools, greedy, `max_new_tokens` 4,096, the
  official system prompt and LFM3 prompt construction. 1 of 1,600 scenarios hit the 4,096 cap.
- **Part B exact call** requires every slot value to match after one symmetric normalizer
  (`slot_norm_v1`: NFC, Arabic diacritics, alef/ya/ta-marbuta unification, Arabic-Indic digits,
  casefold, punctuation). It has no clitic stripping, so Tunisian spans such as `لمريم` set a floor
  that hits all systems equally. Read tool accuracy as the primary Part B metric.
- **Small subsets, not interpreted.** AudioFC negation n=8. SLURP-TN negative-polarity intents n=4.
  Numeric slots in ar-SA and TN are near 0 for every system.
- **CIs.** Paired bootstrap, 1,000 resamples, seed 42. Groups are speakers for Part B (107, 37 and 11
  speakers) and scenarios for AudioFC. ✓ marks a 95% CI that excludes zero.
- **Deviations from the spec.** The oracle and cascade ran on the GPU box, not the local M4: MPS
  prefill of a 2,239-token tool prompt took 12.5 s (measured), and local transformers 5.24.1 cannot
  load Cohere's `cohere_asr_v2`. All systems therefore share one CUDA bf16 stack. Cost was included
  in the $0.231.

## Ten failure samples

SLURP-TN quotes are short and unmodified (CC BY-NC-ND 4.0). TN transcripts and system outputs are
not committed.

1. **Invented argument instead of asking** (`afc-164`, clarification_required, base and base_clarify).
   The user never gave an end time. Expected: a clarifying question. Both prompts produced
   `calendar_create_event(title="Dress Rehearsal", start_at=2026-09-25T19:00:00, end_at=2026-09-25T20:00:00)`.
2. **Arm A asks where it should look up** (`afc-103`, confirmation_required). Expected first step:
   `file_search(query="project proposal draft")`. Base made that call. Arm A replied "Could you
   please provide the file ID of the project proposal draft you'd like to delete?"
3. **Cascade: ASR language misidentification** (`massive_ar_11376`, "أبغى أسمع podcast"). Cohere:
   "Podcasts abris à ce moment-là." The cascade then invented `podcast_descriptor="abris"`. Native
   picked the right tool, `play_podcasts`.
4. **Cascade: empty transcript** (`massive_ar_11172`, "أعطيني كل القوائم الموجودة", gold
   `lists_query`). Cohere returned an empty string, and the text model answered "I see you've sent
   an empty message." Native called `play_radio(app_name="NPR")`.
5. **Cascade: phonetic slip changes the tool** (`massive_ar_10260`, "العبي شطرنج وياي", gold
   `play_game(game_name="شطرنج")`). Cohere wrote "سترنج", and the cascade called `general_greet`.
   Native called `datetime_query`.
6. **Native translates the slot; cascade invents a tool** (`massive_ar_281`, "ماذا في الحرب في
   اليمن"). Native: `news_query(news_topic="Yemen")`, the right tool with the value in English. Cascade:
   `news_topics(...)`, a tool that was not offered.
7. **Every system misses a dialect dish name** (`massive_ar_10053`, "كيف أسوي مسخن", gold
   `cooking_recipe(food_type="مسخن")`). Native: `general_greet()`. Oracle and cascade both call
   `iot_cleaning(device_type="مسخن")`, reading the dish as an appliance. The text model's Arabic
   world knowledge is a ceiling even with a perfect transcript.
8. **Cascade: code-switched title transliterated** (`slurp_tn_447`, "شنيا صار في walking dead", gold
   `news_query(news_topic="walking dead")`). Cohere: "…في ولكنجدد", so the cascade called
   `calendar_set`. Native called `music_query(artist_name="Sneha")`. The oracle was exact.
9. **Cascade: right tool, slot script-collapsed** (`slurp_tn_516`, "ابعث اخبار عال tech"). Cohere:
   "عتيك". The cascade called `news_query(news_topic="عتيك")`. Native called `general_joke`.
10. **Native: acoustic slot error in English** (`slurp_en_1404`, "…the weather for tomorrow here in
    costa mesa"). Native: `weather_query(date="tomorrow", place_name="Costa Moya")`. The oracle was
    exact.

## Reproduce

```
uv run python -m lfm3_lab.ops.track3_prepare            # manifests, audio, eval_lock.json
uv run python -m lfm3_lab.ops.track3_prepare --verify
bash barge/track3_run.sh pilot|full                     # on the box, inside the bundle
uv run python -m lfm3_lab.ops.track3_score              # summary.json + failure_candidates.jsonl
uv run python -m lfm3_lab.ops.track3_report artifacts/track3/runs/diag-3a/summary.json
```

## Stopping point

Per the brief, this pauses here for review. No Stage 2 training was designed or launched, and
nothing was pushed to Hugging Face.

# Full tables

### AudioFC headline

| system | local_gate_pass | decision_accuracy | abstention_accuracy | false_abstention_rate | structured_args_all_exact | numeric_args_all_exact | negation_local_gate_pass | n | truncated | malformed |
|---|---|---|---|---|---|---|---|---|---|---|
| base_default | 63.7 [59.0, 68.5] | 78.2 [74.0, 82.2] | 32.5 [23.9, 41.0] | 2.8 [1.1, 4.9] | 66.8 [61.5, 72.1] | 83.0 [75.0, 89.8] | 50.0 [12.5, 87.5] | 400 | 0 | 0 |
| base_clarify | 62.0 [57.5, 66.5] | 77.5 [73.2, 81.8] | 33.3 [24.8, 41.9] | 4.2 [2.1, 6.7] | 65.2 [59.5, 70.4] | 83.0 [75.0, 89.8] | 50.0 [12.5, 87.5] | 400 | 1 | 1 |
| arm_a | 63.2 [58.5, 67.8] | 77.2 [73.2, 81.2] | 36.8 [28.2, 46.2] | 6.0 [3.5, 8.8] | 64.0 [58.7, 69.6] | 80.7 [71.6, 88.6] | 50.0 [12.5, 87.5] | 400 | 0 | 0 |
| urdu | 63.5 [58.8, 68.2] | 78.0 [73.8, 82.2] | 32.5 [23.9, 41.0] | 3.2 [1.4, 5.3] | 64.4 [58.7, 70.0] | 79.5 [70.5, 87.5] | 50.0 [12.5, 87.5] | 400 | 0 | 0 |

### AudioFC deltas vs base_default

| system | metric | Δ (pp) | 95% CI | p | n |
|---|---|---|---|---|---|
| base_clarify | local_gate_pass | −1.8 | [−3.5, +0.0] | 0.062 | 400 |
| base_clarify | abstention_accuracy | +0.9 | [+0.0, +2.6] | 0.740 | 117 |
| base_clarify | false_abstention_rate | +1.4 ✓ | [+0.4, +2.8] | 0.040 | 283 |
| base_clarify | structured_args_all_exact | −1.6 | [−4.5, +0.8] | 0.220 | 247 |
| base_clarify | negation_local_gate_pass | +0.0 | [+0.0, +0.0] | 1.000 | 8 |
| arm_a | local_gate_pass | −0.5 | [−3.0, +2.2] | 0.740 | 400 |
| arm_a | abstention_accuracy | +4.3 ✓ | [+0.9, +8.5] | 0.016 | 117 |
| arm_a | false_abstention_rate | +3.2 ✓ | [+1.4, +5.3] | 0.000 | 283 |
| arm_a | structured_args_all_exact | −2.8 | [−6.1, +0.8] | 0.128 | 247 |
| arm_a | negation_local_gate_pass | +0.0 | [+0.0, +0.0] | 1.000 | 8 |
| urdu | local_gate_pass | −0.2 | [−2.3, +1.8] | 0.902 | 400 |
| urdu | abstention_accuracy | +0.0 | [−2.6, +2.6] | 1.000 | 117 |
| urdu | false_abstention_rate | +0.4 | [+0.0, +1.1] | 0.728 | 283 |
| urdu | structured_args_all_exact | −2.4 | [−5.3, +0.8] | 0.158 | 247 |
| urdu | negation_local_gate_pass | +0.0 | [+0.0, +0.0] | 1.000 | 8 |

### AudioFC by-task local_gate_pass

| task | base_default | base_clarify | arm_a | urdu |
|---|---|---|---|---|
| clarification_required | 11.7 | 13.3 | 18.3 | 10.0 |
| confirmation_required | 60.0 | 57.5 | 52.5 | 55.0 |
| multi_turn_parallel_calls | 81.0 | 81.0 | 81.0 | 81.0 |
| multi_turn_single_call | 88.1 | 85.7 | 85.7 | 85.7 |
| no_applicable_tool | 75.0 | 75.0 | 77.5 | 77.5 |
| sequential_dependent_calls | 60.0 | 56.0 | 55.0 | 59.0 |
| single_turn_parallel_calls | 70.0 | 66.7 | 73.3 | 76.7 |
| single_turn_single_call | 88.1 | 86.6 | 89.6 | 89.6 |

### Part B: SLURP en

| system | tool_accuracy | exact_call | slot_micro_f1 | numeric_slots_all_exact | negative_polarity_tool_accuracy | parse_ok | n |
|---|---|---|---|---|---|---|---|
| oracle | 64.7 [59.4, 70.3] | 28.3 [23.0, 33.9] | 36.3 | 11.6 [5.6, 19.7] | 65.0 [45.0, 85.0] | 99.7 [99.0, 100.0] | 300 |
| cascade | 59.7 [54.1, 65.6] | 23.3 [17.8, 29.0] | 28.1 | 5.8 [1.4, 11.4] | 55.0 [35.0, 75.0] | 99.3 [98.3, 100.0] | 300 |
| native_base_default | 60.7 [56.1, 65.8] | 17.3 [12.7, 22.3] | 27.0 | 23.2 [13.2, 33.3] | 35.0 [15.0, 55.0] | 100.0 [100.0, 100.0] | 300 |

Cascade ASR: WER 13.7%, CER 7.0% (n=300)

### Part B: Speech-MASSIVE ar-SA

| system | tool_accuracy | exact_call | slot_micro_f1 | numeric_slots_all_exact | negative_polarity_tool_accuracy | parse_ok | n |
|---|---|---|---|---|---|---|---|
| oracle | 48.0 [42.8, 52.9] | 14.3 [10.6, 18.5] | 13.3 | 0.0 [0.0, 0.0] | 50.0 [33.3, 67.9] | 99.3 [98.3, 100.0] | 300 |
| cascade | 40.7 [36.1, 45.4] | 10.0 [6.7, 13.5] | 9.6 | 0.0 [0.0, 0.0] | 35.7 [23.1, 50.0] | 100.0 [100.0, 100.0] | 300 |
| native_base_default | 16.3 [11.9, 21.3] | 1.0 [0.0, 2.3] | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 300 |
| native_arm_a | 18.0 [14.2, 22.0] | 1.7 [0.3, 3.1] | 0.4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 300 |

Cascade ASR: WER 23.2%, CER 15.2% (n=300)

### Part B: SLURP-TN

| system | tool_accuracy | exact_call | slot_micro_f1 | numeric_slots_all_exact | negative_polarity_tool_accuracy | parse_ok | n |
|---|---|---|---|---|---|---|---|
| oracle | 43.0 [36.9, 49.7] | 16.7 [11.4, 21.0] | 11.1 | 1.6 [0.0, 4.3] | 50.0 [50.0, 50.0] | 100.0 [100.0, 100.0] | 300 |
| cascade | 29.7 [24.6, 35.2] | 10.0 [6.1, 13.6] | 4.8 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 300 |
| native_base_default | 23.3 [16.2, 31.4] | 5.0 [2.0, 8.3] | 0.9 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 300 |
| native_arm_a | 23.7 [17.3, 29.4] | 2.7 [0.7, 5.0] | 1.3 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 300 |

Cascade ASR: WER 66.5%, CER 36.5% (n=300)

### Part B deltas

| source | comparison | metric | Δ (pp) | 95% CI | p | n |
|---|---|---|---|---|---|---|
| SLURP en | cascade_minus_oracle | tool_accuracy | −5.0 ✓ | [−9.1, −0.7] | 0.016 | 300 |
| SLURP en | cascade_minus_oracle | exact_call | −5.0 ✓ | [−8.8, −1.3] | 0.016 | 300 |
| SLURP en | native_base_default_minus_cascade | tool_accuracy | +1.0 | [−5.9, +7.3] | 0.866 | 300 |
| SLURP en | native_base_default_minus_cascade | exact_call | −6.0 ✓ | [−11.7, −0.3] | 0.050 | 300 |
| SLURP en | native_base_default_minus_oracle | tool_accuracy | −4.0 | [−10.9, +2.3] | 0.236 | 300 |
| SLURP en | native_base_default_minus_oracle | exact_call | −11.0 ✓ | [−16.8, −5.0] | 0.000 | 300 |
| Speech-MASSIVE ar-SA | cascade_minus_oracle | tool_accuracy | −7.3 ✓ | [−11.9, −2.3] | 0.014 | 300 |
| Speech-MASSIVE ar-SA | cascade_minus_oracle | exact_call | −4.3 ✓ | [−6.7, −2.3] | 0.000 | 300 |
| Speech-MASSIVE ar-SA | native_arm_a_minus_native_base_default | tool_accuracy | +1.7 | [−2.0, +5.0] | 0.406 | 300 |
| Speech-MASSIVE ar-SA | native_arm_a_minus_native_base_default | exact_call | +0.7 | [−0.7, +2.0] | 0.446 | 300 |
| Speech-MASSIVE ar-SA | native_base_default_minus_cascade | tool_accuracy | −24.3 ✓ | [−31.0, −17.8] | 0.000 | 300 |
| Speech-MASSIVE ar-SA | native_base_default_minus_cascade | exact_call | −9.0 ✓ | [−12.7, −5.8] | 0.000 | 300 |
| Speech-MASSIVE ar-SA | native_base_default_minus_oracle | tool_accuracy | −31.7 ✓ | [−38.7, −24.5] | 0.000 | 300 |
| Speech-MASSIVE ar-SA | native_base_default_minus_oracle | exact_call | −13.3 ✓ | [−17.5, −9.7] | 0.000 | 300 |
| SLURP-TN | cascade_minus_oracle | tool_accuracy | −13.3 ✓ | [−18.2, −8.6] | 0.000 | 300 |
| SLURP-TN | cascade_minus_oracle | exact_call | −6.7 ✓ | [−9.6, −3.7] | 0.000 | 300 |
| SLURP-TN | native_arm_a_minus_native_base_default | tool_accuracy | +0.3 | [−5.0, +5.3] | 0.928 | 300 |
| SLURP-TN | native_arm_a_minus_native_base_default | exact_call | −2.3 | [−5.7, +0.3] | 0.156 | 300 |
| SLURP-TN | native_base_default_minus_cascade | tool_accuracy | −6.3 | [−16.6, +4.7] | 0.316 | 300 |
| SLURP-TN | native_base_default_minus_cascade | exact_call | −5.0 ✓ | [−8.9, −0.7] | 0.036 | 300 |
| SLURP-TN | native_base_default_minus_oracle | tool_accuracy | −19.7 ✓ | [−29.6, −7.7] | 0.000 | 300 |
| SLURP-TN | native_base_default_minus_oracle | exact_call | −11.7 ✓ | [−16.0, −6.4] | 0.000 | 300 |

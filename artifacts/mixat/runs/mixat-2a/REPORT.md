# LFM3-Audio-2B Track 2A Experiment Report — Gulf Arabic–English Code-Switching (`sqrk/mixat-tri`)

## Provenance & Integrity Locks

- **Model**: `LiquidAI/LFM3-Audio-2B` @ `58b8831d765fdb2e68e67595b0ff638616c7f8ce`
- **Dataset**: `sqrk/mixat-tri` (CC BY-NC-SA 4.0, research-only; corrected HF `transcript` column, brackets stripped symmetrically via `ar_en_cs_v1`)
- **System Prompt**: `"Perform ASR."` uniformly across all training and evaluation clips (zero language hints)
- **Git Commit (codebase)**: `65d7460`
- **Normalizer SHA-256** (`src/lfm3_lab/data/normalize.py`): `7607c0e02dd8318484cbd1360488c1b301bf7faa99abe0da15bdd12811b51f0a`
- **Metrics SHA-256** (`src/lfm3_lab/eval/metrics.py`): `a857f941da71471162a662fc227be331157e7595b9fb9e7d32111668c25dfb82`
- **Locked Test Manifest** (`artifacts/mixat/manifests/mixat_p2_test.jsonl`): `1fe93be501dadd3c6ab4fa734c55e20df1146ed2fb63a7b8bb80c2bb6270b184`
- **Splits & QA Audit**: `5,091 / 5,091` unique raw-byte `audio_sha256` hashes, `0` cross-split duplicates or speaker overlap:
  - Part 1 (`mixat_p1_train.jsonl`): `3,533` utterances (`8.59 h`, `56,862` words, `1,269` CS = `35.9%`)
  - Part 2 (`mixat_p2_test.jsonl`): `1,558` utterances (`5.71 h`, `40,405` words, `801` CS = `51.4%`, `3,829` switch-point tokens)
- **Single-Speaker Evaluation Caveat**: Mixat Part 2 (`ThinkWithHessa`) consists of a **single female Emirati speaker**. Consequently, speaker-grouped bootstrap resampling would collapse to a degenerate single cluster (`n_groups = 1`); all Mixat Part 2 95% confidence intervals and paired bootstrap p-values are therefore computed at the **utterance level** (`n_resamples = 1000`, `seed = 42`). Retention benchmarks (`FLEURS ar_eg` and `LibriSpeech test-clean`) are multi-speaker and use **speaker-grouped** 95% bootstrap CIs.

## Controlled 2-Way Ablation Setup

Both arms share identical seed (`42`), data order (`DeterministicLazyBatchStream`), batch size (`2 × 8 = 16`), schedule (`2` epochs = `440` steps), greedy `bs=1` decoding (`"Perform ASR."`), and `rtx4000ada` hardware, with `audio_encoder` and `depth_decoder` strictly frozen (`0` trainable parameters verified on saved checkpoints):

- **Arm A (`mixat-2a-frozen-proj`)**: `lm_lora` (`284` tensors, `15,747,840` params, `r=16, alpha=32, lr=2e-4`); `audio_projector` strictly frozen (`0` params). Final train loss `0.8187`, peak VRAM `8.23 GB`.
- **Arm B (`mixat-2a-unfrozen-proj`)**: `lm_lora` (`284` tensors, `15,747,840` params, `r=16, alpha=32, lr=2e-4`) + full-rank `audio_projector` (`6` tensors, `5,772,800` params, differential `lr=5e-5`). Final train loss `0.8041`, peak VRAM `8.28 GB`.

## Primary Results — Mixat Part 2 (`1,558` clips / `40,405` words, `ar_en_cs_v1`)

| Model | Overall WER (95% utt CI) | CER | CS-only WER (`801` utt) | Mono-Ar WER (`757` utt) | SWER (`3,829` tok) | Script-Collapse (`801` CS) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `LFM3-Audio-2B` (zero-shot base) | `104.47%` `[100.18, 109.46]` | `74.49%` | `110.59%` `[103.89, 117.72]` | `97.31%` | `156.52%` (`5,993`) | `62.42%` (`438` Lat / `62` Ar) |
| `CohereLabs/cohere-transcribe-2.0-nano` (`450M`, auto-lang) | **`17.27%`** `[16.68, 17.93]` | **`6.74%`** | **`19.84%`** `[19.03, 20.70]` | **`14.26%`** | **`38.08%`** (`1,458`) | `45.94%` (`365` Ar / `3` Lat) |
| **`LFM3-Audio-2B` Arm A (Frozen Projector)** | `55.37%` `[54.16, 56.60]` | `32.91%` | `55.41%` `[53.51, 57.11]` | `55.32%` | **`49.52%`** (`1,896`) | **`22.10%`** (`177` Ar / `0` Lat) |
| **`LFM3-Audio-2B` Arm B (Unfrozen Projector, `lr=5e-5`)** | `54.82%` `[53.57, 56.14]` | `32.75%` | `54.20%` `[52.49, 55.89]` | `55.55%` | `49.80%` (`1,907`) | `24.22%` (`193` Ar / `1` empty) |

### Paired Utterance-Level Bootstrap (`Arm B − Arm A`, `n_resamples = 1000`, `seed = 42`)

| Metric | Arm A (Frozen) | Arm B (Unfrozen) | Paired Δ (`B − A`) | 95% Bootstrap CI | p-value | Verdict |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Overall WER (`1,558` utt) | `55.37%` | `54.82%` | `-0.55 pp` | `[-1.56, +0.52]` | `0.1490` | Null (not significant) |
| CS-only WER (`801` utt) | `55.41%` | `54.20%` | `-1.21 pp` | `[-2.53, +0.02]` | `0.0290` | Marginal improvement |
| Mono-Arabic WER (`757` utt) | `55.32%` | `55.55%` | `+0.23 pp` | `[-1.28, +1.86]` | `0.4240` | Null (tie) |
| Switch-Point WER (`SWER`) | `49.52%` | `49.80%` | `+0.29 pp` | `[-1.55, +2.01]` | `0.3480` | Null (no switch-point gain) |
| Script-Collapse Rate (`801` CS) | **`22.10%`** | `24.22%` | `+2.12 pp` | `[-0.00, +4.37]` | `0.0340` | Worse collapse when unfrozen |

## Retention Audit — English (`LibriSpeech test-clean[:500]`) & Egyptian Arabic (`FLEURS ar_eg`, `416` utt)

All retention CIs and paired deltas are **speaker-grouped** (`n_resamples = 1000`, `seed = 42`):

| Benchmark | Base Zero-Shot | Arm A (Frozen Proj) | Arm B (Unfrozen Proj) | Arm A − Base (p) | Arm B − Base (p) | Arm B − Arm A (p) |
| --- | --- | --- | --- | --- | --- | --- |
| **LibriSpeech `test-clean[:500]` (EN, `en_v1`, `9,915` w)** | `2.11%` `[1.53, 2.84]` (CER `0.83%`) | **`2.66%`** `[2.13, 3.31]` (CER `0.83%`) | `2.92%` `[2.28, 3.72]` (CER `0.88%`) | `+0.55 pp` (`p=0.0000`) | `+0.82 pp` (`p=0.0000`) | `+0.26 pp` `[-0.08, +0.58]` (`p=0.0660`) |
| **FLEURS `ar_eg` test (`ar_v1`, `416` utt / `7,623` w)** | `66.61%` `[64.32, 68.96]` (CER `33.19%`) | `77.46%` `[75.21, 79.61]` (CER `33.49%`) | **`75.85%`** `[73.58, 78.01]` (CER **`32.20%`**) | `+10.85 pp` (`p=0.0000`) | `+9.24 pp` (`p=0.0000`) | **`-1.61 pp`** `[-2.85, -0.40]` (`p=0.0020`) |

## Key Scientific Findings

1. **Mid-sentence Arabic–English switching is predominantly a decoder/LM problem, not a projector bottleneck**: Freezing `audio_encoder + audio_projector + depth_decoder` and training only LM LoRA (`Arm A`) slashes Mixat overall WER by **`-49.10 pp`** (`104.47% → 55.37%`), Switch-Point WER by **`-107.00 pp`** (`156.52% → 49.52%`), and Script-Collapse Rate from **`62.42% → 22.10%`**. Unfreezing `audio_projector` (`Arm B`, `+5.77M` params at `5e-5`) yields no statistically significant overall WER gain (`-0.55 pp, p=0.149`), no SWER gain (`+0.29 pp, p=0.348`), and slightly worse script collapse (`+2.12 pp, p=0.034`).
2. **Commercial ASR comparator exposes an acoustic vs. script-switching trade-off**: `CohereLabs/cohere-transcribe-2.0-nano` (`450M`) dominates Gulf Arabic acoustics (**`17.27%` overall / `14.26%` mono-Arabic WER**), showing how much acoustic headroom remains behind LFM3's frozen audio encoder (`55.37%`). Yet Cohere's utterance-level language routing collapses **`45.94%` (`368/801`)** of CS utterances to single-script Arabic transliterations (`SWER = 38.08%`, >2× its overall WER)—whereas 8.6h of LM-only LoRA on LFM3 cuts Script-Collapse Rate to **`22.10%` (less than half)**.
3. **Retention asymmetry between Arm A and Arm B**:
   - **English (`LibriSpeech test-clean[:500]`)**: Arm A holds English **rock-solid** (`2.11% → 2.66%`, `+0.55 pp`), while Arm B drifts slightly higher (`2.92%`, `B − A = +0.26 pp`, `p=0.0660`).
   - **Egyptian Arabic (`FLEURS ar_eg`)**: Both arms shift `+9–11 pp` WER due to Gulf dialectal word-splitting/orthography while keeping CER near baseline (`33.19%` base vs. `33.49%` Arm A vs. **`32.20%` Arm B**), with Arm B actually slightly *better* on Egyptian Arabic than Arm A (`-1.61 pp`, `p=0.0020`), suggesting projector adaptation absorbs some cross-dialect Arabic acoustic shift at the cost of a small English drift and slightly higher CS script collapse.

## Qualitative Examples

### Where Arm A/B Preserve English Switches While `cohere-transcribe-2.0-nano` Collapses to Arabic-Only

| ID | Normalized Reference | Cohere Transcribe 2 Nano (Collapsed) | Arm A (Frozen Proj) | Arm B (Unfrozen Proj) |
| --- | --- | --- | --- | --- |
| `mixat_p2_s00__ThinkWithHessa_10_18_212753_223699` | بس only if you knew the power of your mind and the knowledge your soul carries | But only if you knew the power of your mind and the knowledge your soul carries. | بس only if you knew the power of your mind and the knowledge your soul carries | بس only if you knew the power of your mind and the knowledge your soul carries |
| `mixat_p2_s02__ThinkWithHessa_13_4_19802_27006` | موضوع اليوم as you can see as you can read بنتكلم عن العلاقات | موضوع اليوم عادي يكن سي عادي يكن ريد بنتكلم عن العلاقات | موضوع اليوم as you can see as you can read بنتكلم عن الاغط | موظوف اليوم as you can see as you can read بنتكلم عن الاغط |
| `mixat_p2_s07__ThinkWithHessa_8_70_765494_776358` | مستحيل اني انا اقدر اسويها الا لو انا كنت مهتمه وايد بالدائره مالتي بال circle مالي | مستحيل إني أنا أقدر أسويها إلا لو أنا كنت مهتمة وايد بالدائرة مالتي بالسيركل مالي | مستحيل اني انا اقدر اسويها الا لو انا كنت محتم وايد بدايره مالتي بال circle مالي | مستحيل اني انا اقدر اسوي ها الا لو انا كنت محتمه وايد بدائيره ماليه بال circle ماليه |
| `mixat_p2_s06__ThinkWithHessa_7_31_390435_401258` | هل انا اقدر اجود ال team اللي عندي الناس اللي بيكونون تحتي حتي لو كان موظف واحد حتي لو يعني كان لل business مالي شي صغير بدايه | هل أنا أقدر أقود التيم اللي عندي الناس اللي بيكونون تحتي حتى لو كان موظف واحد حتى لو يعني كان البزنس مالي شي صغير بداية | حالي انا اقدر اجود ال team اللي عندي الناس اللي بيكونون تحتي حتي لو كان موظف واحد حتي لو يعني كان ال business small شي صغير بدايه تن | حال انا اقدر اقوي ال team اللي عندي الناس اللي بيكونوا تحتي حتي لو كان موظف واحد حتي لو يعني كان ال business small شي صغير بدايه تن |
| `mixat_p2_s00__ThinkWithHessa_10_82_957268_968450` | لكن حان الوقت okay ان اي حد يسمع هذا ال podcast علي الاقل علي الاقل ان يعني يشك في هذا الكلام ويشك في هذا المنطق | لكن حان الوقت أوكي أن أي حد يسمع هذا البودكاست على الأقل على الأقل أنه يعني يشك في هذا الكلام ويشك في هذا المنطق | لكن نحن الوقت okay انا اي حد يسمع هذا ال podcast علي الاقل علي الاقل انا يعني يشك في هذا الكلام ويشك في هذا المنت | لكن نحن الوقت okay انا اي حد يسمع هذا ال podcast علي الاقل علي الاقل اني يعني يشك في هذا الكلام ويشك في هذا المنطنه |

### Largest Arm B Wins vs. Arm A (on Mixat Part 2 CS)

| ID | Normalized Reference | Arm A (Frozen) | Arm B (Unfrozen) | Δ WER |
| --- | --- | --- | --- | ---: |
| `mixat_p2_s05__ThinkWithHessa_4_80_994789_1010173` | وانا بسعي لاستقبله الخير ونفس الشي مع كل البدايات rituals عندي ritual حق بدايه سنه يديده عندي ritual حق بدايه شهر يديد عندي ritual حق بدايه يوم | ونبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي نبغي ن (319%) | ونبغي سهلي استرجاعه في الخير ونفس الشي معاكل البدايه ريت شواز عندي ريت شو الاجهه بدايه سنيديه عندي ريت شو الاجهه بدايه شهر يديد عندي ريت شو الاجهه بدايه يوم (70%) | `-248.1 pp` |
| `mixat_p2_s02__ThinkWithHessa_14_139_1411829_1426116` | طريقه ثانيه اطلع جيمه هالايام في الجامعه مش بس اني انا والله احضر الكلاسات وادرس واستوي يعني اكل الكتاب لا okay هاي طريقه حلوه جميله okay amazing | بريك الله (100%) | بريك اثانيي اتل العجيه متي اليوم في الجامعه مش بس اني انا والله احضر لك الازات وادرس واستوي يعني اكل اكتاب لا okay هاي طريقه حل واجيمي لا okay amazing (44%) | `-55.6 pp` |
| `mixat_p2_s07__ThinkWithHessa_9_73_1107177_1119185` | وانا يعني علي الشبريه او السرير okay يعني موب في كامل وعيي بس اسمع شفت شخصيه ما شفتها في حياتي | وانا يعني علي (85%) | وانا علي الشبريا او السرير okey مو في كامل وايد بس اسمع شفت شخصيه ما شفتها في حياتي (30%) | `-55.0 pp` |

### Largest Arm A Wins vs. Arm B (on Mixat Part 2 CS)

| ID | Normalized Reference | Arm A (Frozen) | Arm B (Unfrozen) | Δ WER |
| --- | --- | --- | --- | ---: |
| `mixat_p2_s04__ThinkWithHessa_1_13_122611_131788` | تعتمد علي البيئه وتعتمد علي ال genes الجينات وهاي الساعه تتبعها كل خليه وكل ذره في الجسم | تأثمن علي البيهه وتأثمن علي الجينز الجينات وهاي الساعه تتتبعها كل خليه وكل ضره في الجسم (41%) | تأثير من خلال البيئه وتأثير من خلال (100%) | `+58.8 pp` |
| `mixat_p2_s04__ThinkWithHessa_3_29_391428_406255` | فالواحد لو يبغي شوي شوي بس يغير من نفسه يحازل يوزن يخلي عمره في توازن okay يبدا بالاتزان العطيفي لان هو الاساس | في الواحد لو يبغي شويه شويه بس يغير من نفسه يحاول يوزن يخلي عمره في توزن okey يبدا بالالتزام العاطفي لان هو الاساس (41%) | في الواحد لو يبغي (95%) | `+54.5 pp` |
| `mixat_p2_s07__ThinkWithHessa_8_86_978001_988446` | اذا هذا اذا هالناس ييوني okay يو استوي موقف اضطريت اني انا اشوف ها الناس او اضطريت اني انا اكون انحط في موقف صعب ما عليه | اذا هذا الناس يوني okey يو استوي موقع في الثرائتي اني انا اشوف الناس او الثرائتي اني انا كنت انحط في موقع صعب معلي (50%) | يظهر (100%) | `+50.0 pp` |

## Compute & Spend Ledger (Hard Cap: `$5.00`)

| Box | Stage | Verified Cost (USD) | Outcome |
| --- | --- | ---: | --- |
| `mixat-2a-sanity50` | `MIXAT_SANITY_50` | `$0.0289` | `ok` |
| `mixat-2a-base` | `MIXAT_BASELINE_FULL` | `$0.2516` | `ok` |
| `mixat-2a-arm-a` | `MIXAT_ARM_A_FROZEN_PROJ` | `$0.6696` | `ok` |
| `mixat-2a-arm-b` | `MIXAT_ARM_B_UNFROZEN_PROJ` | `$0.7620` | `ok` |
| `mixat-2a-ret-a` | `MIXAT_RETENTION_ARM_A` | `$0.0842` | `ok` |
| `mixat-2a-ret-b` | `MIXAT_RETENTION_ARM_B` | `$0.1428` | `ok` |
| **Total (6 Barge boxes + `$0.00` local M4 Cohere eval)** | **Track 2A Complete** | **`$1.9391`** | **`0` active boxes** |

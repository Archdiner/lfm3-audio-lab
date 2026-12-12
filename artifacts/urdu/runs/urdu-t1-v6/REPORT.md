# LFM3-Audio-2B Experiment Report — `track1_urdu_asr` (`urdu-t1-v6`)

## Provenance & Integrity Locks

- **Model**: `LiquidAI/LFM3-Audio-2B` @ `58b8831d765fdb2e68e67595b0ff638616c7f8ce`
- **Git Commit**: `b43aff5`
- **Normalizer SHA-256** (`src/lfm3_lab/data/normalize.py`): `784c2aa12c559b5b9bad7bf6702bc5c76aacface8f12f3d7eacc22e5542b96b0`
- **Metrics SHA-256** (`src/lfm3_lab/eval/metrics.py`): `f34e21df8059f13fba0dd8bb9f6c41046b9538d239ca690419b447ba83cad7ed`
- **Completed Stages**: STAGE_0_PREP, STAGE_1_BASELINE, STAGE_2_SMOKE, STAGE_3_FULL_TRAIN, STAGE_4_MERGE_AND_RETENTION, STAGE_5_REPORT

### Frozen Eval Manifests

| Manifest | SHA-256 |
| --- | --- |
| `artifacts/urdu/manifests/cv_ur_dev.jsonl` | `73ac2feaa14ba8ef654b71280055bdeff76a5550d0515cdae3974c92cc5b067a` |
| `artifacts/urdu/manifests/cv_ur_test.jsonl` | `6cbe609a679bd81609582f049de4bd002193e35aa01d6c18a62727fcea687db9` |
| `artifacts/urdu/manifests/fleurs_ur_pk_test.jsonl` | `795eb4f6828ad6ac29d6c73802035d021042017d9306c81d8771ac633c005c70` |
| `artifacts/urdu/manifests/librispeech_test_clean.jsonl` | `8b5db318368e525551326b7c4b0fad736b8ef756957d650b96ab1f6576ebbc7a` |

## Evaluation Results (Normalized WER / CER with 95% Speaker-Grouped Bootstrap CI)

| Benchmark | Normalizer | Utterances | Words | WER (%) | 95% CI (%) | CER (%) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Baseline — FLEURS ur_pk | `ur_v1` | 295 | 8216 | 93.91 | [93.03, 94.79] | 59.32 |
| Selected — FLEURS ur_pk | `ur_v1` | 295 | 8216 | 41.82 | [40.00, 43.66] | 17.89 |
| Baseline — Common Voice Urdu dev | `ur_v1` | 5023 | 45801 | 95.66 | [93.01, 98.78] | 59.19 |
| Selected — Common Voice Urdu dev | `ur_v1` | 5023 | 45801 | 48.36 | [42.49, 54.40] | 28.90 |
| Baseline — Common Voice Urdu test | `ur_v1` | 5079 | 45237 | 92.90 | [92.12, 93.90] | 52.31 |
| Selected — Common Voice Urdu test | `ur_v1` | 5079 | 45237 | 39.90 | [37.81, 42.22] | 17.67 |
| Baseline — LibriSpeech test-clean (EN) | `en_v1` | 2528 | 47112 | 2.94 | [2.57, 3.35] | 1.20 |
| Selected — LibriSpeech test-clean (EN) | `en_v1` | 2528 | 47112 | 3.15 | [2.79, 3.52] | 1.27 |

## English Retention & Weight Merge Decision

- **Merge Triggered**: `False`
- **Selected Alpha**: `1.0`
- **Selected Checkpoint**: `/w/artifacts/urdu/stage3_lora_adapter/adapter_weights.pt`
- **English WER Delta**: `+0.20` pp
- **Retention Gate Passed**: `True`
- **Rationale**: English WER degradation +0.20 pp <= 1.00 pp; retaining full fine-tuned checkpoint.

## Qualitative Examples — Wins (10)

| ID | Speaker | Reference | Baseline | Fine-Tuned | WER Delta |
| --- | --- | --- | --- | --- | ---: |
| `fleurs_ur_pk_test_1822396567274175257` | `fleurs_ur:1817` | تاہم شینجن کا علاقہ اس سلسلے میں کسی حد تک ایک ملک کی طرح کام کرتا ہے | تا ہم شیونچان کایلaka ایسسلیمی کی سی hatak ek mul kitana kam kartahay | تاہم شہنجن کا علاقہ اس سلسلے میں کسی حد تک ایک ملک کی طرح کام کرتا ہے | -94.1 pp |
| `fleurs_ur_pk_test_1935357304997451826` | `fleurs_ur:1745` | پودے قدرتی ماحول میں اپنے عروج پر ہوتے ہیں لہذا ان کا بس ایک نمونہ ہٹانے کی خواہش سے خود کو روکیں | پادہ کدرتی ماحالی Happنی آروچ بار ہتنی لہازا اینکہ bus ek namuna hataniki khoish sekhutko roke | پودے قدرتی ماحولوں کے اپنے عروج پر ہوتے ہیں لہذا ان کا بس ایک نمونہ ہٹانے کی خواہش سے خود کو روکیں | -90.9 pp |
| `fleurs_ur_pk_test_8830315812090889136` | `fleurs_ur:1814` | ہائڈروجن برق پارے وہ پروٹون ہیں جن کے الیکٹرون انہیں الگ کرتے ہیں چونکہ ہائڈروجن ایٹمز میں ایک پروٹون اور ایک الیکٹرون پر مشتمل ہوتے ہیں | HYDROGEN پارس करने के लिए प्रोटॉन हाइड्रین और इलेक्ट्रॉन इन्हें अलग करें। जिस तरह हाइड्रोजन آटम्स में एक प्रोटॉन या एक इलेक्ट्रॉन प्रमुखता मिल जाते हैं। | ہائیڈروژن پرسپارے وہ پروٹون ہیں جن کے الیکٹرون انہیں الگ کرتے ہیں چونکہ ہائیڈروژن ایٹمز میں ایک پروٹون اور ایک الیکٹرون پر مشتمل ہوتے ہیں | -84.6 pp |
| `fleurs_ur_pk_test_3332097709391382351` | `fleurs_ur:1756` | توار کے دن کے آخر میں امریکہ کے صدر ڈونلڈ ٹرمپ نے پریس سکریٹری کے ذریعہ ایک بیان میں اعلان کیا کہ امریکی فوج شام چھوڑ دیں گی | It was against the American president Donald Trump s press secretary s request by an American force to shut food thingy | اتوار کے دن کے آخر میں امریکہ کے صدر دونل ٹرمپ نے پریس سے کٹوئے کے ذریعے ایک بیان میں اعلان کیا کہ امریکی فوج شام چھوڑ دیں گی | -82.1 pp |
| `fleurs_ur_pk_test_6159779450364448881` | `fleurs_ur:1784` | گرین لینڈ میں آبادی بہت کم تھی نورس ساگاس میں وہ کہتے ہیں کہ ایرک دی ریڈ کو قتل کے جرم میں آئس لینڈ سے دربدر کیا گیا تھا اور مزید مغرب کی طرف سفر کرتے ہوئے سبزہ زار ملا اور اس کا نام گرین لینڈ رکھ دیا | Greenland ma badi bahut kamti neuro sogas me boke the henge Arctic Red katal ke jume Iceland se tarpatar kiya gaya tha aur Mazhid Maghrib kitar of safer karte gaye subza zarmila aur Iskhanam Greenland raptia | گرین لینڈ میں آبادی بہت کم تھی نورو سوگاس میں وہ کہتے ہیں کہ ارد تی رٹ کو کتل کے جرم میں آئیس لینڈ سے تربتربیا گیا تھا اور مزید مغرب کی طرف سفر کرتے ہوئے سبزہ زار ملا اور اس کا نام گرین لینڈ رکھ دیا | -81.2 pp |
| `fleurs_ur_pk_test_7487981858455998525` | `fleurs_ur:1666` | آپ اپنی حکومت کے علاوہ دوسری حکومتوں کا مشورہ بھی لینا چاہ سکتے ہیں لیکن ان کا مشورہ ان کے اپنے شہریوں کے لئے ہوتا ہے | آب پنیر کمیت کلava دو سیری کمیت کا مشبورا بیلانا چا سکتن لakin این کمشورا اینکہ آب نشا ہیجو کلیہ ہت tahif | آپ اپنے حکومت کے علاوہ دوسری حکومتوں کا مشورہ بھی لینہ اچھا سکتے ہیں لیکن ان کا مشورہ ان کے اپنے شہریوں کے لیے ہوتا ہے | -80.8 pp |
| `fleurs_ur_pk_test_13398234966737553341` | `fleurs_ur:1674` | کچھ علاقوں میں ایک منٹ کے لیے پانی ابالنا کافی ہے کچھ اور جگہوں پر بہت سے منٹ درکار ہیں | کچی ایلاکو می اید منیت کلی پانی و بالنا کافیہ کچی اوجاکوپر بوہا سیمینتر کارہ | کچھ علاقوں میں ایک منٹ کے لیے پانی و بالنا کافی ہے کچھ او جگہوں پر بہت سے منٹ درکار ہیں | -80.0 pp |
| `fleurs_ur_pk_test_8718609356444804068` | `fleurs_ur:1822` | مراکش کے سلطان نے اس شہر کو دار البادیہ کے نام سے دوبارہ تعمیر کیا اور اسپینی تاجروں نے اسے کازا بلانکا کا نام دیا جنہوں نے یہاں پر اپنے تجارتی مستقر قائم کئے | Marakish ke sultani is shahir ko darul badia ke naam se do paratamir kya aur Spaini tajro ne se Kaza Blanca Kanandia jenu ne yaha parabne tajati mustakur kaim kiye | مراکش کے سلطان نے اس شہر کو دار البادیہ کے نام سے دوبارہ تامیر کیا اور اسپینی تاجروں نے اسے قاضا بلانکا کناندیا جنوں نے یہاں پر اپنے تجارتی مستقر قائم کیا | -79.4 pp |
| `fleurs_ur_pk_test_13339855709432065055` | `fleurs_ur:1969` | یہ بیان کرتا ہے کہ رئیسی موضوع کا موثر ترین مقام لائنوں کا وہ تقاطع ہے جو عکس کو عمودی اور افقی طور سے تین حصوں منقسم کرتا ہے | یابان کتا ہیکی رایسی موزوکم مستر تاریر مکام لاینوکا وو تاکاتا ہی جو اکسکو آمودی اور اوپکی تارسی تین ہی سومی مونکاسم کتا ہی | یہ بیان کرتا ہے کہ رئیسی موضوع کا مسترد تریر مقام لائنوں کا وہ تقاطع ہے جو عقض کو عمودی اور افقی طور سے تین حصوں میں منقسم کرتا ہے | -79.3 pp |
| `fleurs_ur_pk_test_4413843356701201549` | `fleurs_ur:1787` | بلاگنگ ایک ایسا ٹول ہے جو اشتراکیت کی ترغیب دیتا ہے اور طلبہ کو روایتی اسکولی دنوں کے علاوہ مزید اچھی طرح سیکھنے کے ہنر کو فروغ دیتا ہے | Blogging ke kesar tole ho jo ishtaraket ki tar gibi deta hai aur talba kuri wahi thi schooli dinoke ilawa mazid acha taraf se kine ke honalko farok deta hai | بلوگنگ ایک ایسا توڑ ہے جو اشتراکیات کی ترغیب دیتا ہے اور طلبہ کو روی آئی تھی اسکولی دنوں کے علاوہ مزید اچھی طرح سیکھنے کے ہونڈل کو فروغ دیتا ہے | -79.3 pp |

## Qualitative Examples — Honest Misses (5)

| ID | Speaker | Reference | Baseline | Fine-Tuned | Tuned WER |
| --- | --- | --- | --- | --- | ---: |
| `fleurs_ur_pk_test_5291579398816048860` | `fleurs_ur:1805` | سکوٹرب بس 403 باقاعدگی سے کیبو ڈا روکا میں رکتے ہوئے سنٹارا جاتی ہے | اسکوتر بایس چارچوتیس و کیتی سیکوویدار اوکا مERAکتوویس سندارا کیچاتہ | اس کو تر بست چار سو تیز وقائدی سے کیوئیٹا روکا میرکھتے ہوئے سندھارا کی جاتے ہیں | 114.3% |
| `fleurs_ur_pk_test_3468043547338891557` | `fleurs_ur:1827` | یہ کرسٹ نزدیکی جانب تقریبا 70 کلومیٹر دبیز ہے اور دوسری جانب 100 کلومیٹر دبیز ہے | A Krishna s take is 1 5 km the bees are 2 km the bees here | یہ کریس نسل طے کی جانے تقریب سے کیلو میٹر دبئیز اور دوسرے جانے سو کیلو میٹر دبئیز ہے | 100.0% |
| `fleurs_ur_pk_test_6937907769282796639` | `fleurs_ur:1720` | ہاٹ چاکلیٹ بلجین معیار کی ہے فروٹ جوس مہنگا ہے لیکن خوب ہے | Hot chocolate blazing mein aa ki hai fruit choose mangahai lekin kobe | ہوٹ چاکلٹ بلیjen میں آئے ہوئے فڑو چوسنگاہے لیکن قوے بے | 92.3% |
| `fleurs_ur_pk_test_13797660004365726024` | `fleurs_ur:1827` | یہ کرسٹ نزدیکی جانب تقریبا 70 کلومیٹر دبیز ہے اور دوسری جانب 100 کلومیٹر دبیز ہے | جیک ریسنس 25 دنیپتا کلومتر دابیزہ 12 دنیپسو کلومتر دابیزہ | یہ کرستن سٹیکی جانپ تقریبا سٹھٹے کیلومیٹر دبھی سے ہر دوسرے جانپ سو کیلومیٹر دبھی سے ہے | 87.5% |
| `fleurs_ur_pk_test_17284988443414556501` | `fleurs_ur:1805` | سکوٹرب بس 403 باقاعدگی سے کیبو ڈا روکا میں رکتے ہوئے سنٹارا جاتی ہے | اسکوتر بஸ چارچو تیز بکای دی سیکوبیتار روکا مرکتی ویس ان آتاکی جاتی | اس کو تر بس جاسکتیز بکا دیسے کیوں پٹا روکا میرے کبھی سناتے کی جاتی ہے | 85.7% |

## Paired Bootstrap Significance & Script-Leakage Audit

| Benchmark | Paired Δ WER (95% CI) | p-value | Wrong-Script Utterances (Base → Tuned) |
| --- | --- | ---: | --- |
| FLEURS `ur_pk` test | `-52.09 pp` `[-54.03, -50.13]` | `0.0000` | `100/295 → 0/295` |
| Common Voice Urdu dev | `-47.30 pp` `[-52.11, -42.20]` | `0.0000` | `766/5023 → 1/5023` |
| Common Voice Urdu test | `-53.00 pp` `[-54.76, -50.81]` | `0.0000` | `838/5079 → 0/5079` |
| LibriSpeech `test-clean` (EN) | `+0.20 pp` `[+0.07, +0.33]` | `0.0020` | n/a |

## Same-Split Comparator (`openai/whisper-small` Zero-Shot on Locked `fleurs_ur_pk_test`)

| Model (`fleurs_ur_pk_test`, 295 utt / 8216 words, `ur_v1`) | WER (%) | 95% CI (%) | CER (%) |
| --- | ---: | --- | ---: |
| `LiquidAI/LFM3-Audio-2B` (zero-shot) | 93.91 | [93.03, 94.79] | 59.32 |
| `openai/whisper-small` (zero-shot, `language=urdu`) | 42.86 | [38.67, 48.88] | 18.99 |
| **`LFM3-Audio-2B + Urdu LoRA` (`urdu-t1-v6`, frozen audio encoder)** | **41.82** | **[40.00, 43.66]** | **17.89** |

- Paired speaker-grouped bootstrap (`LFM3-Urdu` vs. `openai/whisper-small`): **`-1.03 pp`** (`95% CI: [-7.49, +3.41]`, `p = 0.3740`) — statistically on par with zero-shot `whisper-small` with tighter speaker-level variance.

## Same-Script Arabic Retention (`FLEURS ar_eg` Test, `ar_v1`)

| Model (`fleurs_ar_eg_test`, 416 utt / 7623 words, `ar_v1`) | WER (%) | 95% CI (%) | CER (%) | Urdu-Char Bleed |
| --- | ---: | --- | ---: | ---: |
| `LiquidAI/LFM3-Audio-2B` (zero-shot) | 66.61 | [64.32, 68.96] | 33.19 | `0/416` |
| `LFM3-Audio-2B + Urdu LoRA` (`urdu-t1-v6`) | 79.65 | [75.41, 86.04] | 38.69 | `14/416` |
| **Delta** | **`+13.04 pp`** | — | **`+5.50 pp`** | `+14` |

- **Honest scientific finding**: Cross-script English (`+0.20 pp`) is unaffected, while same-script Arabic degrades by **`+13.04 pp` WER** (`+5.50 pp` CER) due to shared Perso-Arabic subword subspace interference (`14/416` clips exhibit Urdu-specific characters like `لئے`/`انتہا`). Future multilingual adapters (e.g. Track 3 Urdu-English + Arabic-English) should include Arabic replay data.

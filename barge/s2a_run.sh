#!/usr/bin/env bash
# s2a-3b/t4b box runner. Usage: s2a_run.sh pilot|train|eval|text_control|ar_canary|merge|b3_h2|t4b_pilot|t4b_train|t4b_eval|t4b_merge|t4b_canary.
set -euo pipefail
PHASE="${1:?phase required}"
W=/w; OUT="$W/out"; LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS" "$W/adapters/s2a" "$W/adapters/t4b"
cd "$W"
export PYTHONPATH="$W/src:$W/third_party/audio_fc" HF_HOME="$W/.cache/huggingface" TOKENIZERS_PARALLELISM=false
if [[ ! -f "$W/.deps_ok" ]]; then
  (apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev libsndfile1 ffmpeg >/dev/null) || true
  python3 -m pip install --no-cache-dir -q "transformers==5.27.1" "jinja2>=3.1.6,<4" "peft>=0.14,<1" \
    "accelerate>=1.1,<2" "huggingface-hub>=1.31,<3" "Brotli>=1.2.0" "soundfile>=0.12.1,<1" \
    "librosa>=0.10.2,<1" "soxr>=0.5,<2" "pydantic>=2.10,<3" "pyarrow>=18,<27" \
    "jsonschema>=4.23,<5" "rfc3339-validator>=0.1.4,<1" "safetensors>=0.4,<1" "openai>=1.60,<3" \
    "jiwer>=3.0.4,<5" "datasets>=3.2,<5"
  python3 -m pip uninstall -y -q torchvision torchaudio >/dev/null 2>&1 || true
  touch "$W/.deps_ok"
fi
python3 -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,torch.cuda.get_device_name(0))" | tee "$OUT/env.txt"
log() { echo "{\"t\":$(date +%s),\"event\":\"$1\"}" >> "$OUT/timeline.jsonl"; }
S2A=(python3 -m lfm3_lab.ops.s2a_stage --root "$W")
CTRL=(python3 -m lfm3_lab.ops.s2a_controls --root "$W")

fetch_audiofc_parquet() {
  python3 - <<'PY'
import hashlib, json
from huggingface_hub import hf_hub_download
lock = json.load(open("artifacts/track3/eval_lock.json"))
pin = next(u for u in lock["upstream_data"] if u["repo_id"] == "LiquidAI/audio-fc")
path = hf_hub_download(pin["repo_id"], pin["file"], repo_type="dataset", revision=pin["revision"])
assert hashlib.sha256(open(path, "rb").read()).hexdigest() == pin["sha256"]
print(path)
PY
}

case "$PHASE" in
  pilot)
    log start:pilot_train
    "${S2A[@]}" train --out "$OUT/pilot" --max-steps 4 > "$LOGS/pilot_train.log" 2>&1 || { log end:pilot_train:rc=1; exit 1; }
    log end:pilot_train:rc=0 ;;
  train)
    log start:train
    "${S2A[@]}" train --out "$OUT/train" > "$LOGS/train.log" 2>&1 || { log end:train:rc=1; exit 1; }
    cp "$OUT/train/s2a_weights/trainable_weights.pt" "$W/adapters/s2a/trainable_weights.pt"
    "${S2A[@]}" audit --out "$OUT/train" > "$OUT/train/audit.json"
    log end:train:rc=0 ;;
  eval)
    PARQUET=$(fetch_audiofc_parquet)
    SHARDS=$(python3 -c "import torch; gb = torch.cuda.get_device_properties(0).total_memory / 1024**3; print(3 if gb >= 22 else 2)")
    log "start:eval:shards=$SHARDS"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      "${S2A[@]}" eval --out "$OUT/raw" --audiofc-parquet "$PARQUET" --shard "$i" --num-shards "$SHARDS" > "$LOGS/eval.$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    log "end:eval:rc=$rc"
    (( rc == 0 )) || exit "$rc"
    log start:canary
    CAN=("${S2A[@]}" canary --out "$OUT/canary" --librispeech-manifest artifacts/urdu/manifests/librispeech_test_clean.jsonl --canary-n 500)
    rc=0
    "${CAN[@]}" --system base > "$LOGS/canary.base.log" 2>&1 || rc=1
    pids=()
    for sys in arm_a s2a; do "${CAN[@]}" --system "$sys" > "$LOGS/canary.$sys.log" 2>&1 & pids+=($!); done
    for p in "${pids[@]}"; do wait "$p" || rc=1; done
    log "end:canary:rc=$rc"
    (( rc == 0 )) || exit "$rc" ;;
  text_control)
    log start:text_control
    "${CTRL[@]}" text-control --out "$OUT/controls" --transcripts "$W/controls/train_transcripts.json" --asr-dir "$W/controls/asr" > "$LOGS/text_control.log" 2>&1 || { log end:text_control:rc=1; exit 1; }
    log end:text_control:rc=0 ;;
  ar_canary)
    log start:ar_canary
    "${CTRL[@]}" ar-canary --out "$OUT/canary" > "$LOGS/ar_canary.log" 2>&1 || { log end:ar_canary:rc=1; exit 1; }
    log end:ar_canary:rc=0 ;;
  merge)
    ALPHA="${2:?alpha required, e.g. 0.5 or 0.7}"
    PARQUET=$(fetch_audiofc_parquet)
    SHARDS=$(python3 -c "import torch; gb = torch.cuda.get_device_properties(0).total_memory / 1024**3; print(3 if gb >= 22 else 2)")
    log "start:merge:alpha=$ALPHA:shards=$SHARDS"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      "${CTRL[@]}" merge-eval --out "$OUT/raw" --audiofc-parquet "$PARQUET" --alpha "$ALPHA" --shard "$i" --num-shards "$SHARDS" > "$LOGS/merge_${ALPHA}.$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    log "end:merge:alpha=$ALPHA:rc=$rc"
    (( rc == 0 )) || exit "$rc" ;;
  b3_h2)
    log start:b3_h2_asr
    "${CTRL[@]}" partb-asr --out "$OUT/raw" --system base --sources massive_ar,slurp_tn > "$LOGS/asr_base.log" 2>&1 || { log end:b3_h2_asr:rc=1; exit 1; }
    "${CTRL[@]}" partb-asr --out "$OUT/raw" --system s2a --sources massive_ar,slurp_tn --weights "$W/adapters/s2a/trainable_weights.pt" > "$LOGS/asr_s2a.log" 2>&1 || { log end:b3_h2_asr:rc=1; exit 1; }
    log end:b3_h2_asr:rc=0
    log start:b3_text_ft
    if [[ ! -f "$OUT/controls/text_weights/trainable_weights.pt" ]]; then
      "${CTRL[@]}" text-control --out "$OUT/controls" --transcripts "$W/controls/train_transcripts.json" --asr-dir "$W/controls/asr" > "$LOGS/text_control.log" 2>&1 || { log end:b3_text_ft:rc=1; exit 1; }
    fi
    "${CTRL[@]}" text-cascade-eval --out "$OUT/raw" --weights "$OUT/controls/text_weights/trainable_weights.pt" --asr-dir "$OUT/raw" --asr-prefix asr_lfm3_base --mode-name cascade_lfm3 --sources massive_ar,slurp_tn > "$LOGS/cascade_lfm3.log" 2>&1 || { log end:b3_text_ft:rc=1; exit 1; }
    log end:b3_text_ft:rc=0 ;;
  t4b_pilot)
    log start:t4b_pilot
    "${CTRL[@]}" t4b-train --out "$OUT/t4b_pilot" --max-steps 4 > "$LOGS/t4b_pilot.log" 2>&1 || { log end:t4b_pilot:rc=1; exit 1; }
    log end:t4b_pilot:rc=0 ;;
  t4b_train)
    log start:t4b_train
    "${CTRL[@]}" t4b-train --out "$OUT/t4b_train" > "$LOGS/t4b_train.log" 2>&1 || { log end:t4b_train:rc=1; exit 1; }
    cp "$OUT/t4b_train/t4b_weights/trainable_weights.pt" "$W/adapters/t4b/trainable_weights.pt"
    "${CTRL[@]}" t4b-audit --out "$OUT/t4b_train" --weights "$W/adapters/t4b/trainable_weights.pt" > "$OUT/t4b_train/audit.json"
    log end:t4b_train:rc=0 ;;
  t4b_eval)
    PARQUET=$(fetch_audiofc_parquet)
    SHARDS=$(python3 -c "import torch; gb = torch.cuda.get_device_properties(0).total_memory / 1024**3; print(3 if gb >= 22 else 2)")
    log "start:t4b_eval:shards=$SHARDS"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      "${CTRL[@]}" merge-eval --out "$OUT/raw" --audiofc-parquet "$PARQUET" --alpha 1.0 --tag t4b --weights "$W/adapters/t4b/trainable_weights.pt" --encoder-lora --include-slurp-en --shard "$i" --num-shards "$SHARDS" > "$LOGS/t4b_eval.$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    log "end:t4b_eval:rc=$rc"
    (( rc == 0 )) || exit "$rc" ;;
  t4b_merge)
    ALPHA="${2:?alpha required, e.g. 0.5 or 0.3}"
    TAG="t4b_a$(python3 -c "print(round(float('$ALPHA')*100))")"
    PARQUET=$(fetch_audiofc_parquet)
    SHARDS=$(python3 -c "import torch; gb = torch.cuda.get_device_properties(0).total_memory / 1024**3; print(3 if gb >= 22 else 2)")
    log "start:t4b_merge:alpha=$ALPHA:tag=$TAG:shards=$SHARDS"
    pids=()
    for ((i = 0; i < SHARDS; i++)); do
      "${CTRL[@]}" merge-eval --out "$OUT/raw" --audiofc-parquet "$PARQUET" --alpha "$ALPHA" --tag "$TAG" --weights "$W/adapters/t4b/trainable_weights.pt" --encoder-lora --include-slurp-en --shard "$i" --num-shards "$SHARDS" > "$LOGS/${TAG}.$i.log" 2>&1 & pids+=($!)
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    log "end:t4b_merge:alpha=$ALPHA:rc=$rc"
    (( rc == 0 )) || exit "$rc" ;;
  t4b_canary)
    log start:t4b_canary
    "${CTRL[@]}" en-canary --out "$OUT/canary" --librispeech-manifest artifacts/urdu/manifests/librispeech_test_clean.jsonl --canary-n 500 --tag t4b --weights "$W/adapters/t4b/trainable_weights.pt" --alpha 1.0 --encoder-lora > "$LOGS/t4b_en_canary.log" 2>&1 || { log end:t4b_canary:rc=1; exit 1; }
    "${CTRL[@]}" ar-canary --out "$OUT/canary" --tag t4b --weights "$W/adapters/t4b/trainable_weights.pt" --alpha 1.0 --encoder-lora > "$LOGS/t4b_ar_canary.log" 2>&1 || { log end:t4b_canary:rc=1; exit 1; }
    "${CTRL[@]}" partb-asr --out "$OUT/raw" --system t4b --sources massive_ar,slurp_tn --weights "$W/adapters/t4b/trainable_weights.pt" --encoder-lora > "$LOGS/asr_t4b.log" 2>&1 || { log end:t4b_canary:rc=1; exit 1; }
    log end:t4b_canary:rc=0 ;;
esac
log "phase_done:$PHASE"

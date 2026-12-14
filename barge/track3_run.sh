#!/usr/bin/env bash
# diag-3a box runner. Usage: track3_run.sh pilot|full. Every job resumes from its own output.
set -euo pipefail
PHASE="${1:?pilot|full}"
W=/w; OUT="$W/out"; RAW="$OUT/raw"; LOGS="$OUT/logs"
mkdir -p "$RAW" "$LOGS"
cd "$W"
export PYTHONPATH="$W/src:$W/third_party/audio_fc" HF_HOME="$W/.cache/huggingface" TOKENIZERS_PARALLELISM=false
if [[ ! -f "$W/.deps_ok" ]]; then
  (apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev libsndfile1 ffmpeg >/dev/null) || true
  python3 -m pip install --no-cache-dir -q "transformers==5.27.1" "jinja2>=3.1.6,<4" "peft>=0.14,<1" \
    "accelerate>=1.1,<2" "huggingface-hub>=1.31,<3" "soundfile>=0.12.1,<1" "librosa>=0.10.2,<1" \
    "soxr>=0.5,<2" "pydantic>=2.10,<3" "pyarrow>=18,<27" "jsonschema>=4.23,<5" "rfc3339-validator>=0.1.4,<1" \
    "safetensors>=0.4,<1" "openai>=1.60,<3"
  touch "$W/.deps_ok"
fi
python3 -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,torch.cuda.get_device_name(0))" | tee "$OUT/env.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/env.txt"

PARQUET=$(python3 - <<'PY'
import hashlib, json
from huggingface_hub import hf_hub_download
lock = json.load(open("artifacts/track3/eval_lock.json"))
pin = next(u for u in lock["upstream_data"] if u["repo_id"] == "LiquidAI/audio-fc")
path = hf_hub_download(pin["repo_id"], pin["file"], repo_type="dataset", revision=pin["revision"])
h = hashlib.sha256(open(path, "rb").read()).hexdigest()
assert h == pin["sha256"], f"AudioFC parquet sha256 {h} != lock {pin['sha256']}"
print(path)
PY
)

log() { echo "{\"t\":$(date +%s),\"event\":\"$1\"}" >> "$OUT/timeline.jsonl"; }
sharded() {  # sharded NAME NSHARDS cmd...
  local name="$1" n="$2"; shift 2
  log "start:$name"
  local pids=()
  for ((i = 0; i < n; i++)); do
    "$@" --shard "$i" --num-shards "$n" > "$LOGS/$name.$i.log" 2>&1 & pids+=($!)
  done
  local rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  log "end:$name:rc=$rc"
}
single() {  # single NAME cmd...
  local name="$1"; shift
  log "start:$name"; local rc=0; "$@" > "$LOGS/$name.log" 2>&1 || rc=1; log "end:$name:rc=$rc"
}
GPU=(python3 -m lfm3_lab.ops.track3_gpu --root "$W" --audiofc-parquet "$PARQUET" --out "$RAW")
TXT=(python3 -m lfm3_lab.ops.track3_cascade --repo-root "$W" --out "$RAW")

if [[ "$PHASE" == pilot ]]; then
  sharded afc_base_default 3 "${GPU[@]}" --suite audiofc --system base_default --limit 24
  single afc_urdu_load "${GPU[@]}" --suite audiofc --system urdu --limit 1
  sharded pb_native_base 3 "${GPU[@]}" --suite partb --system base_default --limit 6
  single asr "${TXT[@]}" asr --limit 6
  single oracle "${TXT[@]}" oracle --limit 6
  single cascade "${TXT[@]}" cascade --limit 6
else
  sharded afc_base_default 3 "${GPU[@]}" --suite audiofc --system base_default
  sharded afc_base_clarify 3 "${GPU[@]}" --suite audiofc --system base_clarify
  sharded pb_native_base 3 "${GPU[@]}" --suite partb --system base_default
  single asr "${TXT[@]}" asr
  single oracle "${TXT[@]}" oracle & single cascade "${TXT[@]}" cascade & wait
  sharded afc_arm_a 3 "${GPU[@]}" --suite audiofc --system arm_a
  sharded pb_native_arm_a 3 "${GPU[@]}" --suite partb --system arm_a --sources massive_ar slurp_tn
  sharded afc_urdu 3 "${GPU[@]}" --suite audiofc --system urdu
fi
log "phase_done:$PHASE"

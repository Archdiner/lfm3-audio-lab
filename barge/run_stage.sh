#!/usr/bin/env bash
set -euo pipefail

# Remote A100 stage runner executed inside the Barge container.
# Supports: baseline | smoke | train | merge_eval
# Bootstraps Python/audio deps once on persistent /w, verifies immutable eval_lock.json,
# forwards SIGTERM cleanly, and writes heartbeat.json every 60s plus stage_result.json.

STAGE="${1:-${STAGE:-}}"
if [[ -z "${STAGE}" ]]; then
  echo "ERROR: Stage required (baseline | smoke | train | merge_eval)." >&2
  exit 2
fi

case "${STAGE}" in
  baseline|smoke|train|merge_eval)
    ;;
  *)
    echo "ERROR: Unknown stage '${STAGE}'. Expected: baseline | smoke | train | merge_eval." >&2
    exit 2
    ;;
esac

WORK_DIR="${WORK_DIR:-/w}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/out}"
BUNDLE="${BUNDLE:-${WORK_DIR}/lfm-stage.tgz}"
ARTIFACTS_DIR="${ARTIFACTS_DIR:-artifacts/urdu}"
BASELINE_METRICS="${BASELINE_METRICS:-${ARTIFACTS_DIR}/baseline_metrics.json}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${ARTIFACTS_DIR}/stage3_lora_adapter}"
DEPS_MARKER="${WORK_DIR}/.lfm3_deps_v1_ok"

mkdir -p "${OUT_DIR}"

if [[ -f "${BUNDLE}" ]]; then
  tar -xzf "${BUNDLE}" -C "${WORK_DIR}"
fi

cd "${WORK_DIR}"

# Bootstrap system + Python dependencies once inside the Barge pytorch container.
if [[ ! -f "${DEPS_MARKER}" ]]; then
  echo "[run_stage] Bootstrapping dependencies for stage=${STAGE} ..."
  if [[ "$(id -u)" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
    (apt-get update -qq && apt-get install -y -qq --no-install-recommends gcc libc6-dev libsndfile1 ffmpeg >/dev/null) || true
  fi
  # transformers>=5.20.2 requires torch>=2.6; upgrade torch automatically if container has 2.4.x
  if ! python3 -c "import torch; major, minor = (int(x) for x in torch.__version__.split('.')[:2]); raise SystemExit(0 if (major, minor) >= (2, 6) else 1)" 2>/dev/null; then
    echo "[run_stage] Upgrading torch to >=2.6 (required by transformers>=5.20.2) ..."
    python3 -m pip install --no-cache-dir -q --upgrade "torch>=2.6.0,<3.0.0" --index-url https://download.pytorch.org/whl/cu124
  fi
  python3 -m pip install --no-cache-dir -q --upgrade \
    "transformers>=5.20.2,<6.0.0" \
    "jinja2>=3.1.6,<4.0.0" \
    "peft>=0.14.0,<1.0.0" \
    "accelerate>=1.1.0,<2.0.0" \
    "huggingface-hub>=1.31.0,<3.0.0" \
    "soundfile>=0.12.1,<1.0.0" \
    "librosa>=0.10.2,<1.0.0" \
    "soxr>=0.5.0,<2.0.0" \
    "jiwer>=3.0.4,<5.0.0" \
    "pydantic>=2.10.0,<3.0.0" \
    "pyarrow>=18.0.0,<27.0.0"
  touch "${DEPS_MARKER}"
  echo "[run_stage] Dependencies installed (torch=$(python3 -c 'import torch; print(torch.__version__)'), transformers=$(python3 -c 'import transformers; print(transformers.__version__)'))."
fi

if command -v uv >/dev/null 2>&1 && [[ -d "${WORK_DIR}/.venv" ]]; then
  PYTHON_RUNNER=(uv run python)
else
  PYTHON_RUNNER=(python3)
  export PYTHONPATH="${WORK_DIR}/src:${PYTHONPATH:-}"
fi

export HF_HOME="${HF_HOME:-${WORK_DIR}/.cache/huggingface}"
mkdir -p "${HF_HOME}"

CMD=(
  "${PYTHON_RUNNER[@]}" -m lfm3_lab.ops.remote_stage
  --stage "${STAGE}"
  --artifacts-dir "${ARTIFACTS_DIR}"
  --out-dir "${OUT_DIR}"
  --heartbeat-path "${OUT_DIR}/heartbeat.json"
  --baseline-metrics "${BASELINE_METRICS}"
  --checkpoint-dir "${CHECKPOINT_DIR}"
)

CHILD_PID=""
forward_sigterm() {
  if [[ -n "${CHILD_PID}" ]]; then
    kill -TERM "${CHILD_PID}" 2>/dev/null || true
    wait "${CHILD_PID}" || true
  fi
  exit 143
}
trap forward_sigterm TERM INT

"${CMD[@]}" &
CHILD_PID=$!
wait "${CHILD_PID}"

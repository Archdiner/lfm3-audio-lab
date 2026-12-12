#!/usr/bin/env bash
set -euo pipefail

# Remote pilot entrypoint executed inside the Barge GPU container.
# Unpacks lfm-pilot.tgz, verifies eval lock if present, forwards SIGTERM cleanly,
# and writes checkpoints + heartbeat.json into out/.

WORK_DIR="${WORK_DIR:-/w}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/out}"
BUNDLE="${BUNDLE:-${WORK_DIR}/lfm-pilot.tgz}"
MANIFEST="${MANIFEST:-manifests/train.jsonl}"
MAX_STEPS="${MAX_STEPS:-200}"
OVERFIT_N="${OVERFIT_N:-}"

mkdir -p "${OUT_DIR}"

if [[ -f "${BUNDLE}" ]]; then
  tar -xzf "${BUNDLE}" -C "${WORK_DIR}"
fi

cd "${WORK_DIR}"

if command -v uv >/dev/null 2>&1; then
  PYTHON_RUNNER=(uv run python)
else
  PYTHON_RUNNER=(python3)
  export PYTHONPATH="${WORK_DIR}/src:${PYTHONPATH:-}"
fi

if [[ -f "${WORK_DIR}/eval_lock.json" ]]; then
  "${PYTHON_RUNNER[@]}" -c "
from pathlib import Path
from lfm3_lab.ops.eval_lock import verify_eval_lock
verify_eval_lock(repo_root=Path('${WORK_DIR}'), lock_path=Path('${WORK_DIR}/eval_lock.json'))
"
fi

CMD=(
  "${PYTHON_RUNNER[@]}" -m lfm3_lab.train.trainer
  --manifest "${MANIFEST}"
  --output-dir "${OUT_DIR}/checkpoints"
  --max-steps "${MAX_STEPS}"
  --resume
  --heartbeat-path "${OUT_DIR}/heartbeat.json"
)

if [[ -n "${OVERFIT_N}" ]]; then
  CMD+=(--overfit-n "${OVERFIT_N}")
fi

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

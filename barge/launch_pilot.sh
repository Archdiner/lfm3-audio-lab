#!/usr/bin/env bash
set -euo pipefail

# Safe Barge pilot launcher for lfm3-audio-lab.
# Requires explicit RATE_CAP and TOTAL_CAP environment variables.
# Defaults to --dry-run; pass --execute to deploy a paid box.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BOX_NAME="${BOX_NAME:-lfm3-pilot}"
JOB_NAME="${JOB_NAME:-pilot}"
GPU_SPEC="${GPU_SPEC:-a100:80Gi}"
PRESET="${PRESET:-pytorch}"
HOURS="${HOURS:-1}"
PERSIST="${PERSIST:-50Gi}"
BUNDLE_PATH="${BUNDLE_PATH:-${REPO_ROOT}/lfm-pilot.tgz}"
OUT_LOCAL_DIR="${OUT_LOCAL_DIR:-${REPO_ROOT}/out}"

DRY_RUN=1

for arg in "$@"; do
  case "${arg}" in
    --dry-run)
      DRY_RUN=1
      ;;
    --execute)
      DRY_RUN=0
      ;;
    *)
      echo "ERROR: Unknown argument: ${arg}" >&2
      echo "Usage: RATE_CAP=<usd/hr> TOTAL_CAP=<usd> $0 [--dry-run|--execute]" >&2
      exit 2
      ;;
  esac
done

if [[ -z "${RATE_CAP:-}" ]]; then
  echo "ERROR: RATE_CAP environment variable must be explicitly set (e.g. RATE_CAP=1.25)." >&2
  exit 2
fi

if [[ -z "${TOTAL_CAP:-}" ]]; then
  echo "ERROR: TOTAL_CAP environment variable must be explicitly set (e.g. TOTAL_CAP=2.50)." >&2
  exit 2
fi

if ! [[ "${RATE_CAP}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${RATE_CAP}" == "0" ]]; then
  echo "ERROR: RATE_CAP must be a positive number, got '${RATE_CAP}'." >&2
  exit 2
fi

if ! [[ "${TOTAL_CAP}" =~ ^[0-9]+([.][0-9]+)?$ ]] || [[ "${TOTAL_CAP}" == "0" ]]; then
  echo "ERROR: TOTAL_CAP must be a positive number, got '${TOTAL_CAP}'." >&2
  exit 2
fi

# Pack ONLY cleared code and cleared manifests (never credentials, .env, or private audio).
PACK_ITEMS=(
  "pyproject.toml"
  "src"
  "barge/run_pilot.sh"
)

if [[ -d "${REPO_ROOT}/manifests" ]]; then
  while IFS= read -r manifest_rel; do
    PACK_ITEMS+=("${manifest_rel}")
  done < <(cd "${REPO_ROOT}" && find manifests -maxdepth 2 -type f -name '*.jsonl' | sort)
fi

COPYFILE_DISABLE=1 tar -czf "${BUNDLE_PATH}" \
  -C "${REPO_ROOT}" \
  --exclude='.env' \
  --exclude='.env.*' \
  --exclude='*secret*' \
  --exclude='*credential*' \
  --exclude='*.pem' \
  --exclude='*.key' \
  --exclude='*.wav' \
  --exclude='*.mp3' \
  --exclude='*.flac' \
  --exclude='*.ogg' \
  --exclude='*.m4a' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.git' \
  --exclude='.venv' \
  "${PACK_ITEMS[@]}"

echo "Packed cleared bundle: ${BUNDLE_PATH}"

UP_CMD=(
  barge up "${BOX_NAME}"
  --gpu "${GPU_SPEC}"
  --preset "${PRESET}"
  --hours "${HOURS}"
  --max-usd-hr "${RATE_CAP}"
  --budget "${TOTAL_CAP}"
  --persist "${PERSIST}"
)
PUT_CMD=(barge put "${BOX_NAME}" "${BUNDLE_PATH}")
EXEC_CMD=(barge exec "${BOX_NAME}" "${JOB_NAME}" --resume "bash /w/barge/run_pilot.sh")
WAIT_CMD=(barge wait "${BOX_NAME}" "${JOB_NAME}" --get "out/:${OUT_LOCAL_DIR}" --down)

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[DRY-RUN] No paid GPU resources will be provisioned."
  echo "[DRY-RUN] Planned Barge lifecycle:"
  printf '  '; printf '%q ' "${UP_CMD[@]}" --dry-run; echo
  printf '  '; printf '%q ' "${PUT_CMD[@]}"; echo
  printf '  '; printf '%q ' "${EXEC_CMD[@]}"; echo
  printf '  '; printf '%q ' "${WAIT_CMD[@]}"; echo
  exit 0
fi

barge ls --json >/dev/null
barge canary --json >/dev/null

"${UP_CMD[@]}"
"${PUT_CMD[@]}"
"${EXEC_CMD[@]}"
"${WAIT_CMD[@]}"

# AGENTS.md

This repository follows a zero-slop, code-enforced engineering philosophy.
This file is strictly subordinate to `make verify`.

## Mandatory Gate
- Always run `make verify` before finishing any task.
- `make verify` enforces: `ruff check`, `ruff format --check`, `mypy --strict src/ tests/`, `lint-imports`, and `pytest -q`.
- Never claim completion if any gate fails or was skipped.

## Mechanical Invariants (Never Weaken)
- Never weaken a Pydantic schema, text normalizer, eval lock, or split-leakage check to make a test pass or a metric look better.
- `lfm3_lab.train` must NEVER import `lfm3_lab.eval`, `lfm3_lab.ops`, or test manifests.
- `lfm3_lab.data` must NEVER import `lfm3_lab.train`, `lfm3_lab.eval`, or `lfm3_lab.ops`.
- Once `eval_lock.json` is written in `STAGE_0_PREP`, `normalize.py`, `metrics.py`, and all dev/test manifests are immutable.
- Never leave dead code, unused CLI flags, or placeholder stubs.

## Autonomous GPU Safety
- Never launch paid GPU jobs without explicit `RATE_CAP` and `TOTAL_CAP` caps and pre-flight `barge ls` + `barge canary` checks.
- Scope unattended 24h runs strictly to Track 1 (Urdu ASR) and Track 2 (Hinglish ASR).
- Follow only the pre-authorized branches in `src/lfm3_lab/ops/decision_tree.py`:
  - OOM: `2x8 -> 1x16 -> max_duration_s=15.0 -> halt`.
  - Stage 3 plateau (<15% relative WER gain): dump top-30 categorized errors and halt for human review.
  - Stage 4 English retention (>1.0 pp degradation): linear merge sweep over `alpha in {0.6, 0.75, 0.85, 0.95}`.
- Max 2 retries per remote stage; tear down boxes on failure or >10m heartbeat stall.

## Bug-Fix Rule
- If you fix a bug twice, add a fast CPU-only test or lint rule for it so that class of bug cannot recur.

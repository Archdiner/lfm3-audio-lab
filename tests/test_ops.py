"""CPU-only invariant tests for Barge launcher, eval lock, DAG state machine, and reports."""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from lfm3_lab.data.normalize import normalize_pair
from lfm3_lab.data.qa import write_manifest_jsonl
from lfm3_lab.ops.barge_runner import (
    BargeBudgetConfig,
    BargeSupervisor,
    CircuitBreakerTrippedError,
    CommandResult,
    LedgerEntry,
)
from lfm3_lab.ops.decision_tree import (
    MergeCandidate,
    evaluate_stage3_plateau,
    next_oom_config,
    select_pareto_merge,
)
from lfm3_lab.ops.eval_lock import (
    InvariantViolationError,
    create_eval_lock,
    verify_eval_lock,
)
from lfm3_lab.ops.report import generate_report_markdown, select_qualitative_examples
from lfm3_lab.ops.state_machine import (
    StageGateController,
    StageOrderError,
    check_stage2_smoke_gate,
    check_stage3_train_gate,
)
from lfm3_lab.schemas import DecodingConfig, EvalReport, ManifestRow, TrainConfig
from lfm3_lab.train.trainer import HeartbeatPayload, write_heartbeat

REPO_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_SCRIPT = REPO_ROOT / "barge" / "launch_pilot.sh"


def _make_eval_row(idx: int, split: str = "dev") -> ManifestRow:
    raw, canonical = normalize_pair(f"hello world number {idx}", "en_v1")
    split_lit = "dev" if split == "dev" else "test"
    return ManifestRow(
        id=f"e_{idx}",
        audio_path=f"/audio/e_{idx}.wav",
        audio_sha256=f"{idx + 100:064x}",
        duration_s=1.8,
        split=split_lit,
        source="fleurs",
        license="CC-BY-4.0",
        language="en",
        speaker_group=f"spk_{idx % 4}",
        raw_text=raw,
        canonical_text=canonical,
        normalizer_version="en_v1",
    )


def test_launch_pilot_fails_fast_when_caps_unset(tmp_path: Path) -> None:
    base_env = {k: v for k, v in os.environ.items() if k not in {"RATE_CAP", "TOTAL_CAP"}}
    base_env["BUNDLE_PATH"] = str(tmp_path / "lfm-pilot.tgz")

    res_no_rate = subprocess.run(
        ["bash", str(LAUNCH_SCRIPT)],
        env={**base_env, "TOTAL_CAP": "2.00"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_no_rate.returncode != 0
    assert "RATE_CAP" in res_no_rate.stderr

    res_no_total = subprocess.run(
        ["bash", str(LAUNCH_SCRIPT)],
        env={**base_env, "RATE_CAP": "1.00"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_no_total.returncode != 0
    assert "TOTAL_CAP" in res_no_total.stderr


def test_launch_pilot_dry_run_packs_only_cleared_files(tmp_path: Path) -> None:
    bundle = tmp_path / "lfm-pilot.tgz"
    env = {
        **os.environ,
        "RATE_CAP": "1.20",
        "TOTAL_CAP": "2.50",
        "BUNDLE_PATH": str(bundle),
    }
    res = subprocess.run(
        ["bash", str(LAUNCH_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "[DRY-RUN]" in res.stdout
    assert "barge up" in res.stdout
    assert "barge put" in res.stdout
    assert "barge exec" in res.stdout
    assert "barge wait" in res.stdout
    assert "--down" in res.stdout
    assert bundle.is_file()

    with tarfile.open(bundle, "r:gz") as tf:
        names = tf.getnames()
    assert "pyproject.toml" in names
    assert "barge/run_pilot.sh" in names
    assert any(n.startswith("src/lfm3_lab/") for n in names)
    assert not any(".env" in n or n.endswith(".wav") or n.endswith(".pem") for n in names)


def test_eval_lock_detects_tampering_on_code_or_manifests(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    norm_file = fake_repo / "src" / "lfm3_lab" / "data" / "normalize.py"
    metrics_file = fake_repo / "src" / "lfm3_lab" / "eval" / "metrics.py"
    norm_file.parent.mkdir(parents=True)
    metrics_file.parent.mkdir(parents=True)
    norm_file.write_text("# v1 normalizer\n", encoding="utf-8")
    metrics_file.write_text("# v1 metrics\n", encoding="utf-8")

    dev_manifest = fake_repo / "manifests" / "dev.jsonl"
    write_manifest_jsonl([_make_eval_row(1, "dev")], dev_manifest)

    lock_path = fake_repo / "eval_lock.json"
    lock = create_eval_lock(
        repo_root=fake_repo,
        dev_test_manifests=[dev_manifest],
        lock_path=lock_path,
    )
    assert verify_eval_lock(repo_root=fake_repo, lock_path=lock_path) == lock

    # Refuses to overwrite an existing lock
    with pytest.raises(InvariantViolationError, match="Refusing to overwrite"):
        create_eval_lock(
            repo_root=fake_repo,
            dev_test_manifests=[dev_manifest],
            lock_path=lock_path,
        )

    # Editing normalize.py triggers immediate InvariantViolationError
    norm_file.write_text("# tampered normalizer\n", encoding="utf-8")
    with pytest.raises(InvariantViolationError, match="normalizer"):
        verify_eval_lock(repo_root=fake_repo, lock_path=lock_path)

    # Restore normalize.py, tamper dev manifest -> immediate InvariantViolationError
    norm_file.write_text("# v1 normalizer\n", encoding="utf-8")
    write_manifest_jsonl([_make_eval_row(1, "dev"), _make_eval_row(2, "dev")], dev_manifest)
    with pytest.raises(InvariantViolationError, match="manifest"):
        verify_eval_lock(repo_root=fake_repo, lock_path=lock_path)


def test_stage_gate_state_machine_enforces_dag_and_hard_gates(tmp_path: Path) -> None:
    dev_manifest = tmp_path / "dev.jsonl"
    write_manifest_jsonl([_make_eval_row(1, "dev")], dev_manifest)
    lock_path = tmp_path / "eval_lock.json"
    create_eval_lock(repo_root=REPO_ROOT, dev_test_manifests=[dev_manifest], lock_path=lock_path)

    controller = StageGateController(run_dir=tmp_path / "run1", repo_root=REPO_ROOT)
    controller.initialize(track="track1_urdu_asr", run_id="ur-001", eval_lock_path=lock_path)

    # Cannot skip STAGE_0_PREP
    with pytest.raises(StageOrderError, match="Out-of-order"):
        controller.assert_can_run("STAGE_1_BASELINE")

    state, res0 = controller.record_stage_result(
        stage="STAGE_0_PREP",
        gate_passed=True,
        metrics={"rows": 100},
        artifacts={"eval_lock": str(lock_path)},
    )
    assert res0.status == "passed"
    assert state.next_stage == "STAGE_1_BASELINE"

    state, _ = controller.record_stage_result(
        stage="STAGE_1_BASELINE",
        gate_passed=True,
        metrics={"fleurs_wer": 0.40},
        artifacts={"baseline": "baseline_metrics.json"},
    )
    assert state.next_stage == "STAGE_2_SMOKE"

    # Stage 2 gate checks
    ok, _ = check_stage2_smoke_gate(
        overfit_loss=0.04,
        reload_parity_max_diff=1e-6,
        baseline_dev_wer=0.40,
        pilot_dev_wer=0.36,
    )
    assert ok
    fail_ok, reason = check_stage2_smoke_gate(
        overfit_loss=0.04,
        reload_parity_max_diff=1e-6,
        baseline_dev_wer=0.40,
        pilot_dev_wer=0.39,  # Only 2.5% relative gain (<5%)
    )
    assert not fail_ok and "5.0%" in reason

    state, res2 = controller.record_stage_result(
        stage="STAGE_2_SMOKE",
        gate_passed=False,
        metrics={"pilot_dev_wer": 0.39},
        artifacts={},
        diagnosis=reason,
        clean_red_stop=True,
    )
    assert res2.status == "halted_clean_red"
    assert state.halted is True

    # Halted state blocks further stage launches
    with pytest.raises(StageOrderError, match="halted"):
        controller.assert_can_run("STAGE_3_FULL_TRAIN")


def test_barge_supervisor_preflight_retries_budget_and_heartbeat(tmp_path: Path) -> None:
    budget = BargeBudgetConfig(max_usd_hr=1.0, hard_24h_cap_usd=25.0, max_retries=2)
    ledger = tmp_path / "ledger.jsonl"

    # 1. Pre-flight refuses if an active box is running
    def exec_active_box(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": [{"name": "orphan1"}]}), "")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    sup_active = BargeSupervisor(budget=budget, ledger_path=ledger, executor=exec_active_box)
    with pytest.raises(CircuitBreakerTrippedError, match="active Barge box"):
        sup_active.preflight_check(planned_stage_budget_usd=2.0)

    # 2. Pre-flight refuses if cumulative spend + planned exceeds $25 cap
    def exec_clean(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    sup_cap = BargeSupervisor(budget=budget, ledger_path=ledger, executor=exec_clean)
    sup_cap.append_ledger(
        LedgerEntry(
            timestamp=datetime.now(UTC).isoformat(),
            box_name="prev",
            stage="STAGE_3_FULL_TRAIN",
            attempt=1,
            cost_usd=24.0,
            outcome="ok",
        )
    )
    with pytest.raises(CircuitBreakerTrippedError, match="spend cap exceeded"):
        sup_cap.preflight_check(planned_stage_budget_usd=2.0)

    # 3. Max retries = 2 tears down box and captures stderr tail
    calls: list[list[str]] = []

    def exec_fail_wait(cmd: Sequence[str]) -> CommandResult:
        calls.append(list(cmd))
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] == ["barge", "wait"]:
            return CommandResult(1, "", "CUDA out of memory")
        if cmd[:2] == ["barge", "logs"]:
            return CommandResult(0, "", "RuntimeError: CUDA out of memory")
        return CommandResult(0, json.dumps({"outcome": "ok"}), "")

    ledger2 = tmp_path / "ledger2.jsonl"
    sup_retry = BargeSupervisor(budget=budget, ledger_path=ledger2, executor=exec_fail_wait)
    with pytest.raises(CircuitBreakerTrippedError, match="failed after 2 attempt"):
        sup_retry.run_stage(
            stage="STAGE_2_SMOKE",
            box_prefix="ur-smoke",
            tarball_path=tmp_path / "lfm-pilot.tgz",
            remote_command="bash /w/barge/run_pilot.sh",
            hours=1.0,
            stage_budget_usd=2.0,
            local_out_dir=tmp_path / "out",
        )
    down_calls = [c for c in calls if c[:2] == ["barge", "down"]]
    assert len(down_calls) == 2
    # Verify logs are always collected BEFORE down, and wait never passes --down directly
    wait_calls = [c for c in calls if c[:2] == ["barge", "wait"]]
    assert wait_calls and all("--down" not in c for c in wait_calls)
    first_logs_idx = next(i for i, c in enumerate(calls) if c[:2] == ["barge", "logs"])
    first_down_idx = next(i for i, c in enumerate(calls) if c[:2] == ["barge", "down"])
    assert first_logs_idx < first_down_idx

    # 4. Stale heartbeat (>10 min) trips circuit breaker
    hb_path = tmp_path / "heartbeat.json"
    stale_time = datetime.now(UTC) - timedelta(minutes=15)
    write_heartbeat(
        hb_path,
        HeartbeatPayload(
            step=40,
            loss=1.2,
            vram_gb=42.0,
            audio_min_per_gpu_min=18.5,
            timestamp=stale_time.isoformat(),
        ),
    )
    with pytest.raises(CircuitBreakerTrippedError, match="Heartbeat stalled"):
        sup_retry.check_heartbeat_freshness(hb_path)


def test_bounded_decision_tree_oom_plateau_and_pareto_merge() -> None:
    cfg0 = TrainConfig()
    cfg1 = next_oom_config(cfg0)
    assert cfg1 is not None
    assert cfg1.micro_batch_size == 1 and cfg1.grad_accum == 16 and cfg1.effective_batch_size == 16

    cfg2 = next_oom_config(cfg1)
    assert cfg2 is not None
    assert cfg2.max_duration_s == 15.0

    assert next_oom_config(cfg2) is None

    plateau_halt = check_stage3_train_gate(baseline_eval_wer=0.40, tuned_eval_wer=0.36)
    assert not plateau_halt.passed
    assert plateau_halt.action == "RUN_DIAGNOSTIC_AND_HALT"

    plateau_pass = evaluate_stage3_plateau(baseline_wer=0.40, tuned_wer=0.30)
    assert plateau_pass.passed
    assert plateau_pass.action == "PROCEED_TO_STAGE_4"

    # No merge when English WER degrades <= 1.0 pp
    keep_ft = select_pareto_merge(
        base_english_wer=0.050,
        ft_target_wer=0.220,
        ft_english_wer=0.058,
        ft_checkpoint="ckpt_ft",
        candidates=[],
    )
    assert not keep_ft.merge_triggered
    assert keep_ft.selected_alpha == 1.0

    # Merge triggered when English WER degrades > 1.0 pp -> picks Pareto alpha=0.85
    merged = select_pareto_merge(
        base_english_wer=0.050,
        ft_target_wer=0.220,
        ft_english_wer=0.075,
        ft_checkpoint="ckpt_ft",
        candidates=[
            MergeCandidate(alpha=0.6, target_wer=0.28, english_wer=0.052, checkpoint_path="m_060"),
            MergeCandidate(alpha=0.75, target_wer=0.25, english_wer=0.055, checkpoint_path="m_075"),
            MergeCandidate(alpha=0.85, target_wer=0.23, english_wer=0.059, checkpoint_path="m_085"),
            MergeCandidate(
                alpha=0.95,
                target_wer=0.222,
                english_wer=0.068,
                checkpoint_path="m_095",
            ),
        ],
    )
    assert merged.merge_triggered
    assert merged.selected_alpha == 0.85
    assert merged.selected_checkpoint == "m_085"
    assert merged.satisfies_retention_gate


def test_stage5_report_generation(tmp_path: Path) -> None:
    rows = [_make_eval_row(i, "test") for i in range(18)]
    base_preds = {r.id: "wrong words here completely" for r in rows}
    tuned_preds = {}
    for idx, row in enumerate(rows):
        tuned_preds[row.id] = row.canonical_text if idx < 12 else "still wrong completely"

    wins, misses = select_qualitative_examples(
        rows, base_preds, tuned_preds, normalizer_version="en_v1", n_wins=10, n_misses=5
    )
    assert len(wins) == 10
    assert len(misses) == 5

    dev_manifest = tmp_path / "test.jsonl"
    write_manifest_jsonl(rows, dev_manifest)
    lock = create_eval_lock(
        repo_root=REPO_ROOT,
        dev_test_manifests=[dev_manifest],
        lock_path=tmp_path / "eval_lock.json",
    )
    controller = StageGateController(run_dir=tmp_path / "run", repo_root=REPO_ROOT)
    state = controller.initialize(
        track="track1_urdu_asr",
        run_id="ur-001",
        eval_lock_path=tmp_path / "eval_lock.json",
    )
    report_obj = EvalReport(
        manifest_sha256="a" * 64,
        normalizer_version="ur_v1",
        utterance_count=18,
        word_count=72,
        wer=0.23,
        cer=0.09,
        ci_95_low=0.19,
        ci_95_high=0.27,
        decoding_config=DecodingConfig(prompt="Perform ASR in Urdu."),
    )
    merge_decision = select_pareto_merge(
        base_english_wer=0.05,
        ft_target_wer=0.23,
        ft_english_wer=0.055,
        ft_checkpoint="ckpt_ft",
        candidates=[],
    )
    md = generate_report_markdown(
        state=state,
        eval_lock=lock,
        git_commit="abc1234",
        model_id="LiquidAI/LFM3-Audio-2B",
        model_revision="main",
        eval_rows_by_label={"FLEURS ur_pk": report_obj},
        merge_decision=merge_decision,
        wins=wins,
        misses=misses,
    )
    assert "FLEURS ur_pk" in md
    assert "Wins (10)" in md
    assert "Honest Misses (5)" in md
    assert lock.normalizer_sha256 in md


def test_barge_teardown_falls_back_to_receipt_cost_and_stage4_hour_cap(tmp_path: Path) -> None:
    from lfm3_lab.ops.state_machine import STAGE_HOUR_CAPS

    assert STAGE_HOUR_CAPS["STAGE_4_MERGE_AND_RETENTION"] == 8.0

    ledger = tmp_path / "ledger.jsonl"
    tarball = tmp_path / "stage.tgz"
    tarball.write_bytes(b"fake")

    def fake_exec(cmd: Sequence[str]) -> CommandResult:
        if cmd[:2] == ["barge", "ls"]:
            return CommandResult(0, json.dumps({"boxes": []}), "")
        if cmd[:2] == ["barge", "canary"]:
            return CommandResult(0, json.dumps({"outcome": "ok"}), "")
        if cmd[:2] in (["barge", "up"], ["barge", "put"], ["barge", "exec"]):
            return CommandResult(0, "{}", "")
        if cmd[:2] == ["barge", "wait"]:
            return CommandResult(11, json.dumps({"outcome": "start_failed", "message": "6h"}), "")
        if cmd[:2] == ["barge", "logs"]:
            return CommandResult(0, "deadline hit\n", "")
        if cmd[:2] == ["barge", "down"]:
            # Box already closed by barge wait -> no cost_usd in down output
            return CommandResult(
                1, json.dumps({"outcome": "closed", "message": "already closed"}), ""
            )
        if cmd[:2] == ["barge", "receipt"]:
            return CommandResult(
                0,
                json.dumps({"box": cmd[2], "attempts": [{"cost_usd": 1.66}]}),
                "",
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    sup = BargeSupervisor(
        budget=BargeBudgetConfig(max_usd_hr=0.85, hard_24h_cap_usd=15.0, max_retries=1),
        ledger_path=ledger,
        executor=fake_exec,
        retry_delay_s=0.0,
    )
    with pytest.raises(CircuitBreakerTrippedError):
        sup.run_stage(
            stage="STAGE_4_MERGE_AND_RETENTION",
            box_prefix="ur-merge",
            tarball_path=tarball,
            remote_command="bash /w/barge/run_stage.sh merge_eval",
            hours=8.0,
            stage_budget_usd=6.80,
            local_out_dir=tmp_path / "out",
        )
    assert sup.cumulative_spend_usd() == pytest.approx(1.66)
    lines = [line for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["cost_usd"] == pytest.approx(1.66)

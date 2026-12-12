"""Autonomous Track 1 (Urdu ASR) DAG orchestrator: STAGE_0_PREP -> STAGE_5_REPORT via Barge."""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import subprocess
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from lfm3_lab.data.prepare_urdu import assert_relative_audio_paths, prepare_urdu_dataset
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.modeling import LFM3_MODEL_ID
from lfm3_lab.ops.barge_runner import (
    BargeBudgetConfig,
    BargeSupervisor,
    CircuitBreakerTrippedError,
    CommandExecutor,
    default_command_executor,
)
from lfm3_lab.ops.decision_tree import MergeDecision
from lfm3_lab.ops.eval_lock import verify_eval_lock
from lfm3_lab.ops.remote_stage import (
    ADAPTER_WEIGHTS_FILENAME,
    STAGE3_ADAPTER_DIRNAME,
    RemoteStageKey,
)
from lfm3_lab.ops.report import (
    generate_report_markdown,
    select_qualitative_examples,
    write_report,
)
from lfm3_lab.ops.state_machine import (
    STAGE_HOUR_CAPS,
    ExperimentState,
    StageGateController,
    StageName,
    StageResult,
    TrackName,
)
from lfm3_lab.schemas import PINNED_LFM3_REVISION, EvalReport

logger = logging.getLogger(__name__)

CliTrackName = Literal["urdu"]

DEFAULT_GPU_SPEC = "a100:40Gi"
DEFAULT_DOCKER_IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime"
STAGE_BUNDLE_FILENAME = "lfm-stage.tgz"
STAGE3_CHECKPOINT_BUNDLE_FILENAME = "stage3-checkpoint.tgz"
STAGE4_RESUME_OUT_BUNDLE_FILENAME = "stage4-resume-out.tgz"
STAGE4_FINAL_SPLIT_KEYS: tuple[str, ...] = (
    "fleurs_ur_pk_test",
    "librispeech_test_clean",
    "cv_ur_dev",
    "cv_ur_test",
)

REMOTE_STAGE_PLAN: tuple[tuple[StageName, RemoteStageKey], ...] = (
    ("STAGE_1_BASELINE", "baseline"),
    ("STAGE_2_SMOKE", "smoke"),
    ("STAGE_3_FULL_TRAIN", "train"),
    ("STAGE_4_MERGE_AND_RETENTION", "merge_eval"),
)

_EXCLUDED_PATTERNS: tuple[str, ...] = (
    ".env",
    ".git",
    ".venv",
    "__pycache__",
    ".pyc",
    ".pem",
    ".key",
    ".wav",
    ".mp3",
    ".flac",
    "secret",
    "credential",
)


@dataclass(frozen=True, slots=True)
class PlannedBargeStage:
    """Exact Barge CLI lifecycle commands for a single remote GPU stage."""

    stage: StageName
    remote_key: RemoteStageKey
    box_name: str
    hours: float
    stage_budget_usd: float
    commands: tuple[tuple[str, ...], ...]


def _is_cleared_path(rel_path: str) -> bool:
    lowered = rel_path.lower()
    return not any(pat in lowered for pat in _EXCLUDED_PATTERNS)


def verify_manifests_portable(artifacts_dir: Path) -> int:
    """Verify every manifest row under artifacts_dir/manifests uses a relative audio_path."""
    manifests_dir = artifacts_dir / "manifests"
    if not manifests_dir.is_dir():
        return 0
    total_rows = 0
    for manifest_path in sorted(manifests_dir.glob("*.jsonl")):
        rows = load_manifest_jsonl(manifest_path)
        assert_relative_audio_paths(rows)
        total_rows += len(rows)
    return total_rows


def pack_stage_bundle(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    bundle_path: Path,
    extra_arcfiles: Sequence[tuple[Path, str]] = (),
) -> Path:
    """Pack cleared code, barge/run_stage.sh, manifests, and eval_lock.json (no audio WAVs)."""
    verify_manifests_portable(artifacts_dir)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = [
        repo_root / "pyproject.toml",
        repo_root / "barge" / "run_stage.sh",
        artifacts_dir / "eval_lock.json",
    ]
    src_dir = repo_root / "src"
    if src_dir.is_dir():
        candidates.extend(sorted(p for p in src_dir.rglob("*") if p.is_file()))

    manifests_dir = artifacts_dir / "manifests"
    if manifests_dir.is_dir():
        candidates.extend(sorted(manifests_dir.glob("*.jsonl")))

    precomputed_dir = artifacts_dir / "precomputed_baseline"
    if precomputed_dir.is_dir():
        candidates.extend(sorted(p for p in precomputed_dir.glob("*") if p.is_file()))

    added: set[str] = set()
    with tarfile.open(bundle_path, "w:gz") as archive:
        for file_path in candidates:
            if not file_path.is_file():
                continue
            try:
                arcname = str(file_path.resolve().relative_to(repo_root.resolve()))
            except ValueError:
                arcname = file_path.name
            if arcname in added or not _is_cleared_path(arcname):
                continue
            added.add(arcname)
            archive.add(file_path, arcname=arcname)

        for file_path, arcname in extra_arcfiles:
            if not file_path.is_file() or arcname in added or not _is_cleared_path(arcname):
                continue
            added.add(arcname)
            archive.add(file_path, arcname=arcname)
    return bundle_path


def pack_stage3_checkpoint_bundle(
    *,
    adapter_dir: Path,
    artifacts_rel_prefix: str,
    bundle_path: Path,
) -> Path:
    """Pack Stage 3 LoRA adapter weights into stage3-checkpoint.tgz for Stage 4 handoff."""
    weights_file = adapter_dir / ADAPTER_WEIGHTS_FILENAME
    if not weights_file.is_file():
        raise FileNotFoundError(
            f"Missing Stage 3 LoRA adapter weights at {weights_file}; cannot hand off to Stage 4."
        )
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{artifacts_rel_prefix.rstrip('/')}/{STAGE3_ADAPTER_DIRNAME}"
    with tarfile.open(bundle_path, "w:gz") as archive:
        for file_path in sorted(p for p in adapter_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(adapter_dir)
            archive.add(file_path, arcname=f"{prefix}/{rel}")
    return bundle_path


def pack_stage4_resume_out_bundle(
    *,
    stage4_out_dir: Path,
    bundle_path: Path,
) -> Path | None:
    """Pack completed Stage 4 per-split eval triplets into out/ for verified remote resume."""
    files_to_pack: list[Path] = []
    for key in STAGE4_FINAL_SPLIT_KEYS:
        triplet = [
            stage4_out_dir / f"final_{key}_report.json",
            stage4_out_dir / f"final_{key}_predictions.jsonl",
            stage4_out_dir / f"final_{key}_samples_25.json",
        ]
        if all(path.is_file() for path in triplet):
            files_to_pack.extend(triplet)
    if not files_to_pack:
        return None
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "w:gz") as archive:
        for file_path in sorted(files_to_pack):
            archive.add(file_path, arcname=f"out/{file_path.name}")
    return bundle_path


def build_remote_exec_command(
    remote_key: RemoteStageKey,
    *,
    stage_bundle_name: str = STAGE_BUNDLE_FILENAME,
    extra_bundle_names: Sequence[str] = (),
) -> str:
    """Build remote command that ALWAYS untars bundles into /w before running run_stage.sh."""
    extract_steps = [f"tar -xzf /w/{stage_bundle_name} -C /w"]
    for extra_name in extra_bundle_names:
        extract_steps.append(f"tar -xzf /w/{extra_name} -C /w")
    extract_steps.append(f"bash /w/barge/run_stage.sh {remote_key}")
    return " && ".join(extract_steps)


def _stage_budget(hours: float, rate_cap: float, total_cap: float) -> float:
    return round(min(max(hours, 0.5) * rate_cap, total_cap), 2)


def build_stage_commands(
    *,
    stage: StageName,
    remote_key: RemoteStageKey,
    run_id: str,
    budget: BargeBudgetConfig,
    bundle_path: Path,
    extra_puts: Sequence[Path] = (),
    local_out_dir: Path,
    total_cap: float,
    dry_run: bool,
) -> PlannedBargeStage:
    """Construct the exact Barge CLI commands (up / put / exec / wait --down) for a stage."""
    hours = STAGE_HOUR_CAPS[stage]
    stage_budget_usd = _stage_budget(hours, budget.max_usd_hr, total_cap)
    box_name = f"{run_id}-{remote_key}".lower().replace("_", "-")
    job_name = stage.lower()
    remote_cmd = build_remote_exec_command(
        remote_key,
        stage_bundle_name=bundle_path.name,
        extra_bundle_names=[p.name for p in extra_puts],
    )

    up_cmd: list[str] = [
        "barge",
        "up",
        box_name,
        "--gpu",
        budget.gpu,
        "--hours",
        f"{hours:g}",
        "--max-usd-hr",
        f"{budget.max_usd_hr:g}",
        "--budget",
        f"{stage_budget_usd:g}",
    ]
    if budget.image:
        up_cmd.extend(["--image", budget.image])
    elif budget.preset:
        up_cmd.extend(["--preset", budget.preset])
    if budget.persist:
        up_cmd.extend(["--persist", budget.persist])
    if budget.cpu is not None:
        up_cmd.extend(["--cpu", str(budget.cpu)])
    if budget.mem:
        up_cmd.extend(["--mem", budget.mem])
    if budget.disk:
        up_cmd.extend(["--disk", budget.disk])
    if dry_run:
        up_cmd.append("--dry-run")
    else:
        up_cmd.append("--json")

    commands: list[tuple[str, ...]] = [tuple(up_cmd)]
    commands.append(("barge", "put", box_name, str(bundle_path)))
    for extra_put in extra_puts:
        commands.append(("barge", "put", box_name, str(extra_put)))
    commands.append(("barge", "exec", box_name, job_name, "--resume", remote_cmd))

    wait_cmd = [
        "barge",
        "wait",
        box_name,
        job_name,
        "--get",
        f"out/:{local_out_dir}",
        "--down",
    ]
    if not dry_run:
        wait_cmd.append("--json")
    commands.append(tuple(wait_cmd))

    return PlannedBargeStage(
        stage=stage,
        remote_key=remote_key,
        box_name=box_name,
        hours=hours,
        stage_budget_usd=stage_budget_usd,
        commands=tuple(commands),
    )


def _git_commit_sha(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "uncommitted"


def _load_predictions_jsonl(path: Path) -> dict[str, str]:
    preds: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            preds[str(item["id"])] = str(item["prediction"])
    return preds


def run_stage5_report_local(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    run_dir: Path,
    state: ExperimentState,
    baseline_out_dir: Path,
    stage4_out_dir: Path,
) -> tuple[Path, dict[str, str]]:
    """STAGE_5_REPORT (Local CPU): verify eval lock and render reproducible REPORT.md."""
    lock = verify_eval_lock(repo_root=repo_root, lock_path=Path(state.eval_lock_path))

    baseline_metrics = json.loads(
        (baseline_out_dir / "baseline_metrics.json").read_text(encoding="utf-8")
    )
    final_metrics = json.loads((stage4_out_dir / "final_metrics.json").read_text(encoding="utf-8"))
    merge_decision = MergeDecision.model_validate_json(
        (stage4_out_dir / "merge_decision.json").read_text(encoding="utf-8")
    )

    eval_rows: dict[str, EvalReport] = {}
    for split_key, pretty in (
        ("fleurs_ur_pk_test", "FLEURS ur_pk"),
        ("cv_ur_dev", "Common Voice Urdu dev"),
        ("cv_ur_test", "Common Voice Urdu test"),
        ("librispeech_test_clean", "LibriSpeech test-clean (EN)"),
    ):
        eval_rows[f"Baseline — {pretty}"] = EvalReport.model_validate(baseline_metrics[split_key])
        eval_rows[f"Selected — {pretty}"] = EvalReport.model_validate(final_metrics[split_key])

    fleurs_rows = load_manifest_jsonl(artifacts_dir / "manifests" / "fleurs_ur_pk_test.jsonl")
    base_preds = _load_predictions_jsonl(
        baseline_out_dir / "baseline_fleurs_ur_pk_test_predictions.jsonl"
    )
    tuned_preds = _load_predictions_jsonl(
        stage4_out_dir / "final_fleurs_ur_pk_test_predictions.jsonl"
    )
    wins, misses = select_qualitative_examples(
        fleurs_rows,
        base_preds,
        tuned_preds,
        normalizer_version="ur_v1",
        n_wins=10,
        n_misses=5,
    )

    markdown = generate_report_markdown(
        state=state,
        eval_lock=lock,
        git_commit=_git_commit_sha(repo_root),
        model_id=LFM3_MODEL_ID,
        model_revision=PINNED_LFM3_REVISION,
        eval_rows_by_label=eval_rows,
        merge_decision=merge_decision,
        wins=wins,
        misses=misses,
    )
    report_path = run_dir / "REPORT.md"
    write_report(report_path, markdown)
    return report_path, {"report_md": str(report_path)}


def _artifacts_rel_str(artifacts_dir: Path, repo_root: Path) -> str:
    try:
        return str(artifacts_dir.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return "artifacts/urdu"


def run_autonomous_pipeline(
    *,
    track: CliTrackName,
    rate_cap: float,
    total_cap: float,
    repo_root: Path,
    artifacts_dir: Path,
    run_id: str,
    gpu: str = DEFAULT_GPU_SPEC,
    image: str = DEFAULT_DOCKER_IMAGE,
    cpu: int | None = None,
    mem: str | None = None,
    disk: str | None = None,
    persist: str | None = None,
    scope_preflight_to_run: bool = False,
    dry_run: bool = False,
    executor: CommandExecutor = default_command_executor,
) -> int:
    """Drive STAGE_0_PREP -> STAGE_5_REPORT with eval lock, circuit breakers, and teardown."""
    if rate_cap <= 0.0:
        raise ValueError(f"--rate-cap must be > 0, got {rate_cap}")
    if total_cap <= 0.0:
        raise ValueError(f"--total-cap must be > 0, got {total_cap}")

    dag_track: TrackName = "track1_urdu_asr" if track == "urdu" else "track2_hinglish_asr"
    run_dir = artifacts_dir / "runs" / run_id
    lock_path = artifacts_dir / "eval_lock.json"
    bundle_path = run_dir / STAGE_BUNDLE_FILENAME
    stage3_ckpt_bundle = run_dir / STAGE3_CHECKPOINT_BUNDLE_FILENAME
    stage4_resume_bundle = run_dir / STAGE4_RESUME_OUT_BUNDLE_FILENAME
    artifacts_rel = _artifacts_rel_str(artifacts_dir, repo_root)

    budget = BargeBudgetConfig(
        gpu=gpu,
        preset=None,
        image=image,
        persist=persist,
        cpu=cpu,
        mem=mem,
        disk=disk,
        box_scope_prefix=f"{run_id}-" if scope_preflight_to_run else None,
        max_usd_hr=rate_cap,
        hard_24h_cap_usd=total_cap,
        max_retries=2,
    )

    controller = StageGateController(run_dir=run_dir, repo_root=repo_root)
    if controller.state_path.is_file():
        state = controller.load_state()
    else:
        state = controller.initialize(track=dag_track, run_id=run_id, eval_lock_path=lock_path)

    # STAGE_0_PREP (Local CPU)
    if state.next_stage == "STAGE_0_PREP":
        started_at = datetime.now(UTC).isoformat()
        if (
            lock_path.is_file()
            and (artifacts_dir / "manifests" / "fleurs_ur_pk_test.jsonl").is_file()
        ):
            lock = verify_eval_lock(repo_root=repo_root, lock_path=lock_path)
            prep_metrics: dict[str, object] = {
                "locked_manifests": len(lock.manifest_sha256s),
                "reused_existing_prep": True,
            }
            prep_artifacts = {"eval_lock": str(lock_path)}
        else:
            summary = prepare_urdu_dataset(repo_root=repo_root, artifacts_dir=artifacts_dir)
            prep_metrics = {
                "row_counts": summary.row_counts,
                "dropped_counts": summary.dropped_counts,
                "reused_existing_prep": False,
            }
            prep_artifacts = {
                "eval_lock": str(lock_path),
                **summary.manifests,
            }
        state, _ = controller.record_stage_result(
            stage="STAGE_0_PREP",
            gate_passed=True,
            metrics=prep_metrics,
            artifacts=prep_artifacts,
            started_at=started_at,
        )

    # Verify immutable eval lock and relative manifest audio paths before any remote stage.
    verify_eval_lock(repo_root=repo_root, lock_path=lock_path)
    verified_rows = verify_manifests_portable(artifacts_dir)

    if dry_run:
        pack_stage_bundle(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            bundle_path=bundle_path,
        )
        bundle_mb = bundle_path.stat().st_size / (1024.0 * 1024.0)
        print(f"[DRY-RUN] Verified immutable eval lock: {lock_path}")
        print(
            f"[DRY-RUN] Verified {verified_rows} manifest rows use portable relative audio_path "
            "(remote boxes hydrate missing WAVs directly from HF + SHA-256 verify)."
        )
        print(f"[DRY-RUN] Packed cleared stage bundle: {bundle_path} ({bundle_mb:.2f} MiB)")
        print(
            f"[DRY-RUN] Track={dag_track} run_id={run_id} gpu={gpu} "
            f"rate_cap=${rate_cap:.2f}/hr total_cap=${total_cap:.2f}"
        )
        print(
            "[DRY-RUN] Pre-flight checks before every stage: barge ls --json && barge canary --json"
        )
        for stage_name, remote_key in REMOTE_STAGE_PLAN:
            extra_puts: list[Path] = [stage3_ckpt_bundle] if remote_key == "merge_eval" else []
            planned = build_stage_commands(
                stage=stage_name,
                remote_key=remote_key,
                run_id=run_id,
                budget=budget,
                bundle_path=bundle_path,
                extra_puts=extra_puts,
                local_out_dir=run_dir / stage_name.lower() / "out",
                total_cap=total_cap,
                dry_run=True,
            )
            print(
                f"\n[DRY-RUN] {stage_name} (hours={planned.hours:g}, "
                f"budget=${planned.stage_budget_usd:.2f}):"
            )
            for cmd in planned.commands:
                print("  " + " ".join(shlex.quote(part) for part in cmd))
        print(f"\n[DRY-RUN] STAGE_5_REPORT (Local CPU) -> {run_dir / 'REPORT.md'}")
        print("[DRY-RUN] No paid GPU jobs were launched.")
        return 0

    supervisor = BargeSupervisor(
        budget=budget,
        ledger_path=run_dir / "ledger.jsonl",
        executor=executor,
        retry_delay_s=20.0 if executor is default_command_executor else 0.0,
    )

    extra_arcfiles: list[tuple[Path, str]] = []
    baseline_out_json = run_dir / "stage_1_baseline" / "out" / "baseline_metrics.json"
    if baseline_out_json.is_file():
        extra_arcfiles.append((baseline_out_json, f"{artifacts_rel}/baseline_metrics.json"))

    for stage_name, remote_key in REMOTE_STAGE_PLAN:
        if state.next_stage != stage_name:
            continue
        state = controller.assert_can_run(stage_name)
        verify_eval_lock(repo_root=repo_root, lock_path=lock_path)

        pack_stage_bundle(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            bundle_path=bundle_path,
            extra_arcfiles=extra_arcfiles,
        )

        local_out_dir = run_dir / stage_name.lower() / "out"
        local_out_dir.mkdir(parents=True, exist_ok=True)

        extra_puts_live: list[Path] = []
        if remote_key == "merge_eval":
            stage3_adapter_dir = run_dir / "stage_3_full_train" / "out" / STAGE3_ADAPTER_DIRNAME
            pack_stage3_checkpoint_bundle(
                adapter_dir=stage3_adapter_dir,
                artifacts_rel_prefix=artifacts_rel,
                bundle_path=stage3_ckpt_bundle,
            )
            extra_puts_live.append(stage3_ckpt_bundle)
            packed_resume = pack_stage4_resume_out_bundle(
                stage4_out_dir=local_out_dir,
                bundle_path=stage4_resume_bundle,
            )
            if packed_resume is not None:
                extra_puts_live.append(packed_resume)
        hours = STAGE_HOUR_CAPS[stage_name]
        stage_budget_usd = _stage_budget(hours, rate_cap, total_cap)
        box_prefix = f"{run_id}-{remote_key}".lower().replace("_", "-")
        remote_cmd = build_remote_exec_command(
            remote_key,
            stage_bundle_name=bundle_path.name,
            extra_bundle_names=[p.name for p in extra_puts_live],
        )

        try:
            supervisor.run_stage(
                stage=stage_name,
                box_prefix=box_prefix,
                tarball_path=bundle_path,
                extra_puts=extra_puts_live,
                remote_command=remote_cmd,
                hours=hours,
                stage_budget_usd=stage_budget_usd,
                local_out_dir=local_out_dir,
            )
        except CircuitBreakerTrippedError as exc:
            state, _ = controller.record_stage_result(
                stage=stage_name,
                gate_passed=False,
                metrics={},
                artifacts={},
                diagnosis=str(exc),
                clean_red_stop=True,
            )
            logger.error("Circuit breaker halted pipeline at %s: %s", stage_name, exc)
            return 2

        remote_result_path = local_out_dir / "stage_result.json"
        if not remote_result_path.is_file():
            state, _ = controller.record_stage_result(
                stage=stage_name,
                gate_passed=False,
                metrics={},
                artifacts={},
                diagnosis=f"Remote stage {stage_name} did not emit {remote_result_path}",
                clean_red_stop=True,
            )
            return 2

        remote_result = StageResult.model_validate_json(
            remote_result_path.read_text(encoding="utf-8")
        )
        state, _ = controller.record_stage_result(
            stage=stage_name,
            gate_passed=remote_result.gate_passed,
            metrics=remote_result.metrics,
            artifacts=remote_result.artifacts,
            started_at=remote_result.started_at,
            diagnosis=remote_result.diagnosis,
            clean_red_stop=(remote_result.status == "halted_clean_red"),
        )
        if not remote_result.gate_passed:
            logger.warning(
                "Hard gate halted pipeline at %s: %s", stage_name, remote_result.diagnosis
            )
            return 2

        baseline_json = local_out_dir / "baseline_metrics.json"
        if baseline_json.is_file():
            arc_entry = (baseline_json, f"{artifacts_rel}/baseline_metrics.json")
            if arc_entry not in extra_arcfiles:
                extra_arcfiles.append(arc_entry)

    if state.next_stage == "STAGE_5_REPORT":
        state = controller.assert_can_run("STAGE_5_REPORT")
        report_path, report_artifacts = run_stage5_report_local(
            repo_root=repo_root,
            artifacts_dir=artifacts_dir,
            run_dir=run_dir,
            state=state,
            baseline_out_dir=run_dir / "stage_1_baseline" / "out",
            stage4_out_dir=run_dir / "stage_4_merge_and_retention" / "out",
        )
        controller.record_stage_result(
            stage="STAGE_5_REPORT",
            gate_passed=True,
            metrics={"report_bytes": report_path.stat().st_size},
            artifacts=report_artifacts,
        )
        logger.info("Green run complete! Report written to %s", report_path)

    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous Track 1 (Urdu ASR) DAG orchestrator via Barge."
    )
    parser.add_argument("--track", choices=("urdu",), required=True)
    parser.add_argument("--rate-cap", type=float, required=True, help="Max USD/hr rate cap")
    parser.add_argument("--total-cap", type=float, required=True, help="Hard 24h USD spend cap")
    parser.add_argument(
        "--gpu",
        type=str,
        default=DEFAULT_GPU_SPEC,
        help=f"Barge GPU spec (e.g. a100:40Gi, rtx4090, a100:80Gi; default: {DEFAULT_GPU_SPEC})",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=DEFAULT_DOCKER_IMAGE,
        help=f"Docker image with PyTorch>=2.6 (default: {DEFAULT_DOCKER_IMAGE})",
    )
    parser.add_argument("--cpu", type=int, default=None, help="Optional Barge vCPU count (e.g. 4)")
    parser.add_argument("--mem", type=str, default=None, help="Optional Barge RAM size (e.g. 32Gi)")
    parser.add_argument(
        "--disk", type=str, default=None, help="Optional Barge root disk size (e.g. 40Gi)"
    )
    parser.add_argument(
        "--persist",
        type=str,
        default=None,
        help="Optional persistent /w volume size (omit for widest Akash GPU provider availability)",
    )
    parser.add_argument(
        "--scope-preflight-to-run",
        action="store_true",
        help="Only block preflight on active boxes belonging to this --run-id prefix",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify STAGE_0_PREP + eval lock and print exact barge commands without renting GPUs",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/urdu"),
        help="Artifacts directory containing manifests/ and eval_lock.json",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="urdu-track1",
        help="Deterministic run identifier for state, ledger, and box names",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    repo_root = Path.cwd().resolve()
    artifacts_dir = (
        args.artifacts_dir if args.artifacts_dir.is_absolute() else (repo_root / args.artifacts_dir)
    )
    return run_autonomous_pipeline(
        track=args.track,
        rate_cap=args.rate_cap,
        total_cap=args.total_cap,
        repo_root=repo_root,
        artifacts_dir=artifacts_dir,
        run_id=args.run_id,
        gpu=args.gpu,
        image=args.image,
        cpu=args.cpu,
        mem=args.mem,
        disk=args.disk,
        persist=args.persist,
        scope_preflight_to_run=args.scope_preflight_to_run,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_GPU_SPEC",
    "REMOTE_STAGE_PLAN",
    "STAGE3_CHECKPOINT_BUNDLE_FILENAME",
    "STAGE4_RESUME_OUT_BUNDLE_FILENAME",
    "STAGE_BUNDLE_FILENAME",
    "CliTrackName",
    "PlannedBargeStage",
    "build_arg_parser",
    "build_remote_exec_command",
    "build_stage_commands",
    "main",
    "pack_stage3_checkpoint_bundle",
    "pack_stage4_resume_out_bundle",
    "pack_stage_bundle",
    "run_autonomous_pipeline",
    "run_stage5_report_local",
    "verify_manifests_portable",
]

"""Barge spend, lifecycle, retry, and heartbeat circuit breakers for unattended GPU runs."""

from __future__ import annotations

import contextlib
import json
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lfm3_lab.train.trainer import HeartbeatPayload


class CircuitBreakerTrippedError(RuntimeError):
    """Raised when pre-flight, budget, retry, or heartbeat stall circuit breakers trip."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """Captured output of a single CLI command execution."""

    returncode: int
    stdout: str
    stderr: str


CommandExecutor = Callable[[Sequence[str]], CommandResult]


def default_command_executor(cmd: Sequence[str]) -> CommandResult:
    """Execute a subprocess command without shell interpolation."""
    proc = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    return CommandResult(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


class BargeBudgetConfig(BaseModel):
    """Hard spend and retry ceilings enforced by the Barge supervisor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpu: str = "a100:80Gi"
    preset: str | None = "pytorch"
    image: str | None = None
    persist: str | None = "50Gi"
    cpu: int | None = None
    mem: str | None = None
    disk: str | None = None
    box_scope_prefix: str | None = None
    max_usd_hr: float = Field(gt=0.0)
    hard_24h_cap_usd: float = Field(default=25.0, gt=0.0)
    max_retries: int = Field(default=2, ge=1, le=2)
    heartbeat_timeout_s: float = Field(default=600.0, gt=0.0)


class LedgerEntry(BaseModel):
    """Append-only spend and outcome record written to ledger.jsonl."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp: str
    box_name: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    attempt: int = Field(ge=1)
    cost_usd: float = Field(ge=0.0)
    outcome: str = Field(min_length=1)
    stderr_tail: str = ""


@dataclass(frozen=True, slots=True)
class StageRunOutcome:
    """Result returned when a supervised remote Barge stage completes."""

    box_name: str
    attempts: int
    cost_usd: float
    outcome: str


def _parse_json_stdout(res: CommandResult, context: str) -> dict[str, Any]:
    try:
        parsed = json.loads(res.stdout)
    except json.JSONDecodeError as exc:
        raise CircuitBreakerTrippedError(
            f"{context} returned non-JSON stdout (exit={res.returncode}): {res.stdout[:300]!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise CircuitBreakerTrippedError(f"{context} returned unexpected JSON type")
    return parsed


def _tail_lines(text: str, max_lines: int = 200) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def _parse_cost_usd(stdout: str, default: float = 0.0) -> float:
    if not stdout.strip():
        return default
    try:
        parsed = json.loads(stdout)
    except json.JSONDecodeError:
        return default
    if not isinstance(parsed, dict):
        return default
    if "cost_usd" in parsed:
        try:
            return float(parsed["cost_usd"])
        except (TypeError, ValueError):
            pass
    receipt = parsed.get("receipt")
    if isinstance(receipt, dict) and "cost_usd" in receipt:
        try:
            return float(receipt["cost_usd"])
        except (TypeError, ValueError):
            pass
    attempts = parsed.get("attempts")
    if isinstance(attempts, list) and attempts:
        attempt_costs: list[float] = []
        for item in attempts:
            if isinstance(item, dict) and "cost_usd" in item:
                with contextlib.suppress(TypeError, ValueError):
                    attempt_costs.append(float(item["cost_usd"]))
        if attempt_costs:
            return sum(attempt_costs)
    return default


def _extract_cli_error(res: CommandResult) -> str:
    parts: list[str] = []
    if res.stdout.strip():
        try:
            parsed = json.loads(res.stdout)
            if isinstance(parsed, dict):
                outcome = parsed.get("outcome")
                message = parsed.get("message")
                job_exit = parsed.get("job_exit")
                header = f"outcome={outcome}"
                if job_exit is not None:
                    header += f" job_exit={job_exit}"
                parts.append(header)
                if message:
                    parts.append(str(message))
        except json.JSONDecodeError:
            parts.append(_tail_lines(res.stdout, max_lines=50))
    if res.stderr.strip():
        parts.append(_tail_lines(res.stderr, max_lines=100))
    return _tail_lines("\n".join(parts), max_lines=200)


class BargeSupervisor:
    """Safe wrapper around runbarge enforcing pre-flight, spend cap, retries, and heartbeats."""

    def __init__(
        self,
        *,
        budget: BargeBudgetConfig,
        ledger_path: Path,
        executor: CommandExecutor = default_command_executor,
        retry_delay_s: float = 0.0,
    ) -> None:
        self._budget = budget
        self._ledger_path = ledger_path
        self._executor = executor
        self._retry_delay_s = retry_delay_s

    def cumulative_spend_usd(self) -> float:
        """Sum all recorded USD spend in ledger.jsonl."""
        if not self._ledger_path.is_file():
            return 0.0
        total = 0.0
        with self._ledger_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                entry = LedgerEntry.model_validate_json(stripped)
                total += entry.cost_usd
        return total

    def append_ledger(self, entry: LedgerEntry) -> None:
        """Append a single validated LedgerEntry to ledger.jsonl."""
        self._ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self._ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")
            handle.flush()

    def preflight_check(self, *, planned_stage_budget_usd: float) -> None:
        """Verify zero active boxes, clean canary, and remaining 24h budget before barge up."""
        ls_res = self._executor(["barge", "ls", "--json"])
        if ls_res.returncode != 0:
            raise CircuitBreakerTrippedError(
                f"Pre-flight 'barge ls --json' failed (exit={ls_res.returncode}): {ls_res.stderr}"
            )
        ls_data = _parse_json_stdout(ls_res, "barge ls --json")
        active_boxes = ls_data.get("boxes", [])
        if isinstance(active_boxes, list):
            if self._budget.box_scope_prefix is not None:
                prefix = self._budget.box_scope_prefix
                blocking = [
                    box
                    for box in active_boxes
                    if isinstance(box, dict)
                    and str(box.get("name", "")).startswith(prefix)
                    and str(box.get("phase", "")) != "create_unknown"
                ]
            else:
                blocking = active_boxes
            if len(blocking) > 0:
                raise CircuitBreakerTrippedError(
                    f"Refusing to launch: {len(blocking)} active Barge box(es) already running"
                )

        canary_res = self._executor(["barge", "canary", "--json"])
        if canary_res.returncode != 0:
            raise CircuitBreakerTrippedError(
                f"Pre-flight 'barge canary --json' tripped (exit={canary_res.returncode}): "
                f"{canary_res.stdout or canary_res.stderr}"
            )
        canary_data = _parse_json_stdout(canary_res, "barge canary --json")
        if canary_data.get("outcome") not in (None, "ok"):
            raise CircuitBreakerTrippedError(
                f"Pre-flight canary reported outcome={canary_data.get('outcome')!r}"
            )

        spent = self.cumulative_spend_usd()
        projected = spent + planned_stage_budget_usd
        if projected > self._budget.hard_24h_cap_usd + 1e-9:
            raise CircuitBreakerTrippedError(
                f"Hard 24h spend cap exceeded: spent=${spent:.2f} + "
                f"planned=${planned_stage_budget_usd:.2f} = ${projected:.2f} > "
                f"cap=${self._budget.hard_24h_cap_usd:.2f}"
            )

    def check_heartbeat_freshness(
        self,
        heartbeat_path: Path,
        *,
        now: datetime | None = None,
    ) -> HeartbeatPayload:
        """Verify remote heartbeat JSON is younger than heartbeat_timeout_s (default 10m)."""
        if not heartbeat_path.is_file():
            raise CircuitBreakerTrippedError(f"Missing heartbeat file: {heartbeat_path}")
        payload = HeartbeatPayload.model_validate_json(heartbeat_path.read_text(encoding="utf-8"))
        ts = datetime.fromisoformat(payload.timestamp)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        ref_now = now or datetime.now(UTC)
        age_s = (ref_now - ts).total_seconds()
        if age_s > self._budget.heartbeat_timeout_s:
            raise CircuitBreakerTrippedError(
                f"Heartbeat stalled for {age_s:.1f}s (> {self._budget.heartbeat_timeout_s:.1f}s) "
                f"at step={payload.step}"
            )
        return payload

    def teardown_and_collect_logs(self, box_name: str, job_name: str) -> str:
        """Pull last 200 log lines and force box teardown."""
        logs, _ = self._teardown_with_cost(box_name, job_name)
        return logs

    def _teardown_with_cost(self, box_name: str, job_name: str) -> tuple[str, float | None]:
        logs_res = self._executor(["barge", "logs", box_name, job_name, "--tail", "200"])
        down_res = self._executor(["barge", "down", box_name, "--json"])
        combined = "\n".join(part for part in (logs_res.stdout, logs_res.stderr) if part)
        cost = _parse_cost_usd(down_res.stdout, default=-1.0)
        if cost < 0.0:
            receipt_res = self._executor(["barge", "receipt", box_name, "--json"])
            cost = _parse_cost_usd(receipt_res.stdout, default=-1.0)
        return _tail_lines(combined, max_lines=200), (cost if cost >= 0.0 else None)

    def run_stage(
        self,
        *,
        stage: str,
        box_prefix: str,
        tarball_path: Path,
        extra_puts: Sequence[Path] = (),
        remote_command: str,
        hours: float,
        stage_budget_usd: float,
        local_out_dir: Path,
        heartbeat_path: Path | None = None,
        now: datetime | None = None,
    ) -> StageRunOutcome:
        """Run a Barge stage with pre-flight, max 2 retries, heartbeat check, and teardown."""
        last_stderr_tail = ""
        for attempt in range(1, self._budget.max_retries + 1):
            if attempt > 1 and self._retry_delay_s > 0.0:
                time.sleep(self._retry_delay_s)
            self.preflight_check(planned_stage_budget_usd=stage_budget_usd)
            box_name = f"{box_prefix}-a{attempt}"
            job_name = stage.lower()

            up_cmd = [
                "barge",
                "up",
                box_name,
                "--gpu",
                self._budget.gpu,
                "--hours",
                f"{hours:g}",
                "--max-usd-hr",
                f"{self._budget.max_usd_hr:g}",
                "--budget",
                f"{stage_budget_usd:g}",
            ]
            if self._budget.image:
                up_cmd.extend(["--image", self._budget.image])
            elif self._budget.preset:
                up_cmd.extend(["--preset", self._budget.preset])
            if self._budget.persist:
                up_cmd.extend(["--persist", self._budget.persist])
            if self._budget.cpu is not None:
                up_cmd.extend(["--cpu", str(self._budget.cpu)])
            if self._budget.mem:
                up_cmd.extend(["--mem", self._budget.mem])
            if self._budget.disk:
                up_cmd.extend(["--disk", self._budget.disk])
            up_cmd.append("--json")
            up_res = self._executor(up_cmd)
            if up_res.returncode != 0:
                last_stderr_tail = _extract_cli_error(up_res)
                self._executor(["barge", "down", box_name])
                self.append_ledger(
                    LedgerEntry(
                        timestamp=datetime.now(UTC).isoformat(),
                        box_name=box_name,
                        stage=stage,
                        attempt=attempt,
                        cost_usd=0.0,
                        outcome="up_failed",
                        stderr_tail=last_stderr_tail,
                    )
                )
                continue

            all_puts = [tarball_path, *extra_puts]
            box_provisioned = True
            try:
                put_failed = False
                for put_path in all_puts:
                    put_res = self._executor(["barge", "put", box_name, str(put_path)])
                    if put_res.returncode != 0:
                        last_stderr_tail = self.teardown_and_collect_logs(box_name, job_name)
                        box_provisioned = False
                        self.append_ledger(
                            LedgerEntry(
                                timestamp=datetime.now(UTC).isoformat(),
                                box_name=box_name,
                                stage=stage,
                                attempt=attempt,
                                cost_usd=stage_budget_usd * 0.05,
                                outcome="put_failed",
                                stderr_tail=last_stderr_tail,
                            )
                        )
                        put_failed = True
                        break
                if put_failed:
                    continue

                exec_res = self._executor(
                    ["barge", "exec", box_name, job_name, "--resume", remote_command]
                )
                if exec_res.returncode != 0:
                    last_stderr_tail = self.teardown_and_collect_logs(box_name, job_name)
                    box_provisioned = False
                    self.append_ledger(
                        LedgerEntry(
                            timestamp=datetime.now(UTC).isoformat(),
                            box_name=box_name,
                            stage=stage,
                            attempt=attempt,
                            cost_usd=stage_budget_usd * 0.1,
                            outcome="exec_failed",
                            stderr_tail=last_stderr_tail,
                        )
                    )
                    continue

                if heartbeat_path is not None:
                    try:
                        self.check_heartbeat_freshness(heartbeat_path, now=now)
                    except CircuitBreakerTrippedError as exc:
                        last_stderr_tail = self.teardown_and_collect_logs(box_name, job_name)
                        box_provisioned = False
                        self.append_ledger(
                            LedgerEntry(
                                timestamp=datetime.now(UTC).isoformat(),
                                box_name=box_name,
                                stage=stage,
                                attempt=attempt,
                                cost_usd=stage_budget_usd * 0.5,
                                outcome="heartbeat_stalled",
                                stderr_tail=f"{exc}\n{last_stderr_tail}".strip(),
                            )
                        )
                        continue

                # Omit --down from wait so we can pull full remote job logs on failure
                # BEFORE closing the box; always tear down in this block or finally.
                wait_res = self._executor(
                    [
                        "barge",
                        "wait",
                        box_name,
                        job_name,
                        "--get",
                        f"out/:{local_out_dir}",
                        "--json",
                    ]
                )
                if wait_res.returncode == 0:
                    down_res = self._executor(["barge", "down", box_name, "--json"])
                    box_provisioned = False
                    cost = _parse_cost_usd(
                        down_res.stdout,
                        default=_parse_cost_usd(wait_res.stdout, default=0.0),
                    )
                    self.append_ledger(
                        LedgerEntry(
                            timestamp=datetime.now(UTC).isoformat(),
                            box_name=box_name,
                            stage=stage,
                            attempt=attempt,
                            cost_usd=cost,
                            outcome="ok",
                        )
                    )
                    return StageRunOutcome(
                        box_name=box_name,
                        attempts=attempt,
                        cost_usd=cost,
                        outcome="ok",
                    )

                remote_logs, real_cost = self._teardown_with_cost(box_name, job_name)
                box_provisioned = False
                cli_err = _extract_cli_error(wait_res)
                last_stderr_tail = _tail_lines(
                    "\n".join(p for p in (cli_err, remote_logs) if p),
                    max_lines=200,
                )
                self.append_ledger(
                    LedgerEntry(
                        timestamp=datetime.now(UTC).isoformat(),
                        box_name=box_name,
                        stage=stage,
                        attempt=attempt,
                        cost_usd=real_cost if real_cost is not None else stage_budget_usd,
                        outcome=f"wait_failed_exit_{wait_res.returncode}",
                        stderr_tail=last_stderr_tail,
                    )
                )
            except BaseException:
                if box_provisioned:
                    self._executor(["barge", "down", box_name])
                raise

        raise CircuitBreakerTrippedError(
            f"Stage {stage} failed after {self._budget.max_retries} attempt(s); "
            f"box torn down. Last 200 lines of stderr:\n{last_stderr_tail}"
        )


__all__ = [
    "BargeBudgetConfig",
    "BargeSupervisor",
    "CircuitBreakerTrippedError",
    "CommandExecutor",
    "CommandResult",
    "LedgerEntry",
    "StageRunOutcome",
    "default_command_executor",
]

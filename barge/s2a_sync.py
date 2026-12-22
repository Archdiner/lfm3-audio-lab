#!/usr/bin/env python3
"""Sync s2a-3b/t4b artifacts from the barge box and score them locally, idempotently.

A shard group is fetched only once its remote row count equals the locked slice size
(400 AudioFC, 300 per Part B source, 500 LibriSpeech canary, 416 FLEURS ar_eg), so a
still-writing shard never lands locally and a re-run after an interruption resumes where
it stopped. `--watch` keeps doing this until the remote job ends, then leaves a final
`summary.json` and printed report on disk.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BOX = "s2a-b3-t4b"
DEFAULT_JOB = "t4b_eval_suite"
RUN_REL = Path("artifacts/track3/runs/s2a-3b")
AUDIOFC_TOTAL = 400
PARTB_TOTAL = 300
CANARY_TOTAL = 500
FLEURS_TOTAL = 416
TAGS: dict[str, tuple[str, ...]] = {
    "t4b": ("massive_ar", "slurp_tn", "slurp_en"),
    "t4b_a50": ("massive_ar", "slurp_tn", "slurp_en"),
    "t4b_a30": ("massive_ar", "slurp_tn", "slurp_en"),
    "s2a_a30": ("massive_ar", "slurp_tn"),
}
ROW_RE = re.compile(r"^\s*(-?\d+)\s+(\S+)\s*$")


@dataclass(frozen=True)
class Group:
    name: str
    remote_dir: str
    files: tuple[str, ...]
    local_dir: str
    expected_rows: int


def _run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def remote_counts(barge: str, box: str, remote_dir: str) -> dict[str, int]:
    """Row count per JSONL file; non-JSONL files map to -1 (existence only)."""
    script = (
        f"cd {remote_dir} 2>/dev/null || exit 0; "
        "wc -l *.jsonl 2>/dev/null; "
        'for f in *.json *.pt *.txt; do [ -f "$f" ] && echo "-1 $f"; done; true'
    )
    proc = _run([barge, "sh", box, script], check=False)
    counts: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        match = ROW_RE.match(line)
        if match:
            counts[Path(match.group(2)).name] = int(match.group(1))
    return counts


def build_groups() -> list[Group]:
    groups: list[Group] = []
    for tag, sources in TAGS.items():
        groups.append(
            Group(
                name=f"audiofc__{tag}",
                remote_dir="/w/out/raw",
                files=tuple(f"audiofc__{tag}__shard{i}.jsonl" for i in (0, 1)),
                local_dir="raw",
                expected_rows=AUDIOFC_TOTAL,
            )
        )
        for source in sources:
            groups.append(
                Group(
                    name=f"partb_{source}__native_{tag}",
                    remote_dir="/w/out/raw",
                    files=tuple(f"partb_{source}__native_{tag}__shard{i}.jsonl" for i in (0, 1)),
                    local_dir="raw",
                    expected_rows=PARTB_TOTAL,
                )
            )
    groups.append(
        Group(
            name="canary_librispeech__t4b",
            remote_dir="/w/out/canary",
            files=("librispeech_canary__t4b.jsonl",),
            local_dir="canary",
            expected_rows=CANARY_TOTAL,
        )
    )
    groups.append(
        Group(
            name="canary_fleurs_ar_eg__t4b",
            remote_dir="/w/out/canary",
            files=("fleurs_ar_eg__t4b.jsonl",),
            local_dir="canary",
            expected_rows=FLEURS_TOTAL,
        )
    )
    groups.append(
        Group(
            name="canary_fleurs_ar_eg_summary__t4b",
            remote_dir="/w/out/canary",
            files=("fleurs_ar_eg_summary__t4b.json",),
            local_dir="canary",
            expected_rows=-1,
        )
    )
    return groups


def local_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def sync(barge: str, box: str, run: Path) -> list[str]:
    counts = {
        "/w/out/raw": remote_counts(barge, box, "/w/out/raw"),
        "/w/out/canary": remote_counts(barge, box, "/w/out/canary"),
    }
    fetched: list[str] = []
    for group in build_groups():
        remote = counts[group.remote_dir]
        present = [f for f in group.files if f in remote]
        if not present:
            continue
        if group.expected_rows > 0 and sum(remote[f] for f in present) != group.expected_rows:
            continue
        target_dir = run / group.local_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        to_fetch = [
            name
            for name in present
            if not (
                (target_dir / name).exists()
                if group.expected_rows < 0
                else local_rows(target_dir / name) == remote[name]
            )
        ]
        for name in to_fetch:
            dest = target_dir / name
            proc = _run([barge, "get", box, f"{group.remote_dir}/{name}", str(dest)], check=False)
            if proc.returncode != 0:
                print(f"sync: get failed for {name}: {proc.stderr.strip()}", file=sys.stderr)
                continue
            if group.expected_rows > 0 and local_rows(dest) != remote[name]:
                print(f"sync: row mismatch for {name}", file=sys.stderr)
                continue
            fetched.append(f"{group.local_dir}/{name}")
    return fetched


def job_running(barge: str, box: str, job: str) -> bool:
    proc = _run([barge, "job", box, job], check=False)
    start = proc.stdout.find("{")
    if start < 0:
        return False
    try:
        state, _ = json.JSONDecoder().raw_decode(proc.stdout, start)
    except json.JSONDecodeError:
        return False
    return isinstance(state, dict) and bool(state.get("running"))


def score_and_report(python: str, root: Path) -> None:
    score = _run([python, "-m", "lfm3_lab.ops.s2a_score", "--repo-root", str(root)])
    print(score.stdout.strip()[:400])
    report = _run([python, "-m", "lfm3_lab.ops.s2a_report", "--repo-root", str(root)])
    print(report.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--box", default=DEFAULT_BOX)
    parser.add_argument("--job", default=DEFAULT_JOB)
    parser.add_argument("--barge", default=str(Path.home() / ".local/bin/barge"))
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--python", default=None)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    root = args.repo_root.resolve()
    run = root / RUN_REL
    python = args.python or str(root / ".venv/bin/python")

    fetched = sync(args.barge, args.box, run)
    if fetched:
        print(f"synced {len(fetched)} file(s): {', '.join(fetched)}")
    if fetched or not args.watch:
        score_and_report(python, root)
    if not args.watch:
        return 0
    while job_running(args.barge, args.box, args.job):
        time.sleep(args.interval)
        fetched = sync(args.barge, args.box, run)
        if fetched:
            print(f"synced {len(fetched)} file(s): {', '.join(fetched)}", flush=True)
            score_and_report(python, root)
    fetched = sync(args.barge, args.box, run)
    if fetched:
        print(f"synced {len(fetched)} file(s): {', '.join(fetched)}", flush=True)
    print(f"remote job {args.job} finished; final local score", flush=True)
    score_and_report(python, root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

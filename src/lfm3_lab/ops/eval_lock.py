"""Immutable eval lock enforcing anti-cheat SHA-256 verification across all stages."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from lfm3_lab.data.audio import sha256_file
from lfm3_lab.data.qa import load_manifest_jsonl
from lfm3_lab.schemas import (
    METRICS_REL_PATH as _METRICS_REL_STR,
)
from lfm3_lab.schemas import (
    NORMALIZER_REL_PATH as _NORMALIZER_REL_STR,
)
from lfm3_lab.schemas import EvalLock

NORMALIZER_REL_PATH = Path(_NORMALIZER_REL_STR)
METRICS_REL_PATH = Path(_METRICS_REL_STR)


class InvariantViolationError(RuntimeError):
    """Raised immediately if locked eval code or dev/test manifests were modified."""


def _resolve_rel(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    root_resolved = repo_root.resolve()
    try:
        return str(resolved.relative_to(root_resolved))
    except ValueError:
        return str(resolved)


def _atomic_write_json(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def create_eval_lock(
    *,
    repo_root: Path,
    dev_test_manifests: Sequence[Path],
    lock_path: Path,
) -> EvalLock:
    """Freeze SHA-256 digests of normalize.py, metrics.py, and all dev/test JSONL manifests."""
    if lock_path.exists():
        raise InvariantViolationError(
            f"Refusing to overwrite existing immutable eval lock at {lock_path}"
        )
    if not dev_test_manifests:
        raise InvariantViolationError("At least one dev or test manifest must be locked")

    norm_path = repo_root / NORMALIZER_REL_PATH
    metrics_path = repo_root / METRICS_REL_PATH
    if not norm_path.is_file():
        raise InvariantViolationError(f"Missing normalizer file to lock: {norm_path}")
    if not metrics_path.is_file():
        raise InvariantViolationError(f"Missing metrics file to lock: {metrics_path}")

    manifest_hashes: dict[str, str] = {}
    for manifest_path in dev_test_manifests:
        if not manifest_path.is_file():
            raise InvariantViolationError(f"Missing manifest file to lock: {manifest_path}")
        rows = load_manifest_jsonl(manifest_path)
        train_rows = [row.id for row in rows if row.split == "train"]
        if train_rows:
            raise InvariantViolationError(
                f"Eval lock only locks dev/test manifests; found train rows in {manifest_path}"
            )
        key = _resolve_rel(manifest_path, repo_root)
        manifest_hashes[key] = sha256_file(manifest_path)

    lock = EvalLock(
        created_at=datetime.now(UTC).isoformat(),
        normalizer_sha256=sha256_file(norm_path),
        metrics_sha256=sha256_file(metrics_path),
        manifest_sha256s=dict(sorted(manifest_hashes.items())),
    )
    _atomic_write_json(lock_path, lock.model_dump_json(indent=2) + "\n")
    return lock


def verify_eval_lock(*, repo_root: Path, lock_path: Path) -> EvalLock:
    """Verify every locked file digest matches eval_lock.json; crash on any tampering."""
    if not lock_path.is_file():
        raise InvariantViolationError(f"Missing eval lock file: {lock_path}")

    lock = EvalLock.model_validate_json(lock_path.read_text(encoding="utf-8"))
    violations: list[str] = []

    checks: list[tuple[str, Path, str]] = [
        ("normalizer", repo_root / lock.normalizer_rel_path, lock.normalizer_sha256),
        ("metrics", repo_root / lock.metrics_rel_path, lock.metrics_sha256),
    ]
    for key, expected_hash in lock.manifest_sha256s.items():
        manifest_path = Path(key)
        if not manifest_path.is_absolute():
            manifest_path = repo_root / manifest_path
        checks.append((f"manifest:{key}", manifest_path, expected_hash))

    for label, target_path, expected_hash in checks:
        if not target_path.is_file():
            violations.append(f"{label} missing at {target_path}")
            continue
        actual_hash = sha256_file(target_path)
        if actual_hash != expected_hash:
            violations.append(
                f"{label} hash mismatch at {target_path}: "
                f"expected={expected_hash}, actual={actual_hash}"
            )

    if violations:
        details = "\n".join(f"- {v}" for v in violations)
        raise InvariantViolationError(f"Eval lock verification failed:\n{details}")

    return lock


__all__ = [
    "METRICS_REL_PATH",
    "NORMALIZER_REL_PATH",
    "EvalLock",
    "InvariantViolationError",
    "create_eval_lock",
    "verify_eval_lock",
]

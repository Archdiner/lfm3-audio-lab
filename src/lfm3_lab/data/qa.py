"""Manifest JSONL IO and hard QA auditing for schema and cross-split leakage."""

from __future__ import annotations

import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from lfm3_lab.data.audio import sha256_file
from lfm3_lab.data.normalize import normalize_text
from lfm3_lab.schemas import ManifestRow, SplitName


class ManifestQAError(ValueError):
    """Raised when a manifest fails schema, normalization, or cross-split leakage checks."""

    def __init__(self, violations: Sequence[str]) -> None:
        self.violations: tuple[str, ...] = tuple(violations)
        summary = "\n".join(f"- {v}" for v in self.violations)
        super().__init__(f"Manifest QA failed with {len(self.violations)} violation(s):\n{summary}")


@dataclass(frozen=True, slots=True)
class ManifestAuditSummary:
    """Verified statistics produced by a clean manifest QA pass."""

    total_rows: int
    split_counts: dict[SplitName, int]
    unique_audio_hashes: int
    unique_speakers: int


def load_manifest_jsonl(path: Path | str) -> list[ManifestRow]:
    """Read and strictly validate every JSONL row against ManifestRow."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise ManifestQAError([f"Manifest file not found: {manifest_path}"])

    rows: list[ManifestRow] = []
    violations: list[str] = []

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                rows.append(ManifestRow.model_validate_json(stripped))
            except ValidationError as exc:
                first_error = exc.errors()[0]
                loc = ".".join(str(part) for part in first_error.get("loc", ()))
                msg = first_error.get("msg", str(exc))
                violations.append(f"{manifest_path}:{line_no} invalid schema ({loc}): {msg}")

    if violations:
        raise ManifestQAError(violations)
    return rows


def write_manifest_jsonl(rows: Sequence[ManifestRow], path: Path | str) -> str:
    """Atomically write validated ManifestRow entries to JSONL and return file SHA-256."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(row.model_dump_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return sha256_file(dest)


def audit_manifest_rows(rows: Sequence[ManifestRow]) -> ManifestAuditSummary:
    """Audit manifest rows for duplicate IDs, normalizer drift, and cross-split leakage."""
    if not rows:
        raise ManifestQAError(["Manifest contains zero rows"])

    violations: list[str] = []
    seen_ids: set[str] = set()
    hash_splits: dict[str, set[SplitName]] = defaultdict(set)
    speaker_splits: dict[str, set[SplitName]] = defaultdict(set)
    split_counter: Counter[SplitName] = Counter()

    for row in rows:
        if row.id in seen_ids:
            violations.append(f"Duplicate utterance id: {row.id!r}")
        seen_ids.add(row.id)

        expected_canonical = normalize_text(row.raw_text, row.normalizer_version)
        if row.canonical_text != expected_canonical:
            violations.append(
                f"Canonical text mismatch for id={row.id!r} ({row.normalizer_version}): "
                f"stored={row.canonical_text!r} != expected={expected_canonical!r}"
            )

        hash_splits[row.audio_sha256].add(row.split)
        speaker_splits[row.speaker_group].add(row.split)
        split_counter[row.split] += 1

    for audio_hash, splits in sorted(hash_splits.items()):
        if len(splits) > 1:
            split_list = ", ".join(sorted(splits))
            violations.append(
                f"Cross-split audio_sha256 leakage: {audio_hash} appears in splits [{split_list}]"
            )

    for speaker, splits in sorted(speaker_splits.items()):
        if len(splits) > 1:
            split_list = ", ".join(sorted(splits))
            violations.append(
                f"Cross-split speaker_group leakage: {speaker!r} appears in splits [{split_list}]"
            )

    if violations:
        raise ManifestQAError(violations)

    return ManifestAuditSummary(
        total_rows=len(rows),
        split_counts=dict(split_counter),
        unique_audio_hashes=len(hash_splits),
        unique_speakers=len(speaker_splits),
    )


def audit_manifest_files(paths: Sequence[Path | str]) -> ManifestAuditSummary:
    """Load one or more JSONL manifest files and audit them jointly across splits."""
    if not paths:
        raise ManifestQAError(["No manifest paths provided for QA audit"])

    all_rows: list[ManifestRow] = []
    violations: list[str] = []
    for path in paths:
        try:
            all_rows.extend(load_manifest_jsonl(path))
        except ManifestQAError as exc:
            violations.extend(exc.violations)

    if violations:
        raise ManifestQAError(violations)

    return audit_manifest_rows(all_rows)


__all__ = [
    "ManifestAuditSummary",
    "ManifestQAError",
    "audit_manifest_files",
    "audit_manifest_rows",
    "load_manifest_jsonl",
    "write_manifest_jsonl",
]

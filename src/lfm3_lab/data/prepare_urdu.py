"""STAGE_0_PREP: Download, validate, normalize, QA-audit, and lock Track 1 (Urdu ASR) datasets."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, ConfigDict

from lfm3_lab.data.audio import (
    AudioValidationError,
    decode_and_validate_audio_bytes,
    sha256_file,
    write_canonical_wav,
)
from lfm3_lab.data.normalize import normalize_pair
from lfm3_lab.data.qa import audit_manifest_files, load_manifest_jsonl, write_manifest_jsonl
from lfm3_lab.schemas import (
    METRICS_REL_PATH,
    NORMALIZER_REL_PATH,
    EvalLock,
    ManifestRow,
    SplitName,
)

logger = logging.getLogger(__name__)

DEFAULT_CV_REPO = "fsicoli/common_voice_22_0"
DEFAULT_FLEURS_REPO = "google/fleurs"
DEFAULT_LIBRISPEECH_REPO = "openslr/librispeech_asr"


@dataclass(frozen=True, slots=True)
class PrepDropStats:
    """Counters for clips skipped during audio/text validation."""

    kept: int
    dropped_audio: int
    dropped_empty_text: int
    dropped_missing_meta: int


class UrduPrepSummary(BaseModel):
    """Machine-readable summary of STAGE_0_PREP outputs and SHA-256 locks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifacts_dir: str
    manifests: dict[str, str]
    manifest_sha256s: dict[str, str]
    row_counts: dict[str, int]
    dropped_counts: dict[str, int]
    eval_lock_path: str
    normalizer_sha256: str
    metrics_sha256: str


def _repo_rel(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    root = repo_root.resolve()
    try:
        return str(resolved.relative_to(root))
    except ValueError:
        return str(resolved)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def build_cv_split_rows(
    tsv_path: Path,
    tar_paths: Sequence[Path],
    *,
    split: SplitName,
    audio_out_dir: Path,
    repo_root: Path,
    source_name: str = "common_voice_ur",
) -> tuple[list[ManifestRow], PrepDropStats]:
    """Stream Common Voice Urdu tar archive(s), validate audio, normalize ur_v1, and build rows."""
    meta_by_filename: dict[str, tuple[str, str]] = {}
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for rec in reader:
            clip_name = Path(rec.get("path", "")).name
            sentence = rec.get("sentence", "").strip()
            client_id = rec.get("client_id", "").strip()
            if clip_name and sentence and client_id:
                meta_by_filename[clip_name] = (client_id, sentence)

    rows: list[ManifestRow] = []
    dropped_audio = 0
    dropped_empty_text = 0
    dropped_missing_meta = 0
    seen_clip_ids: set[str] = set()

    for tar_path in tar_paths:
        with tarfile.open(tar_path, "r:*") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                meta = meta_by_filename.get(fname)
                if meta is None:
                    dropped_missing_meta += 1
                    continue
                client_id, raw_sentence = meta
                stem = Path(fname).stem
                utt_id = f"cv_ur_{split}_{stem}"
                if utt_id in seen_clip_ids:
                    continue
                seen_clip_ids.add(utt_id)

                raw_text, canonical_text = normalize_pair(raw_sentence, "ur_v1")
                if not canonical_text:
                    dropped_empty_text += 1
                    continue

                extracted = archive.extractfile(member)
                if extracted is None:
                    dropped_audio += 1
                    continue
                raw_bytes = extracted.read()
                try:
                    decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=fname)
                except AudioValidationError:
                    dropped_audio += 1
                    continue

                wav_path = audio_out_dir / f"{stem}.wav"
                write_canonical_wav(decoded.samples, wav_path)

                rows.append(
                    ManifestRow(
                        id=utt_id,
                        audio_path=_repo_rel(wav_path, repo_root),
                        audio_sha256=decoded.audio_sha256,
                        duration_s=decoded.duration_s,
                        split=split,
                        source=source_name,
                        license="CC0-1.0",
                        language="ur",
                        speaker_group=f"cv_ur:{client_id}",
                        raw_text=raw_text,
                        canonical_text=canonical_text,
                        normalizer_version="ur_v1",
                    )
                )

    rows.sort(key=lambda r: r.id)
    stats = PrepDropStats(
        kept=len(rows),
        dropped_audio=dropped_audio,
        dropped_empty_text=dropped_empty_text,
        dropped_missing_meta=dropped_missing_meta,
    )
    return rows, stats


def build_fleurs_test_rows(
    tsv_path: Path,
    tar_gz_path: Path,
    *,
    audio_out_dir: Path,
    repo_root: Path,
) -> tuple[list[ManifestRow], PrepDropStats]:
    """Stream FLEURS ur_pk test archive, validate audio, normalize ur_v1, and build test rows."""
    meta_by_filename: dict[str, tuple[str, str]] = {}
    with tsv_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            utt_group = parts[0].strip()
            fname = Path(parts[1].strip()).name
            raw_sentence = parts[2].strip()
            if utt_group and fname and raw_sentence:
                meta_by_filename[fname] = (utt_group, raw_sentence)

    rows: list[ManifestRow] = []
    dropped_audio = 0
    dropped_empty_text = 0
    dropped_missing_meta = 0
    seen_ids: set[str] = set()

    with tarfile.open(tar_gz_path, "r:*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            fname = Path(member.name).name
            meta = meta_by_filename.get(fname)
            if meta is None:
                dropped_missing_meta += 1
                continue
            utt_group, raw_sentence = meta
            stem = Path(fname).stem
            utt_id = f"fleurs_ur_pk_test_{stem}"
            if utt_id in seen_ids:
                continue
            seen_ids.add(utt_id)

            raw_text, canonical_text = normalize_pair(raw_sentence, "ur_v1")
            if not canonical_text:
                dropped_empty_text += 1
                continue

            extracted = archive.extractfile(member)
            if extracted is None:
                dropped_audio += 1
                continue
            raw_bytes = extracted.read()
            try:
                decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=fname)
            except AudioValidationError:
                dropped_audio += 1
                continue

            wav_path = audio_out_dir / f"{stem}.wav"
            write_canonical_wav(decoded.samples, wav_path)

            rows.append(
                ManifestRow(
                    id=utt_id,
                    audio_path=_repo_rel(wav_path, repo_root),
                    audio_sha256=decoded.audio_sha256,
                    duration_s=decoded.duration_s,
                    split="test",
                    source="fleurs_ur_pk",
                    license="CC-BY-4.0",
                    language="ur",
                    speaker_group=f"fleurs_ur:{utt_group}",
                    raw_text=raw_text,
                    canonical_text=canonical_text,
                    normalizer_version="ur_v1",
                )
            )

    rows.sort(key=lambda r: r.id)
    stats = PrepDropStats(
        kept=len(rows),
        dropped_audio=dropped_audio,
        dropped_empty_text=dropped_empty_text,
        dropped_missing_meta=dropped_missing_meta,
    )
    return rows, stats


def build_librispeech_test_clean_rows(
    parquet_path: Path,
    *,
    audio_out_dir: Path,
    repo_root: Path,
) -> tuple[list[ManifestRow], PrepDropStats]:
    """Read LibriSpeech test-clean parquet, validate audio, normalize en_v1, and build test rows."""
    table = pq.read_table(parquet_path, columns=["id", "speaker_id", "text", "audio"])
    records: list[dict[str, Any]] = table.to_pylist()

    rows: list[ManifestRow] = []
    dropped_audio = 0
    dropped_empty_text = 0
    seen_ids: set[str] = set()

    for rec in records:
        raw_id = str(rec["id"]).strip()
        utt_id = f"ls_test_clean_{raw_id}"
        if utt_id in seen_ids:
            continue
        seen_ids.add(utt_id)

        raw_sentence = str(rec["text"]).strip()
        raw_text, canonical_text = normalize_pair(raw_sentence, "en_v1")
        if not canonical_text:
            dropped_empty_text += 1
            continue

        audio_obj = rec["audio"]
        raw_bytes: bytes | None = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
        if not raw_bytes:
            dropped_audio += 1
            continue

        try:
            decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=utt_id)
        except AudioValidationError:
            dropped_audio += 1
            continue

        wav_path = audio_out_dir / f"{raw_id}.wav"
        write_canonical_wav(decoded.samples, wav_path)

        speaker_id = str(rec["speaker_id"]).strip()
        rows.append(
            ManifestRow(
                id=utt_id,
                audio_path=_repo_rel(wav_path, repo_root),
                audio_sha256=decoded.audio_sha256,
                duration_s=decoded.duration_s,
                split="test",
                source="librispeech_test_clean",
                license="CC-BY-4.0",
                language="en",
                speaker_group=f"ls_clean:{speaker_id}",
                raw_text=raw_text,
                canonical_text=canonical_text,
                normalizer_version="en_v1",
            )
        )

    rows.sort(key=lambda r: r.id)
    stats = PrepDropStats(
        kept=len(rows),
        dropped_audio=dropped_audio,
        dropped_empty_text=dropped_empty_text,
        dropped_missing_meta=0,
    )
    return rows, stats


def deduplicate_cross_split_rows(
    named_splits_by_priority: Sequence[tuple[str, Sequence[ManifestRow]]],
) -> tuple[dict[str, list[ManifestRow]], dict[str, int]]:
    """Enforce zero cross-split audio_sha256 or speaker_group leakage (test > dev > train)."""
    hash_owner: dict[str, SplitName] = {}
    speaker_owner: dict[str, SplitName] = {}
    seen_ids: set[str] = set()
    cleaned: dict[str, list[ManifestRow]] = {}
    dropped: dict[str, int] = {}

    for name, rows in named_splits_by_priority:
        kept: list[ManifestRow] = []
        drop_count = 0
        for row in rows:
            if row.id in seen_ids:
                drop_count += 1
                continue
            prev_hash_split = hash_owner.get(row.audio_sha256)
            if prev_hash_split is not None and prev_hash_split != row.split:
                drop_count += 1
                continue
            prev_spk_split = speaker_owner.get(row.speaker_group)
            if prev_spk_split is not None and prev_spk_split != row.split:
                drop_count += 1
                continue

            seen_ids.add(row.id)
            hash_owner[row.audio_sha256] = row.split
            speaker_owner[row.speaker_group] = row.split
            kept.append(row)

        cleaned[name] = kept
        dropped[name] = drop_count

    return cleaned, dropped


def write_or_verify_eval_lock(
    *,
    repo_root: Path,
    dev_test_manifests: Sequence[Path],
    lock_path: Path,
) -> EvalLock:
    """Write immutable eval_lock.json or verify existing lock matches byte-for-byte."""
    norm_path = repo_root / NORMALIZER_REL_PATH
    metrics_path = repo_root / METRICS_REL_PATH
    norm_sha = sha256_file(norm_path)
    metrics_sha = sha256_file(metrics_path)
    manifest_hashes = {
        _repo_rel(path, repo_root): sha256_file(path) for path in sorted(dev_test_manifests)
    }

    if lock_path.is_file():
        existing = EvalLock.model_validate_json(lock_path.read_text(encoding="utf-8"))
        if (
            existing.normalizer_sha256 != norm_sha
            or existing.metrics_sha256 != metrics_sha
            or existing.manifest_sha256s != manifest_hashes
        ):
            raise RuntimeError(
                f"Existing immutable eval lock at {lock_path} does not match current digests; "
                "refusing to overwrite."
            )
        return existing

    lock = EvalLock(
        created_at=datetime.now(UTC).isoformat(),
        normalizer_sha256=norm_sha,
        metrics_sha256=metrics_sha,
        manifest_sha256s=manifest_hashes,
    )
    _atomic_write_text(lock_path, lock.model_dump_json(indent=2) + "\n")
    return lock


def prepare_urdu_dataset(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    cv_repo: str = DEFAULT_CV_REPO,
    fleurs_repo: str = DEFAULT_FLEURS_REPO,
    librispeech_repo: str = DEFAULT_LIBRISPEECH_REPO,
) -> UrduPrepSummary:
    """Download Common Voice Urdu, FLEURS ur_pk, and LibriSpeech test-clean; QA-audit and lock."""
    manifests_dir = artifacts_dir / "manifests"
    audio_root = artifacts_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading Common Voice Urdu splits from %s ...", cv_repo)
    cv_downloads: dict[SplitName, tuple[Path, Path]] = {}
    for split in ("test", "dev", "train"):
        split_name: SplitName = split
        tsv_local = Path(
            hf_hub_download(cv_repo, f"transcript/ur/{split}.tsv", repo_type="dataset")
        )
        tar_local = Path(
            hf_hub_download(cv_repo, f"audio/ur/{split}/ur_{split}_0.tar", repo_type="dataset")
        )
        cv_downloads[split_name] = (tsv_local, tar_local)

    logger.info("Downloading FLEURS ur_pk test split from %s ...", fleurs_repo)
    fleurs_tsv = Path(hf_hub_download(fleurs_repo, "data/ur_pk/test.tsv", repo_type="dataset"))
    fleurs_tar = Path(
        hf_hub_download(fleurs_repo, "data/ur_pk/audio/test.tar.gz", repo_type="dataset")
    )

    logger.info("Downloading LibriSpeech test-clean from %s ...", librispeech_repo)
    ls_parquet = Path(
        hf_hub_download(librispeech_repo, "all/test.clean/0000.parquet", repo_type="dataset")
    )

    dropped_counts: dict[str, int] = {}

    fleurs_rows, fleurs_stats = build_fleurs_test_rows(
        fleurs_tsv,
        fleurs_tar,
        audio_out_dir=audio_root / "fleurs_ur_pk" / "test",
        repo_root=repo_root,
    )
    dropped_counts["fleurs_ur_pk_test_audio_or_text"] = (
        fleurs_stats.dropped_audio + fleurs_stats.dropped_empty_text
    )

    cv_raw: dict[str, list[ManifestRow]] = {}
    for split_key in ("test", "dev", "train"):
        split_lit: SplitName = split_key
        tsv_local, tar_local = cv_downloads[split_lit]
        rows, stats = build_cv_split_rows(
            tsv_local,
            [tar_local],
            split=split_lit,
            audio_out_dir=audio_root / "cv_ur" / split_key,
            repo_root=repo_root,
            source_name=f"cv_ur:{cv_repo}",
        )
        cv_raw[f"cv_ur_{split_key}"] = rows
        dropped_counts[f"cv_ur_{split_key}_audio_or_text"] = (
            stats.dropped_audio + stats.dropped_empty_text
        )

    ls_rows, ls_stats = build_librispeech_test_clean_rows(
        ls_parquet,
        audio_out_dir=audio_root / "librispeech" / "test_clean",
        repo_root=repo_root,
    )
    dropped_counts["librispeech_test_clean_audio_or_text"] = (
        ls_stats.dropped_audio + ls_stats.dropped_empty_text
    )

    # Deduplicate strictly across splits with priority: test > dev > train
    deduped, leakage_drops = deduplicate_cross_split_rows(
        [
            ("fleurs_ur_pk_test", fleurs_rows),
            ("cv_ur_test", cv_raw["cv_ur_test"]),
            ("cv_ur_dev", cv_raw["cv_ur_dev"]),
            ("cv_ur_train", cv_raw["cv_ur_train"]),
        ]
    )
    for key, count in leakage_drops.items():
        dropped_counts[f"{key}_cross_split_dedup"] = count

    manifest_map: dict[str, tuple[Path, Sequence[ManifestRow]]] = {
        "cv_ur_train": (manifests_dir / "cv_ur_train.jsonl", deduped["cv_ur_train"]),
        "cv_ur_dev": (manifests_dir / "cv_ur_dev.jsonl", deduped["cv_ur_dev"]),
        "cv_ur_test": (manifests_dir / "cv_ur_test.jsonl", deduped["cv_ur_test"]),
        "fleurs_ur_pk_test": (
            manifests_dir / "fleurs_ur_pk_test.jsonl",
            deduped["fleurs_ur_pk_test"],
        ),
        "librispeech_test_clean": (manifests_dir / "librispeech_test_clean.jsonl", ls_rows),
    }

    manifest_paths: dict[str, str] = {}
    manifest_sha256s: dict[str, str] = {}
    row_counts: dict[str, int] = {}
    for name, (m_path, m_rows) in manifest_map.items():
        digest = write_manifest_jsonl(m_rows, m_path)
        manifest_paths[name] = _repo_rel(m_path, repo_root)
        manifest_sha256s[name] = digest
        row_counts[name] = len(m_rows)

    # Hard QA audit across all Urdu splits jointly and English retention manifest
    audit_manifest_files(
        [
            manifests_dir / "cv_ur_train.jsonl",
            manifests_dir / "cv_ur_dev.jsonl",
            manifests_dir / "cv_ur_test.jsonl",
            manifests_dir / "fleurs_ur_pk_test.jsonl",
        ]
    )
    audit_manifest_files([manifests_dir / "librispeech_test_clean.jsonl"])

    hashes_path = artifacts_dir / "manifest_hashes.json"
    _atomic_write_text(hashes_path, json.dumps(manifest_sha256s, indent=2, sort_keys=True) + "\n")

    lock_path = artifacts_dir / "eval_lock.json"
    lock = write_or_verify_eval_lock(
        repo_root=repo_root,
        dev_test_manifests=[
            manifests_dir / "cv_ur_dev.jsonl",
            manifests_dir / "cv_ur_test.jsonl",
            manifests_dir / "fleurs_ur_pk_test.jsonl",
            manifests_dir / "librispeech_test_clean.jsonl",
        ],
        lock_path=lock_path,
    )

    return UrduPrepSummary(
        artifacts_dir=_repo_rel(artifacts_dir, repo_root),
        manifests=manifest_paths,
        manifest_sha256s=manifest_sha256s,
        row_counts=row_counts,
        dropped_counts=dropped_counts,
        eval_lock_path=_repo_rel(lock_path, repo_root),
        normalizer_sha256=lock.normalizer_sha256,
        metrics_sha256=lock.metrics_sha256,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, normalize, QA-audit, and lock Track 1 (Urdu ASR) manifests."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts/urdu"),
        help="Output directory for manifests, canonical WAVs, and eval_lock.json",
    )
    parser.add_argument(
        "--cv-repo",
        type=str,
        default=DEFAULT_CV_REPO,
        help="Hugging Face dataset repo ID for Common Voice Urdu",
    )
    parser.add_argument(
        "--fleurs-repo",
        type=str,
        default=DEFAULT_FLEURS_REPO,
        help="Hugging Face dataset repo ID for FLEURS ur_pk",
    )
    parser.add_argument(
        "--librispeech-repo",
        type=str,
        default=DEFAULT_LIBRISPEECH_REPO,
        help="Hugging Face dataset repo ID for LibriSpeech test-clean",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    repo_root = Path.cwd().resolve()
    artifacts_dir = (
        args.artifacts_dir if args.artifacts_dir.is_absolute() else (repo_root / args.artifacts_dir)
    )
    summary = prepare_urdu_dataset(
        repo_root=repo_root,
        artifacts_dir=artifacts_dir,
        cv_repo=args.cv_repo,
        fleurs_repo=args.fleurs_repo,
        librispeech_repo=args.librispeech_repo,
    )
    print(summary.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def assert_relative_audio_paths(rows: Sequence[ManifestRow]) -> None:
    """Verify every manifest audio_path is portable/relative (never /Users/... or .. traversal)."""
    bad: list[str] = []
    for row in rows:
        p = Path(row.audio_path)
        if p.is_absolute() or ".." in p.parts:
            bad.append(f"{row.id}: {row.audio_path!r}")
    if bad:
        sample = ", ".join(bad[:5])
        raise ValueError(f"Manifest contains {len(bad)} non-relative audio_path(s) (e.g. {sample})")


def _hydrate_tar_subset(
    tar_path: Path,
    needed_by_stem: dict[str, ManifestRow],
    *,
    repo_root: Path,
) -> int:
    hydrated = 0
    remaining = dict(needed_by_stem)
    with tarfile.open(tar_path, "r:*") as archive:
        for member in archive:
            if not remaining:
                break
            if not member.isfile():
                continue
            stem = Path(member.name).stem
            row = remaining.pop(stem, None)
            if row is None:
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                raise AudioValidationError(f"Could not extract {member.name} from {tar_path}")
            decoded = decode_and_validate_audio_bytes(extracted.read(), source_name=member.name)
            if decoded.audio_sha256 != row.audio_sha256:
                raise AudioValidationError(
                    f"Hydrated audio_sha256 mismatch for {row.id}: "
                    f"expected={row.audio_sha256}, actual={decoded.audio_sha256}"
                )
            write_canonical_wav(decoded.samples, repo_root / row.audio_path)
            hydrated += 1
    return hydrated


def _hydrate_librispeech_subset(
    parquet_path: Path,
    needed_by_raw_id: dict[str, ManifestRow],
    *,
    repo_root: Path,
) -> int:
    table = pq.read_table(parquet_path, columns=["id", "audio"])
    records: list[dict[str, Any]] = table.to_pylist()
    hydrated = 0
    for rec in records:
        raw_id = str(rec["id"]).strip()
        row = needed_by_raw_id.get(raw_id)
        if row is None:
            continue
        audio_obj = rec["audio"]
        raw_bytes: bytes | None = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
        if not raw_bytes:
            raise AudioValidationError(f"Missing audio bytes in parquet for {raw_id}")
        decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=row.id)
        if decoded.audio_sha256 != row.audio_sha256:
            raise AudioValidationError(
                f"Hydrated audio_sha256 mismatch for {row.id}: "
                f"expected={row.audio_sha256}, actual={decoded.audio_sha256}"
            )
        write_canonical_wav(decoded.samples, repo_root / row.audio_path)
        hydrated += 1
    return hydrated


def materialize_missing_audio_for_manifests(
    manifest_paths: Sequence[Path],
    *,
    repo_root: Path,
    cv_repo: str = DEFAULT_CV_REPO,
    fleurs_repo: str = DEFAULT_FLEURS_REPO,
    librispeech_repo: str = DEFAULT_LIBRISPEECH_REPO,
) -> int:
    """Hydrate missing canonical WAVs on a remote box directly from HF and verify SHA-256."""
    missing_cv: dict[SplitName, dict[str, ManifestRow]] = {"train": {}, "dev": {}, "test": {}}
    missing_fleurs: dict[str, ManifestRow] = {}
    missing_ls: dict[str, ManifestRow] = {}

    for m_path in manifest_paths:
        rows = load_manifest_jsonl(m_path)
        assert_relative_audio_paths(rows)
        for row in rows:
            target = repo_root / row.audio_path
            if target.is_file():
                continue
            stem = Path(row.audio_path).stem
            if row.source.startswith("cv_ur"):
                missing_cv[row.split][stem] = row
            elif row.source == "fleurs_ur_pk":
                missing_fleurs[stem] = row
            elif row.source == "librispeech_test_clean":
                missing_ls[stem] = row
            else:
                raise AudioValidationError(
                    f"Cannot hydrate unknown source {row.source!r} for missing file {target}"
                )

    hydrated = 0
    for split_key in ("train", "dev", "test"):
        split_lit: SplitName = split_key
        needed = missing_cv[split_lit]
        if not needed:
            continue
        tar_local = Path(
            hf_hub_download(
                cv_repo, f"audio/ur/{split_key}/ur_{split_key}_0.tar", repo_type="dataset"
            )
        )
        hydrated += _hydrate_tar_subset(tar_local, needed, repo_root=repo_root)

    if missing_fleurs:
        fleurs_tar = Path(
            hf_hub_download(fleurs_repo, "data/ur_pk/audio/test.tar.gz", repo_type="dataset")
        )
        hydrated += _hydrate_tar_subset(fleurs_tar, missing_fleurs, repo_root=repo_root)

    if missing_ls:
        ls_parquet = Path(
            hf_hub_download(librispeech_repo, "all/test.clean/0000.parquet", repo_type="dataset")
        )
        hydrated += _hydrate_librispeech_subset(ls_parquet, missing_ls, repo_root=repo_root)

    # Final hard verification: every referenced audio file must exist on disk now.
    still_missing: list[str] = []
    for m_path in manifest_paths:
        for row in load_manifest_jsonl(m_path):
            if not (repo_root / row.audio_path).is_file():
                still_missing.append(row.audio_path)
    if still_missing:
        sample = ", ".join(still_missing[:5])
        raise AudioValidationError(
            f"{len(still_missing)} audio file(s) still missing after hydration (e.g. {sample})"
        )
    return hydrated


__all__ = [
    "DEFAULT_CV_REPO",
    "DEFAULT_FLEURS_REPO",
    "DEFAULT_LIBRISPEECH_REPO",
    "PrepDropStats",
    "UrduPrepSummary",
    "assert_relative_audio_paths",
    "build_arg_parser",
    "build_cv_split_rows",
    "build_fleurs_test_rows",
    "build_librispeech_test_clean_rows",
    "deduplicate_cross_split_rows",
    "materialize_missing_audio_for_manifests",
    "prepare_urdu_dataset",
    "write_or_verify_eval_lock",
]

"""Track 2A dataset preparation for sqrk/mixat-tri (Gulf Arabic-English code-switching ASR)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from lfm3_lab.data.audio import (
    AudioValidationError,
    decode_and_validate_audio_bytes,
    sha256_file,
    write_canonical_wav,
)
from lfm3_lab.data.normalize import normalize_pair
from lfm3_lab.data.prepare_urdu import assert_relative_audio_paths, write_or_verify_eval_lock
from lfm3_lab.data.qa import audit_manifest_rows, load_manifest_jsonl, write_manifest_jsonl
from lfm3_lab.schemas import ManifestRow, SplitName

logger = logging.getLogger(__name__)

DEFAULT_MIXAT_REPO = "sqrk/mixat-tri"
MIXAT_LICENSE = "CC-BY-NC-SA-4.0"


@dataclass(frozen=True, slots=True)
class MixatPrepSummary:
    """Summary of Track 2A Mixat preparation and immutable eval lock."""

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


def _map_mixat_language(raw_lang: str) -> str:
    low = raw_lang.strip().lower()
    if low == "cs":
        return "ar-en"
    if low == "arabic":
        return "ar"
    if low == "english":
        return "en"
    return "ar-en"


def _speaker_group_for_mixat(split: SplitName, raw_audio_path: str) -> str:
    """Assign strictly disjoint speaker_group IDs across Part 1 (train) and Part 2 (test)."""
    stem = Path(raw_audio_path).stem
    parts = stem.split("_")
    prefix = parts[0] if parts and parts[0] else "unknown"
    if split == "test":
        # Mixat Part 2 (ThinkWithHessa) is a single female Emirati speaker.
        return f"mixat_p2:{prefix}"
    episode = parts[1] if len(parts) > 1 and parts[1] else "ep0"
    return f"mixat_p1:{prefix}_{episode}"


def _list_mixat_shards(mixat_repo: str) -> tuple[list[str], list[str]]:
    api = HfApi()
    files = sorted(api.list_repo_files(mixat_repo, repo_type="dataset"))
    train_shards = [f for f in files if f.startswith("data/train-") and f.endswith(".parquet")]
    test_shards = [f for f in files if f.startswith("data/test-") and f.endswith(".parquet")]
    if not train_shards or not test_shards:
        raise RuntimeError(
            f"Expected train-*.parquet and test-*.parquet in {mixat_repo}; "
            f"found train={len(train_shards)}, test={len(test_shards)}"
        )
    return train_shards, test_shards


def build_mixat_split_rows(
    parquet_shards: Sequence[tuple[int, Path]],
    *,
    split: SplitName,
    audio_out_dir: Path,
    repo_root: Path,
    disallowed_hashes: set[str] | None = None,
) -> tuple[list[ManifestRow], int]:
    """Process sqrk/mixat-tri parquet shards into validated ManifestRows with raw-byte SHA-256."""
    audio_out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[ManifestRow] = []
    seen_hashes: set[str] = set(disallowed_hashes or ())
    seen_ids: set[str] = set()
    dropped = 0
    source_name = "mixat_p1" if split == "train" else "mixat_p2"

    for shard_idx, parquet_path in parquet_shards:
        table = pq.read_table(
            parquet_path,
            columns=["audio", "transcript", "language"],
        )
        audios = table["audio"].to_pylist()
        transcripts = table["transcript"].to_pylist()
        languages = table["language"].to_pylist()

        for row_idx, (audio_obj, raw_transcript, raw_lang) in enumerate(
            zip(audios, transcripts, languages, strict=True)
        ):
            if not isinstance(audio_obj, dict):
                dropped += 1
                continue
            raw_bytes = audio_obj.get("bytes")
            if not isinstance(raw_bytes, bytes) or not raw_bytes:
                dropped += 1
                continue

            raw_text = str(raw_transcript or "").strip()
            if not raw_text:
                dropped += 1
                continue
            raw_pair_text, canonical_text = normalize_pair(raw_text, "ar_en_cs_v1")
            if not canonical_text:
                dropped += 1
                continue

            raw_sha = hashlib.sha256(raw_bytes).hexdigest()
            if raw_sha in seen_hashes:
                dropped += 1
                continue

            orig_name = Path(str(audio_obj.get("path") or f"{split}_{shard_idx}_{row_idx}.wav"))
            try:
                decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=orig_name.name)
            except AudioValidationError:
                dropped += 1
                continue

            clip_stem = f"s{shard_idx:02d}__{orig_name.stem}"
            utt_id = f"{source_name}_{clip_stem}"
            if utt_id in seen_ids:
                utt_id = f"{utt_id}_{row_idx:04d}"
                clip_stem = f"{clip_stem}_{row_idx:04d}"

            dest_wav = audio_out_dir / f"{clip_stem}.wav"
            if not dest_wav.is_file():
                write_canonical_wav(decoded.samples, dest_wav, sample_rate=decoded.sample_rate)

            seen_hashes.add(raw_sha)
            seen_ids.add(utt_id)
            rows.append(
                ManifestRow(
                    id=utt_id,
                    audio_path=_repo_rel(dest_wav, repo_root),
                    audio_sha256=raw_sha,
                    duration_s=decoded.duration_s,
                    split=split,
                    source=source_name,
                    license=MIXAT_LICENSE,
                    language=_map_mixat_language(str(raw_lang or "")),
                    speaker_group=_speaker_group_for_mixat(split, orig_name.name),
                    raw_text=raw_pair_text,
                    canonical_text=canonical_text,
                    normalizer_version="ar_en_cs_v1",
                )
            )
    return rows, dropped


def prepare_mixat_dataset(
    *,
    repo_root: Path,
    artifacts_dir: Path,
    mixat_repo: str = DEFAULT_MIXAT_REPO,
) -> MixatPrepSummary:
    """Download sqrk/mixat-tri, build Part 1/Part 2 manifests, run QA, and lock eval_lock.json."""
    manifests_dir = artifacts_dir / "manifests"
    audio_root = artifacts_dir / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)

    train_shard_names, test_shard_names = _list_mixat_shards(mixat_repo)
    logger.info(
        "Downloading sqrk/mixat-tri shards: train=%d, test=%d",
        len(train_shard_names),
        len(test_shard_names),
    )

    # Build Part 2 (test) FIRST so any duplicate hash is dropped from train, never test.
    test_shards: list[tuple[int, Path]] = []
    for idx, fname in enumerate(test_shard_names):
        local = Path(hf_hub_download(mixat_repo, fname, repo_type="dataset"))
        test_shards.append((idx, local))
    test_rows, test_dropped = build_mixat_split_rows(
        test_shards,
        split="test",
        audio_out_dir=audio_root / "test",
        repo_root=repo_root,
    )
    test_hashes = {row.audio_sha256 for row in test_rows}
    logger.info("Mixat Part 2 (test): kept=%d, dropped=%d", len(test_rows), test_dropped)

    train_shards: list[tuple[int, Path]] = []
    for idx, fname in enumerate(train_shard_names):
        local = Path(hf_hub_download(mixat_repo, fname, repo_type="dataset"))
        train_shards.append((idx, local))
    train_rows, train_dropped = build_mixat_split_rows(
        train_shards,
        split="train",
        audio_out_dir=audio_root / "train",
        repo_root=repo_root,
        disallowed_hashes=test_hashes,
    )
    logger.info("Mixat Part 1 (train): kept=%d, dropped=%d", len(train_rows), train_dropped)

    all_rows = [*train_rows, *test_rows]
    audit = audit_manifest_rows(all_rows)
    logger.info(
        "Mixat QA audit passed: total=%d, splits=%s, unique_hashes=%d, unique_speakers=%d",
        audit.total_rows,
        audit.split_counts,
        audit.unique_audio_hashes,
        audit.unique_speakers,
    )
    assert_relative_audio_paths(all_rows)

    p1_path = manifests_dir / "mixat_p1_train.jsonl"
    p2_path = manifests_dir / "mixat_p2_test.jsonl"
    write_manifest_jsonl(train_rows, p1_path)
    write_manifest_jsonl(test_rows, p2_path)

    manifest_paths = {
        "mixat_p1_train": _repo_rel(p1_path, repo_root),
        "mixat_p2_test": _repo_rel(p2_path, repo_root),
    }
    manifest_sha256s = {
        "mixat_p1_train": sha256_file(p1_path),
        "mixat_p2_test": sha256_file(p2_path),
    }
    _atomic_write_text(
        artifacts_dir / "manifest_hashes.json",
        json.dumps(manifest_sha256s, indent=2, sort_keys=True) + "\n",
    )

    lock_path = artifacts_dir / "eval_lock.json"
    lock = write_or_verify_eval_lock(
        repo_root=repo_root,
        dev_test_manifests=[p2_path],
        lock_path=lock_path,
    )
    return MixatPrepSummary(
        artifacts_dir=_repo_rel(artifacts_dir, repo_root),
        manifests=manifest_paths,
        manifest_sha256s=manifest_sha256s,
        row_counts={"mixat_p1_train": len(train_rows), "mixat_p2_test": len(test_rows)},
        dropped_counts={"mixat_p1_train": train_dropped, "mixat_p2_test": test_dropped},
        eval_lock_path=_repo_rel(lock_path, repo_root),
        normalizer_sha256=lock.normalizer_sha256,
        metrics_sha256=lock.metrics_sha256,
    )


def materialize_missing_mixat_audio(
    rows: Sequence[ManifestRow],
    *,
    repo_root: Path,
    mixat_repo: str = DEFAULT_MIXAT_REPO,
) -> int:
    """Hydrate missing Mixat WAV files on a remote box from only the required HF parquet shards."""
    needed_by_split_shard: dict[tuple[str, int], dict[str, tuple[Path, str]]] = {}
    for row in rows:
        audio_path = Path(row.audio_path)
        full_path = audio_path if audio_path.is_absolute() else (repo_root / audio_path)
        if full_path.is_file():
            continue
        stem = full_path.stem
        if not stem.startswith("s") or "__" not in stem:
            raise AudioValidationError(
                f"Cannot parse Mixat shard index from audio_path={row.audio_path!r}"
            )
        shard_str, orig_stem = stem.split("__", 1)
        shard_idx = int(shard_str[1:])
        hf_split = "train" if row.split == "train" else "test"
        needed_by_split_shard.setdefault((hf_split, shard_idx), {})[orig_stem] = (
            full_path,
            row.audio_sha256,
        )

    if not needed_by_split_shard:
        return 0

    train_shards, test_shards = _list_mixat_shards(mixat_repo)
    hydrated = 0
    for (hf_split, shard_idx), targets in sorted(needed_by_split_shard.items()):
        shard_list = train_shards if hf_split == "train" else test_shards
        fname = shard_list[shard_idx]
        logger.info("Hydrating %d missing clips from %s:%s ...", len(targets), mixat_repo, fname)
        local_pq = Path(hf_hub_download(mixat_repo, fname, repo_type="dataset"))
        table = pq.read_table(local_pq, columns=["audio"])
        audios = table["audio"].to_pylist()
        matched_stems: set[str] = set()
        for row_idx, audio_obj in enumerate(audios):
            if not isinstance(audio_obj, dict):
                continue
            orig_stem = Path(str(audio_obj.get("path") or f"{hf_split}_{shard_idx}_{row_idx}")).stem
            target = targets.get(orig_stem)
            if target is None:
                # Handle collision-suffixed stems ({orig_stem}_{row_idx:04d})
                target = targets.get(f"{orig_stem}_{row_idx:04d}")
                if target is None:
                    continue
                matched_key = f"{orig_stem}_{row_idx:04d}"
            else:
                matched_key = orig_stem
            dest_path, expected_sha = target
            raw_bytes = audio_obj.get("bytes")
            if not isinstance(raw_bytes, bytes) or not raw_bytes:
                raise AudioValidationError(f"Missing audio bytes in {fname} for {orig_stem}")
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_sha != expected_sha:
                raise AudioValidationError(
                    f"audio_sha256 mismatch for {dest_path.name}: "
                    f"expected={expected_sha}, actual={actual_sha}"
                )
            decoded = decode_and_validate_audio_bytes(raw_bytes, source_name=dest_path.name)
            write_canonical_wav(decoded.samples, dest_path, sample_rate=decoded.sample_rate)
            matched_stems.add(matched_key)
            hydrated += 1
        missing = sorted(set(targets.keys()) - matched_stems)
        if missing:
            raise AudioValidationError(
                f"Failed to hydrate {len(missing)} clips from {fname}, e.g. {missing[:5]}"
            )
    return hydrated


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download sqrk/mixat-tri, build portable manifests, audit QA, and lock eval."
    )
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/mixat"))
    parser.add_argument("--mixat-repo", type=str, default=DEFAULT_MIXAT_REPO)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    repo_root = Path.cwd().resolve()
    artifacts_dir = (
        args.artifacts_dir if args.artifacts_dir.is_absolute() else (repo_root / args.artifacts_dir)
    )
    summary = prepare_mixat_dataset(
        repo_root=repo_root,
        artifacts_dir=artifacts_dir,
        mixat_repo=args.mixat_repo,
    )
    print(json.dumps(asdict(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MIXAT_REPO",
    "MIXAT_LICENSE",
    "MixatPrepSummary",
    "build_mixat_split_rows",
    "load_manifest_jsonl",
    "materialize_missing_mixat_audio",
    "prepare_mixat_dataset",
]

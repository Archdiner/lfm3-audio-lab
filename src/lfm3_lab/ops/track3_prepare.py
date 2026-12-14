"""Build and lock every diag-3a input before any GPU time is spent.

Outputs under `artifacts/track3/`:
- `slurp_tool_catalog.json`: the 59 SLURP-ontology tools (intent and slot-type names only).
- `manifests/audiofc_slice.jsonl`: 400 AudioFC scenario ids with per-turn audio hashes.
- `manifests/partb_{source}.jsonl`: 300 references per source (row index, speaker, audio hash,
  candidate tools, gold-call hash). No transcripts or slot values: SLURP-TN is CC BY-NC-ND 4.0, so
  gold calls are rebuilt from the pinned upstream parquet whenever they are needed.
- `audio/partb/...`: gitignored audio for the GPU box and the local cascade.
- `eval_lock.json`: sha256 of every manifest, the catalog, the grading code and the vendored
  official scorer, plus every upstream revision.

Run `python -m lfm3_lab.ops.track3_prepare` to build and `--verify` to check the lock.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from lfm3_lab.data.audio import sha256_file
from lfm3_lab.data.track3_sources import (
    PART_B_SOURCES,
    SLURP_METADATA_URL,
    SOURCE_FILES,
    PartBSource,
    PinnedFile,
    SourceRow,
    iter_source_rows,
)
from lfm3_lab.eval.audiofc_grade import AUDIOFC_DATASET, AUDIOFC_REVISION
from lfm3_lab.eval.slurp_tools import (
    INTENT_DESCRIPTIONS,
    SLOT_DESCRIPTIONS,
    build_tool_catalog,
    call_sha256,
    candidate_tool_names,
    gold_call,
    has_repeated_slot_type,
)

SEED_PREFIX = "diag-3a"
PART_B_PER_SOURCE = 300
# CC BY-NC-ND 4.0: committed manifests carry no labels; gold is rebuilt from the local cache.
LABELS_NOT_COMMITTED: frozenset[str] = frozenset({"slurp_tn"})
AUDIOFC_PARQUET = PinnedFile(AUDIOFC_DATASET, "dataset", AUDIOFC_REVISION, "data/v1.0.parquet")
AUDIOFC_TAKE_ALL = (
    "clarification_required",
    "confirmation_required",
    "no_applicable_tool",
    "sequential_dependent_calls",
)
AUDIOFC_SAMPLED = (
    "single_turn_single_call",
    "multi_turn_single_call",
    "single_turn_parallel_calls",
    "multi_turn_parallel_calls",
)
AUDIOFC_SAMPLED_TOTAL = 160
MODEL_PINS = {
    "LiquidAI/LFM3-Audio-2B": "58b8831d765fdb2e68e67595b0ff638616c7f8ce",
    "LiquidAI/LFM3-1.7B": "f382538cba9c99c6706a608e91c567c7b530b751",
    "CohereLabs/cohere-transcribe-2.0-nano": "auto-resolved; recorded per run",
}
LOCKED_CODE = (
    "src/lfm3_lab/eval/tool_xml.py",
    "src/lfm3_lab/eval/slurp_tools.py",
    "src/lfm3_lab/eval/audiofc_grade.py",
    "src/lfm3_lab/eval/track3_stats.py",
    "src/lfm3_lab/data/track3_sources.py",
    "src/lfm3_lab/ops/track3_prepare.py",
    "src/lfm3_lab/ops/track3_gpu.py",
    "src/lfm3_lab/ops/track3_cascade.py",
    "third_party/audio_fc/audio_fc/interaction.py",
    "third_party/audio_fc/audio_fc/scoring.py",
)


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SEED_PREFIX}:{key}".encode()).hexdigest()


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def largest_remainder(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Proportional allocation of `total` across `counts`, ties broken by key order."""
    pool = sum(counts.values())
    exact = {k: total * v / pool for k, v in counts.items()}
    alloc = {k: math.floor(x) for k, x in exact.items()}
    by_remainder = sorted(counts, key=lambda k: (-(exact[k] - alloc[k]), k))
    for key in by_remainder[: total - sum(alloc.values())]:
        alloc[key] += 1
    return alloc


def select_audiofc(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_task[str(row["task"])].append(row)
    quota = largest_remainder({t: len(by_task[t]) for t in AUDIOFC_SAMPLED}, AUDIOFC_SAMPLED_TOTAL)
    chosen: list[Mapping[str, Any]] = []
    for task in AUDIOFC_TAKE_ALL:
        chosen.extend(by_task[task])
    for task in AUDIOFC_SAMPLED:
        ranked = sorted(by_task[task], key=lambda r: _rank(f"audiofc:{r['id']}"))
        chosen.extend(ranked[: quota[task]])
    return sorted(chosen, key=lambda r: str(r["id"]))


def build_audiofc_manifest(out_dir: Path) -> list[dict[str, Any]]:
    path = AUDIOFC_PARQUET.local_path()
    audio_cols = [c for c in pq.read_schema(path).names if c.startswith("user_audio_")]
    audio_cols = [c for c in audio_cols if c != "user_audio_turn_ids"]
    table = pq.read_table(path, columns=["id", "task", "user_audio_turn_ids", *audio_cols])
    selected = select_audiofc(table.to_pylist())
    manifest = []
    for row in selected:
        audio = [
            hashlib.sha256(bytes(row[c]["bytes"])).hexdigest()
            for c in audio_cols
            if row[c] is not None and row[c].get("bytes")
        ]
        manifest.append({"id": row["id"], "task": row["task"], "audio_sha256": audio})
    _write_jsonl(out_dir / "manifests" / "audiofc_slice.jsonl", manifest)
    return manifest


def eligible(row: SourceRow) -> bool:
    return (
        row.intent in INTENT_DESCRIPTIONS
        and all(slot in SLOT_DESCRIPTIONS and value for slot, value in row.slots)
        and not has_repeated_slot_type(row.slots)
    )


def select_part_b(rows: Sequence[SourceRow], n: int) -> list[SourceRow]:
    """Hash-ranked, then round-robin across speakers so every speaker is represented evenly."""
    by_speaker: dict[str, list[SourceRow]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: _rank(f"partb:{r.item_id}")):
        by_speaker[row.speaker_group].append(row)
    order = sorted(by_speaker, key=lambda s: _rank(f"speaker:{s}"))
    chosen: list[SourceRow] = []
    depth = 0
    while len(chosen) < n:
        added = False
        for speaker in order:
            if depth < len(by_speaker[speaker]) and len(chosen) < n:
                chosen.append(by_speaker[speaker][depth])
                added = True
        if not added:
            raise ValueError(f"Only {len(chosen)} eligible rows; need {n}")
        depth += 1
    return sorted(chosen, key=lambda r: r.item_id)


def slurp_metadata(scratch: Path) -> Path:
    path = scratch / "slurp_metadata.json"
    if not path.exists():
        scratch.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SLURP_METADATA_URL, path)
    return path


def build_part_b(out_dir: Path, metadata: Path) -> dict[PartBSource, list[dict[str, Any]]]:
    all_rows = {s: list(iter_source_rows(s, slurp_metadata=metadata)) for s in PART_B_SOURCES}
    slot_types: dict[str, set[str]] = defaultdict(set)
    for rows in all_rows.values():
        for row in rows:
            if eligible(row):
                slot_types[row.intent].update(slot for slot, _ in row.slots)
    catalog = build_tool_catalog(slot_types)
    catalog_path = out_dir / "slurp_tool_catalog.json"
    catalog_path.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    names = sorted(catalog)
    manifests: dict[PartBSource, list[dict[str, Any]]] = {}
    transcripts: list[dict[str, str]] = []
    for source, rows in all_rows.items():
        manifest = []
        for row in select_part_b([r for r in rows if eligible(r)], PART_B_PER_SOURCE):
            rel = Path("audio") / "partb" / source / f"{row.item_id}.{row.audio_ext}"
            dest = out_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(row.audio_bytes)
            transcripts.append({"id": row.item_id, "transcript": row.transcript})
            entry: dict[str, Any] = {
                "item_id": row.item_id,
                "source": source,
                "row_index": row.row_index,
                "speaker_group": row.speaker_group,
                "audio_relpath": str(rel),
                "audio_sha256": hashlib.sha256(row.audio_bytes).hexdigest(),
                "candidate_tools": candidate_tool_names(row.item_id, row.intent, names),
            }
            if source not in LABELS_NOT_COMMITTED:
                entry["gold_intent"] = row.intent
                entry["gold_call_sha256"] = call_sha256(gold_call(row.intent, row.slots))
            manifest.append(entry)
        _write_jsonl(out_dir / "manifests" / f"partb_{source}.jsonl", manifest)
        manifests[source] = manifest
    _write_jsonl(out_dir / "audio" / "partb" / "gold_transcripts.jsonl", transcripts)
    return manifests


def _lock_files(repo_root: Path, out_dir: Path) -> dict[str, str]:
    paths = [repo_root / p for p in LOCKED_CODE]
    paths.append(out_dir / "slurp_tool_catalog.json")
    paths.extend(sorted((out_dir / "manifests").glob("*.jsonl")))
    return {str(p.relative_to(repo_root)): sha256_file(p) for p in paths}


def write_lock(repo_root: Path, out_dir: Path) -> dict[str, Any]:
    upstream = [
        {
            "repo_id": f.repo_id,
            "revision": f.revision,
            "file": f.filename,
            "sha256": sha256_file(f.local_path()),
        }
        for f in (AUDIOFC_PARQUET, *(f for s in PART_B_SOURCES for f in SOURCE_FILES[s]))
    ]
    lock = {
        "run": "diag-3a",
        "files": _lock_files(repo_root, out_dir),
        "upstream_data": upstream,
        "slurp_metadata": {"url": SLURP_METADATA_URL},
        "models": MODEL_PINS,
        "official_harness": "Liquid4All/audio-fc@14871d48c967ee2adff5ffff497bb8bb1329aa25",
    }
    (out_dir / "eval_lock.json").write_text(
        json.dumps(lock, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return lock


def verify_lock(repo_root: Path, out_dir: Path) -> None:
    lock = json.loads((out_dir / "eval_lock.json").read_text(encoding="utf-8"))
    current = _lock_files(repo_root, out_dir)
    drift = {k for k in set(lock["files"]) | set(current) if lock["files"].get(k) != current.get(k)}
    if drift:
        raise SystemExit(f"eval_lock drift: {sorted(drift)}")
    for source in PART_B_SOURCES:
        for line in (out_dir / "manifests" / f"partb_{source}.jsonl").read_text().splitlines():
            item = json.loads(line)
            if sha256_file(out_dir / item["audio_relpath"]) != item["audio_sha256"]:
                raise SystemExit(f"audio drift: {item['item_id']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    repo_root: Path = args.repo_root.resolve()
    out_dir = repo_root / "artifacts" / "track3"
    if args.verify:
        verify_lock(repo_root, out_dir)
        print("eval_lock OK")
        return 0
    audiofc = build_audiofc_manifest(out_dir)
    part_b = build_part_b(out_dir, slurp_metadata(out_dir / "audio"))
    write_lock(repo_root, out_dir)
    print(json.dumps({"audiofc": len(audiofc), **{s: len(m) for s, m in part_b.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

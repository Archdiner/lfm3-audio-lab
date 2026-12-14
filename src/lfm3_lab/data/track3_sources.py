"""Read-only adapters over the pinned upstream Part B sources (SLURP, Speech-MASSIVE, SLURP-TN).

Rows are yielded in upstream order with their raw annotations. Nothing here is written to the
repository: SLURP-TN is CC BY-NC-ND 4.0, so downstream code stores only row indices and hashes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

PartBSource = Literal["slurp_en", "massive_ar", "slurp_tn"]
PART_B_SOURCES: tuple[PartBSource, ...] = ("slurp_en", "massive_ar", "slurp_tn")


@dataclass(frozen=True, slots=True)
class PinnedFile:
    repo_id: str
    repo_type: Literal["dataset", "model"]
    revision: str
    filename: str

    local_only: bool = False

    def local_path(self) -> Path:
        return Path(
            hf_hub_download(
                self.repo_id,
                self.filename,
                repo_type=self.repo_type,
                revision=self.revision,
                local_files_only=self.local_only,
            )
        )


_SLURP = ("marcel-gohsen/slurp", "6ee060bbac668abfd2f32d8fefb980d1699c32b5")
_MASSIVE = ("FBK-MT/Speech-MASSIVE-test", "2e6d34fb35e3ac7021980fb018e7894b151a5c8e")
_TN = ("Elyadata/SLURP-TN", "a5c2ec062fa91b5a51b7c914859eb1e6525a6f5d")

SOURCE_FILES: dict[PartBSource, tuple[PinnedFile, ...]] = {
    "slurp_en": tuple(
        PinnedFile(_SLURP[0], "dataset", _SLURP[1], f"data/test-0000{i}-of-00002.parquet")
        for i in range(2)
    ),
    "massive_ar": tuple(
        PinnedFile(_MASSIVE[0], "dataset", _MASSIVE[1], f"ar-SA/test-0000{i}-of-00003.parquet")
        for i in range(3)
    ),
    # Read-only from the local HF cache: SLURP-TN is never re-downloaded or redistributed.
    "slurp_tn": (
        PinnedFile(_TN[0], "dataset", _TN[1], "data/test-00000-of-00001.parquet", local_only=True),
    ),
}

SLURP_METADATA_URL = (
    "https://raw.githubusercontent.com/pswietojanski/slurp/"
    "8eb16545762be97ace75334109d73824217311f1/dataset/slurp/metadata.json"
)

_BRACKET_RE = re.compile(r"\[\s*([^:\]]+?)\s*:\s*([^\]]*?)\s*\]")
_TN_SPEAKER_RE = re.compile(r"-(\d+)\.wav$")


@dataclass(frozen=True, slots=True)
class SourceRow:
    source: PartBSource
    row_index: int
    item_id: str
    speaker_group: str
    transcript: str
    intent: str
    slots: tuple[tuple[str, str], ...]
    audio_bytes: bytes
    audio_ext: str


def _brackets(annotation: str) -> tuple[tuple[str, str], ...]:
    return tuple((s.strip(), v.strip()) for s, v in _BRACKET_RE.findall(annotation))


def _rows(files: tuple[PinnedFile, ...], columns: list[str]) -> Iterator[dict[str, object]]:
    for pinned in files:
        yield from pq.read_table(pinned.local_path(), columns=columns).to_pylist()


def _slurp_speakers(metadata_path: Path) -> dict[str, str]:
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {
        recording: str(info["usrid"])
        for entry in meta.values()
        for recording, info in entry["recordings"].items()
    }


def iter_source_rows(source: PartBSource, *, slurp_metadata: Path) -> Iterator[SourceRow]:
    """All rows of one source in upstream order. SLURP keeps one headset recording per sentence."""
    if source == "slurp_en":
        speakers = _slurp_speakers(slurp_metadata)
        seen: set[int] = set()
        cols = ["id", "transcript", "audio", "intent", "slots:"]
        for index, row in enumerate(_rows(SOURCE_FILES[source], cols)):
            audio = row["audio"]
            assert isinstance(audio, dict)
            path = str(audio["path"])
            slurp_id = int(str(row["id"]))
            if not path.endswith("-headset.flac") or slurp_id in seen:
                continue
            seen.add(slurp_id)
            slot_list = row["slots:"]
            assert isinstance(slot_list, list)
            yield SourceRow(
                source=source,
                row_index=index,
                item_id=f"slurp_en_{slurp_id}",
                speaker_group=f"slurp:{speakers[path]}",
                transcript=str(row["transcript"]),
                intent=str(row["intent"]),
                slots=tuple(
                    (s.split("=", 1)[0].strip(), s.split("=", 1)[1].strip()) for s in slot_list
                ),
                audio_bytes=bytes(audio["bytes"]),
                audio_ext="flac",
            )
    elif source == "massive_ar":
        cols = ["id", "intent_str", "utt", "annot_utt", "speaker_id", "is_validated", "audio"]
        for index, row in enumerate(_rows(SOURCE_FILES[source], cols)):
            if not row["is_validated"]:
                continue
            audio = row["audio"]
            assert isinstance(audio, dict)
            yield SourceRow(
                source=source,
                row_index=index,
                item_id=f"massive_ar_{row['id']}",
                speaker_group=f"massive:{row['speaker_id']}",
                transcript=str(row["utt"]),
                intent=str(row["intent_str"]),
                slots=_brackets(str(row["annot_utt"])),
                audio_bytes=bytes(audio["bytes"]),
                audio_ext="wav",
            )
    else:
        cols = ["audio", "tun_transcription", "tun_slu_annoation", "intent"]
        for index, row in enumerate(_rows(SOURCE_FILES[source], cols)):
            audio = row["audio"]
            assert isinstance(audio, dict)
            match = _TN_SPEAKER_RE.search(str(audio["path"]))
            if match is None:
                raise ValueError(f"SLURP-TN path without speaker suffix: {audio['path']!r}")
            yield SourceRow(
                source=source,
                row_index=index,
                item_id=f"slurp_tn_{index}",
                speaker_group=f"slurp_tn:{match.group(1)}",
                transcript=str(row["tun_transcription"]),
                intent=str(row["intent"]),
                slots=_brackets(str(row["tun_slu_annoation"])),
                audio_bytes=bytes(audio["bytes"]),
                audio_ext="wav",
            )

"""Versioned, symmetric, idempotent text normalizers for Urdu, Hinglish, English, and Ar-En CS."""

from __future__ import annotations

import re
import unicodedata

from lfm3_lab.schemas import NormalizerVersion

_WHITESPACE_RE = re.compile(r"\s+")

_URDU_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh U+064A -> Urdu yeh U+06CC
        "\u0649": "\u06cc",  # Alef maksura U+0649 -> Urdu yeh U+06CC
        "\u06d0": "\u06cc",  # Pashto yeh U+06D0 -> Urdu yeh U+06CC
        "\u0643": "\u06a9",  # Arabic kaf U+0643 -> Urdu kaf U+06A9
        "\u06aa": "\u06a9",  # Swash kaf U+06AA -> Urdu kaf U+06A9
        "\u0647": "\u06c1",  # Arabic heh U+0647 -> Urdu heh goal U+06C1
        "\u06c0": "\u06c1",  # Heh with yeh above U+06C0 -> U+06C1
        "\u0629": "\u06c1",  # Teh marbuta U+0629 -> U+06C1
        "\u0623": "\u0627",  # Alef with hamza above U+0623 -> U+0627
        "\u0625": "\u0627",  # Alef with hamza below U+0625 -> U+0627
        "\u0671": "\u0627",  # Alef wasla U+0671 -> U+0627
        "\u200c": " ",  # ZWNJ -> word boundary space for consistent tokenization
    }
)

_URDU_STRIP_RE = re.compile(
    r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b\u200d-\u200f\u061c\ufeff]"
)

_URDU_PUNCT_RE = re.compile(
    r"[\u060c\u061b\u061f\u06d4\u066a-\u066d!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~"
    r"\u00ab\u00bb\u201c\u201d\u2018\u2019\u2014\u2013\u2026]"
)

_HINGLISH_STRIP_RE = re.compile(r"[\u200b-\u200f\ufeff]")
_HINGLISH_PUNCT_RE = re.compile(
    r"(?:(?<![a-z])'(?![a-z])|(?<![a-z])'(?=[a-z])|(?<=[a-z])'(?![a-z])|"
    r"[\u0964\u0965\u0970!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~"
    r"\u201c\u201d\u2018\u2019\u2014\u2013\u2026])"
)

_EN_PUNCT_RE = re.compile(
    r"(?:(?<![a-z])'(?![a-z])|(?<![a-z])'(?=[a-z])|(?<=[a-z])'(?![a-z])|"
    r"[!\"#$%&()*+,\-./:;<=>?@\[\\\]^_`{|}~"
    r"\u201c\u201d\u2018\u2019\u2014\u2013\u2026])"
)

_AR_EN_CS_CHAR_MAP = str.maketrans(
    {
        "\u0623": "\u0627",  # ALEF WITH HAMZA ABOVE -> ALEF
        "\u0625": "\u0627",  # ALEF WITH HAMZA BELOW -> ALEF
        "\u0622": "\u0627",  # ALEF WITH MADDA ABOVE -> ALEF
        "\u0671": "\u0627",  # ALEF WASLA -> ALEF
        "\u0649": "\u064a",  # ALEF MAKSURA -> YEH
        "\u0629": "\u0647",  # TEH MARBUTA -> HEH
    }
)
_AR_EN_CS_STRIP_RE = re.compile(
    r"[\u0610-\u061a\u0640\u064b-\u065f\u0670\u06d6-\u06ed\u200b-\u200f\u061c\ufeff]"
)
_AR_EN_CS_PUNCT_RE = re.compile(
    r"[\u060c\u061b\u061f\u06d4\u066a-\u066d!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~"
    r"\u00ab\u00bb\u201c\u201d\u2018\u2019\u2014\u2013\u2026]"
)
_AR_TO_LATIN_BOUNDARY_RE = re.compile(r"(?<=[\u0600-\u06ff])(?=[a-z])")
_LATIN_TO_AR_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=[\u0600-\u06ff])")


def normalize_ur_v1(text: str) -> str:
    """Normalize Urdu text: NFC, yeh/kaf/heh/alef unification, diacritic/punct/space cleanup."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = _URDU_STRIP_RE.sub("", normalized)
    normalized = normalized.translate(_URDU_CHAR_MAP)
    normalized = _URDU_PUNCT_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_hinglish_v1(text: str) -> str:
    """Normalize Hinglish text while preserving Devanagari and Latin scripts intact."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = _HINGLISH_STRIP_RE.sub("", normalized)
    normalized = normalized.lower()
    normalized = _HINGLISH_PUNCT_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_en_v1(text: str) -> str:
    """Normalize English text for LibriSpeech retention evaluation."""
    normalized = unicodedata.normalize("NFC", text).lower()
    normalized = _EN_PUNCT_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_ar_en_cs_v1(text: str) -> str:
    """Symmetric Arabic-English CS normalizer: NFC, strip tashkeel/tatweel, unify alef/yeh/teh,
    lowercase Latin, strip punctuation, and enforce spaces across Arabic<->Latin boundaries.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = _AR_EN_CS_STRIP_RE.sub("", normalized)
    normalized = normalized.translate(_AR_EN_CS_CHAR_MAP)
    normalized = normalized.lower()
    normalized = _AR_EN_CS_PUNCT_RE.sub(" ", normalized)
    normalized = _AR_TO_LATIN_BOUNDARY_RE.sub(" ", normalized)
    normalized = _LATIN_TO_AR_BOUNDARY_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_text(text: str, version: NormalizerVersion) -> str:
    """Dispatch text normalization strictly by version identifier."""
    if version == "ur_v1":
        return normalize_ur_v1(text)
    if version == "hinglish_v1":
        return normalize_hinglish_v1(text)
    if version == "en_v1":
        return normalize_en_v1(text)
    if version == "ar_en_cs_v1":
        return normalize_ar_en_cs_v1(text)
    raise ValueError(f"Unsupported normalizer version: {version!r}")


def normalize_pair(raw_text: str, version: NormalizerVersion) -> tuple[str, str]:
    """Return (raw_text, canonical_text) so both forms are always preserved together."""
    return raw_text, normalize_text(raw_text, version)


__all__ = [
    "normalize_ar_en_cs_v1",
    "normalize_en_v1",
    "normalize_hinglish_v1",
    "normalize_pair",
    "normalize_text",
    "normalize_ur_v1",
]

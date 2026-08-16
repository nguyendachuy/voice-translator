"""
src/config/language_codes.py — Mapping mã ngôn ngữ chuẩn sang mã riêng provider.
"""

from __future__ import annotations


_WHISPER_CODES = {
    "vi": "vi",
    "en": "en",
}

_NLLB_CODES = {
    "vi": "vie_Latn",
    "en": "eng_Latn",
}

_ALIASES = {
    "vie": "vi",
    "vie_latn": "vi",
    "eng": "en",
    "eng_latn": "en",
}


def _normalize(code: str) -> str:
    raw = code.strip().lower()
    if not raw:
        raise ValueError("Mã ngôn ngữ rỗng")
    base = raw.split("_")[0]
    return _ALIASES.get(raw, _ALIASES.get(base, base))


def to_whisper_code(code: str) -> str:
    normalized = _normalize(code)
    if normalized not in _WHISPER_CODES:
        raise ValueError(f"Không hỗ trợ mã ngôn ngữ cho Whisper: {code}")
    return _WHISPER_CODES[normalized]


def to_nllb_code(code: str) -> str:
    normalized = _normalize(code)
    if normalized not in _NLLB_CODES:
        raise ValueError(f"Không hỗ trợ mã ngôn ngữ cho NLLB: {code}")
    return _NLLB_CODES[normalized]

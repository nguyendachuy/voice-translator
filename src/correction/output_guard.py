"""Guard dùng chung để không cho output LLM làm hỏng transcript STT."""

from __future__ import annotations

import re

_PROMPT_MARKERS = (
    "you are an asr correction",
    "only return exactly one line",
    "conversation context:",
    "current asr transcript:",
    "corrected transcript:",
    "khong giai thich",
    "chi tra ve dung mot dong",
    "ngu canh hoi thoai",
)
_MIN_WORD_COUNT_RATIO = 0.6
_MIN_CONTENT_OVERLAP_RATIO = 0.5
_FUNCTION_WORDS = frozenset(
    {
        "anh",
        "bạn",
        "các",
        "cho",
        "chúng",
        "có",
        "của",
        "đã",
        "đang",
        "để",
        "đi",
        "đó",
        "được",
        "em",
        "hay",
        "khi",
        "không",
        "là",
        "lại",
        "mà",
        "một",
        "này",
        "những",
        "nó",
        "ở",
        "rằng",
        "rất",
        "sẽ",
        "thì",
        "the",
        "and",
        "for",
        "from",
        "that",
        "this",
        "with",
    }
)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _content_words(text: str) -> set[str]:
    return {
        word
        for word in _words(text)
        if len(word) >= 3 and word not in _FUNCTION_WORDS
    }


def extract_clean_line(model_output: str | None) -> str | None:
    """Trả về một dòng output đã chuẩn hóa; từ chối output nhiều dòng thực."""
    if not isinstance(model_output, str):
        return None

    lines = [line.strip() for line in model_output.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    return re.sub(r"\s+", " ", lines[0]).strip() or None


def is_suspicious_output(
    model_output: str | None,
    raw_text: str,
    vocabulary_hints: tuple[str, ...] | list[str] = (),
) -> bool:
    """Chặn echo prompt, giải thích thừa, hoặc output làm mất nội dung câu gốc."""
    clean_line = extract_clean_line(model_output)
    raw_clean = re.sub(r"\s+", " ", raw_text).strip()
    if clean_line is None or not raw_clean:
        return True

    candidate = clean_line.casefold()
    if any(marker in candidate for marker in _PROMPT_MARKERS):
        return True
    for hint in vocabulary_hints:
        normalized_hint = re.sub(r"\s+", " ", hint).strip().casefold()
        if normalized_hint and normalized_hint in raw_clean.casefold():
            if normalized_hint not in candidate:
                return True

    length_ratio = len(clean_line) / len(raw_clean)
    if not 0.4 <= length_ratio <= 2.5:
        return True

    raw_words = _words(raw_clean)
    corrected_words = _words(clean_line)
    if len(corrected_words) < len(raw_words) * _MIN_WORD_COUNT_RATIO:
        return True

    raw_content_words = _content_words(raw_clean)
    if len(raw_content_words) < 3:
        return False

    content_overlap = len(raw_content_words & _content_words(clean_line))
    return content_overlap / len(raw_content_words) < _MIN_CONTENT_OVERLAP_RATIO

"""Provider correction trả phí dùng OpenAI API với cùng prompt và guard."""

from __future__ import annotations

import logging
from typing import Sequence

from src.config.loader import get_api_key
from src.correction.base import BaseCorrectionProvider, CorrectionResult
from src.correction.local_llm_provider import (
    _BALANCED_PROMPT,
    _CONSERVATIVE_PROMPT,
    _SYSTEM_PROMPT,
)
from src.correction.output_guard import extract_clean_line, is_suspicious_output

logger = logging.getLogger(__name__)


class OpenAICorrectionProvider(BaseCorrectionProvider):
    """Dùng OpenAI chỉ khi được chọn rõ trong config và có API key."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_context_utterances: int = 5,
        max_tokens: int = 96,
        api_key: str | None = None,
        confidence_mode: str = "conservative",
    ) -> None:
        self._model = model
        self._max_context_utterances = max(0, max_context_utterances)
        self._max_tokens = max(1, max_tokens)
        self._api_key = api_key
        if confidence_mode not in {"conservative", "balanced"}:
            raise ValueError(
                "correction.confidence_mode phải là 'conservative' hoặc 'balanced'."
            )
        self._confidence_mode = confidence_mode
        self._client = None

    @property
    def name(self) -> str:
        return "openai_api"

    def load_model(self) -> None:
        if self._client is not None:
            return
        api_key = self._api_key or get_api_key("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY là bắt buộc khi dùng correction openai_api.")
        try:
            from openai import OpenAI
        except ModuleNotFoundError as exc:
            raise RuntimeError("Thiếu package openai.") from exc
        self._client = OpenAI(api_key=api_key)

    def correct(
        self,
        raw_text: str,
        context_utterances: Sequence[str],
        vocabulary_hints: Sequence[str] = (),
    ) -> CorrectionResult:
        raw_clean = " ".join(raw_text.split())
        if not raw_clean:
            return CorrectionResult("", False, False, None)
        if self._client is None:
            raise RuntimeError("OpenAI correction provider chưa được khởi tạo.")

        selected_utterances = (
            context_utterances[-self._max_context_utterances :]
            if self._max_context_utterances
            else ()
        )
        context = [
            " ".join(utterance.split())
            for utterance in selected_utterances
            if utterance and utterance.strip()
        ]
        context_text = "\n".join(f"- {utterance}" for utterance in context) or "(none)"
        hints = [" ".join(hint.split()) for hint in vocabulary_hints if hint.strip()]
        hints_text = "\n".join(f"- {hint}" for hint in hints) or "(none)"
        completion = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {
                    "role": "user",
                    "content": (
                        "Conversation context (reference only; do not answer it):\n"
                        f"{context_text}\n\n"
                        "Vocabulary hints are confirmed valid business terms or names. "
                        "Preserve them exactly if they appear in the transcript; never "
                        "replace them with similar words:\n"
                        f"{hints_text}\n\n"
                        "Copy the CURRENT ASR TRANSCRIPT below and edit only a clearly "
                        "misrecognized word or short phrase. Keep every other word.\n"
                        f"<CURRENT_ASR_TRANSCRIPT>{raw_clean}</CURRENT_ASR_TRANSCRIPT>\n"
                        "Corrected transcript:"
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=self._max_tokens,
            stop=["\n\n", "\nContext:", "\nConversation context:", "\nUser:"],
        )
        raw_model_output = (completion.choices[0].message.content or "").strip()
        if is_suspicious_output(raw_model_output, raw_clean, vocabulary_hints):
            logger.warning("Correction OpenAI trả output đáng ngờ; giữ nguyên transcript STT.")
            return CorrectionResult(raw_clean, False, True, raw_model_output)

        corrected = extract_clean_line(raw_model_output)
        if corrected is None:
            return CorrectionResult(raw_clean, False, True, raw_model_output)
        return CorrectionResult(
            corrected, corrected != raw_clean, False, raw_model_output
        )

    def _system_prompt(self) -> str:
        policy = (
            _CONSERVATIVE_PROMPT
            if self._confidence_mode == "conservative"
            else _BALANCED_PROMPT
        )
        return f"{_SYSTEM_PROMPT}\n\n{policy}"

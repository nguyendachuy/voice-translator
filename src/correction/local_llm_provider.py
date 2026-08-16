"""Provider correction local dùng Qwen2.5 GGUF qua llama-cpp-python."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

from src.correction.base import BaseCorrectionProvider, CorrectionResult
from src.correction.output_guard import extract_clean_line, is_suspicious_output

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an ASR correction engine. Your output MUST be a near-verbatim
copy of the CURRENT ASR TRANSCRIPT, never an answer to or a summary of the conversation
context. Correct only one clearly likely speech-recognition word or short phrase when the
context makes it unambiguous; when correcting a named term, reuse its exact spelling from
the context. Otherwise, copy the transcript exactly. NEVER summarize,
shorten, reorder, omit, add, or remove information. Preserve every other word, the complete
sentence structure, and approximately the same word count. Return exactly one line
containing only the corrected current transcript. Do not explain, label, quote, or repeat
these instructions."""
_CONSERVATIVE_PROMPT = """Use a conservative correction policy. Correct only when there is
clear evidence of an ASR error: a nonsensical phrase, a severe grammar error, or an
unambiguous homophone of a known contextual term. If a phrase could be a business term,
product name, proper name, or a deliberate way of speaking, keep it unchanged. When
choosing between correcting and not correcting, always choose not correcting."""
_BALANCED_PROMPT = """Use a balanced correction policy. Correct likely ASR errors only when
the context provides a plausible, specific replacement; otherwise keep the transcript
unchanged."""


class LocalLLMCorrectionProvider(BaseCorrectionProvider):
    """Chạy một LLM nhỏ local; model chỉ được load khi correction được bật."""

    def __init__(
        self,
        model_path: str | Path,
        n_gpu_layers: int = -1,
        max_context_utterances: int = 5,
        max_tokens: int = 96,
        n_ctx: int = 1024,
        confidence_mode: str = "conservative",
    ) -> None:
        self._model_path = Path(model_path)
        self._n_gpu_layers = n_gpu_layers
        self._max_context_utterances = max(0, max_context_utterances)
        self._max_tokens = max(1, max_tokens)
        self._n_ctx = max(256, n_ctx)
        if confidence_mode not in {"conservative", "balanced"}:
            raise ValueError(
                "correction.confidence_mode phải là 'conservative' hoặc 'balanced'."
            )
        self._confidence_mode = confidence_mode
        self._llm = None

    @property
    def name(self) -> str:
        return "local_llm"

    def load_model(self) -> None:
        if self._llm is not None:
            return
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy model correction GGUF: {self._model_path}"
            )

        try:
            from llama_cpp import Llama
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Thiếu llama-cpp-python. Hãy cài dependencies trước khi bật correction."
            ) from exc

        logger.info("Đang load correction model local từ %s", self._model_path)
        self._llm = Llama(
            model_path=str(self._model_path),
            n_gpu_layers=self._n_gpu_layers,
            n_ctx=self._n_ctx,
            verbose=False,
        )

    def correct(
        self,
        raw_text: str,
        context_utterances: Sequence[str],
        vocabulary_hints: Sequence[str] = (),
    ) -> CorrectionResult:
        raw_clean = " ".join(raw_text.split())
        if not raw_clean:
            return CorrectionResult("", False, False, None)
        if self._llm is None:
            raise RuntimeError("Correction model chưa được load.")

        response = self._llm.create_chat_completion(
            messages=[
                {"role": "system", "content": self._system_prompt()},
                {
                    "role": "user",
                    "content": self._build_user_prompt(
                        raw_clean, context_utterances, vocabulary_hints
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=self._max_tokens,
            stop=["\n\n", "\nContext:", "\nConversation context:", "\nUser:"],
        )
        message_content = response["choices"][0]["message"]["content"]
        raw_model_output = (
            message_content.strip() if isinstance(message_content, str) else ""
        )
        if is_suspicious_output(raw_model_output, raw_clean, vocabulary_hints):
            logger.warning("Correction local trả output đáng ngờ; giữ nguyên transcript STT.")
            return CorrectionResult(raw_clean, False, True, raw_model_output)

        corrected = extract_clean_line(raw_model_output)
        if corrected is None:
            return CorrectionResult(raw_clean, False, True, raw_model_output)
        return CorrectionResult(
            corrected, corrected != raw_clean, False, raw_model_output
        )

    def _build_user_prompt(
        self,
        raw_text: str,
        context_utterances: Sequence[str],
        vocabulary_hints: Sequence[str],
    ) -> str:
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
        return (
            f"Conversation context (reference only; do not answer it):\n{context_text}\n\n"
            "Vocabulary hints are confirmed valid business terms or names. Preserve them "
            "exactly if they appear in the transcript; never replace them with similar "
            "words:\n"
            f"{hints_text}\n\n"
            "Copy the CURRENT ASR TRANSCRIPT below and edit only a clearly misrecognized "
            "word or short phrase. Keep every other word.\n"
            f"<CURRENT_ASR_TRANSCRIPT>{raw_text}</CURRENT_ASR_TRANSCRIPT>\n"
            "Corrected transcript:"
        )

    def _system_prompt(self) -> str:
        policy = (
            _CONSERVATIVE_PROMPT
            if self._confidence_mode == "conservative"
            else _BALANCED_PROMPT
        )
        return f"{_SYSTEM_PROMPT}\n\n{policy}"

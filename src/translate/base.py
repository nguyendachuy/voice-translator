"""
translate/base.py — Interface chung cho tất cả Translation provider

Mọi provider dịch (NLLB, GPT API, DeepL, ...) phải implement class này.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class TranslateResult:
    """Kết quả dịch văn bản."""
    text: str           # Văn bản đã dịch
    source_lang: str    # Ngôn ngữ nguồn
    target_lang: str    # Ngôn ngữ đích
    latency_sec: float  # Thời gian xử lý dịch (giây)


class BaseTranslateProvider(ABC):
    """Abstract base class cho mọi Translation provider."""

    @abstractmethod
    def translate(
        self, text: str, source_lang: str, target_lang: str
    ) -> TranslateResult:
        """
        Dịch văn bản từ ngôn ngữ nguồn sang ngôn ngữ đích.

        Args:
            text: Văn bản cần dịch
            source_lang: Mã ngôn ngữ nguồn (FLORES-200 format cho NLLB,
                         ví dụ "vie_Latn", "eng_Latn")
            target_lang: Mã ngôn ngữ đích

        Returns:
            TranslateResult chứa văn bản đã dịch
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên provider, dùng để log."""
        ...

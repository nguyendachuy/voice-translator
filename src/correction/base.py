"""Interface chung cho các provider sửa lỗi transcript STT."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class CorrectionResult:
    """Kết quả correction, gồm cả tín hiệu guard đã fallback hay chưa."""

    corrected_text: str
    was_changed: bool
    fallback_used: bool
    raw_model_output: str | None


class BaseCorrectionProvider(ABC):
    """Mọi provider correction phải giữ nguyên interface này."""

    @abstractmethod
    def load_model(self) -> None:
        """Khởi tạo tài nguyên provider trước khi pipeline bắt đầu."""

    @abstractmethod
    def correct(
        self,
        raw_text: str,
        context_utterances: Sequence[str],
        vocabulary_hints: Sequence[str] = (),
    ) -> CorrectionResult:
        """Sửa transcript STT dựa trên context và các thuật ngữ đã xác nhận."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên provider để ghi log."""

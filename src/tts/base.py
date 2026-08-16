"""
tts/base.py — Interface chung cho tất cả TTS provider

Mọi provider TTS (edge-tts, Piper, ElevenLabs, ...) phải implement class này.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TTSResult:
    """Kết quả tổng hợp giọng nói."""
    audio: np.ndarray   # float32 PCM, normalize [-1, 1]
    sample_rate: int    # Hz
    latency_sec: float  # Thời gian xử lý TTS (giây)


class BaseTTSProvider(ABC):
    """Abstract base class cho mọi TTS provider."""

    @abstractmethod
    async def synthesize(self, text: str, language: str) -> TTSResult:
        """
        Tổng hợp giọng nói từ văn bản.

        Args:
            text: Văn bản cần đọc
            language: Mã ngôn ngữ ("en", "vi", ...)

        Returns:
            TTSResult chứa audio PCM và thông tin kèm theo
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên provider, dùng để log."""
        ...

"""
stt/base.py — Interface chung cho tất cả STT provider

Mọi provider STT (faster-whisper, OpenAI API, ...) phải implement class này.
Pipeline chỉ gọi qua interface này, không biết provider cụ thể là gì.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class STTResult:
    """Kết quả nhận dạng giọng nói."""
    text: str           # Văn bản đã nhận dạng
    language: str       # Ngôn ngữ phát hiện được (ví dụ: "vi", "en")
    duration_sec: float # Độ dài audio đầu vào (giây)
    latency_sec: float  # Thời gian xử lý STT (giây)


class BaseSTTProvider(ABC):
    """Abstract base class cho mọi STT provider."""

    @abstractmethod
    def transcribe(self, audio: "np.ndarray", language: str | None = None) -> STTResult:
        """
        Nhận dạng giọng nói từ audio PCM.

        Args:
            audio: numpy float32 array, 16kHz mono, normalize [-1, 1]
            language: Mã ngôn ngữ gợi ý (ví dụ "vi", "en"). None = tự phát hiện.

        Returns:
            STTResult chứa văn bản và thông tin kèm theo
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Tên của provider, dùng để log."""
        ...

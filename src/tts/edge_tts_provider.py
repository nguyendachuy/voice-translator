"""
tts/edge_tts_provider.py — TTS provider dùng Microsoft Edge TTS (free, qua mạng)

edge-tts sử dụng dịch vụ TTS của Microsoft Edge miễn phí, chất lượng giọng tốt.
Yêu cầu kết nối internet.

Giọng được dùng:
  Tiếng Anh: en-US-JennyNeural (có thể đổi trong config)
  Tiếng Việt: vi-VN-HoaiMyNeural
"""

import asyncio
import io
import logging
import time

import numpy as np

from src.tts.base import BaseTTSProvider, TTSResult

logger = logging.getLogger(__name__)

# Mapping mã ngôn ngữ ngắn → tên giọng Edge TTS mặc định
DEFAULT_VOICES = {
    "en": "en-US-JennyNeural",
    "vi": "vi-VN-HoaiMyNeural",
}

# edge-tts output MP3 24kHz
EDGE_TTS_SAMPLE_RATE = 24000


class EdgeTTSProvider(BaseTTSProvider):
    """
    TTS provider dùng edge-tts (Microsoft Edge TTS).

    Cách dùng:
        provider = EdgeTTSProvider(voice_en="en-US-JennyNeural")
        result = await provider.synthesize("Hello world", "en")
    """

    def __init__(
        self,
        voice_en: str = "en-US-JennyNeural",
        voice_vi: str = "vi-VN-HoaiMyNeural",
        rate: str = "+10%",
    ):
        """
        Args:
            voice_en: Tên giọng Edge TTS cho tiếng Anh
            voice_vi: Tên giọng Edge TTS cho tiếng Việt
            rate: Tốc độ đọc, ví dụ "+0%", "+10%", "-5%"
        """
        self._voices = {
            "en": voice_en,
            "vi": voice_vi,
        }
        self._rate = rate

    @property
    def name(self) -> str:
        return "edge-tts"

    def _select_voice(self, language: str) -> str:
        """Chọn giọng phù hợp theo ngôn ngữ."""
        # Normalize: "eng_Latn" → "en", "vie_Latn" → "vi", v.v.
        lang_code = language.split("_")[0].lower()
        if lang_code.startswith("vie") or lang_code == "vi":
            return self._voices["vi"]
        return self._voices.get(lang_code, self._voices["en"])

    async def synthesize(self, text: str, language: str) -> TTSResult:
        """
        Tổng hợp giọng nói bằng edge-tts.

        Args:
            text: Văn bản cần đọc
            language: Mã ngôn ngữ ("en", "vi", hoặc FLORES-200 format)

        Returns:
            TTSResult với audio PCM float32
        """
        import edge_tts
        import soundfile as sf

        if not text.strip():
            return TTSResult(
                audio=np.zeros(0, dtype=np.float32),
                sample_rate=EDGE_TTS_SAMPLE_RATE,
                latency_sec=0.0,
            )

        t0 = time.monotonic()
        voice = self._select_voice(language)

        # Tổng hợp qua edge-tts API, nhận về bytes MP3
        communicate = edge_tts.Communicate(text=text, voice=voice, rate=self._rate)

        audio_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_bytes.extend(chunk["data"])

        latency = time.monotonic() - t0

        # Decode MP3 → numpy float32 PCM
        buf = io.BytesIO(bytes(audio_bytes))
        audio_data, sr = sf.read(buf, dtype="float32")

        # Chuyển về mono nếu cần
        if audio_data.ndim > 1:
            audio_data = audio_data[:, 0]

        logger.debug(
            f"[TTS] '{text[:50]}...' | voice={voice} | "
            f"dur={len(audio_data)/sr:.2f}s | latency={latency:.3f}s"
        )

        return TTSResult(
            audio=audio_data,
            sample_rate=sr,
            latency_sec=latency,
        )

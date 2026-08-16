"""
stt/faster_whisper_provider.py — STT provider dùng faster-whisper (free, local)
"""

import logging
import re
import threading
import time

import numpy as np

from src.config.language_codes import to_whisper_code
from src.stt.base import BaseSTTProvider, STTResult

logger = logging.getLogger(__name__)
_MODEL_INITIALIZATION_LOCK = threading.Lock()


class FasterWhisperProvider(BaseSTTProvider):
    """
    STT provider dùng faster-whisper chạy local trên GPU/CPU.

    Cách dùng:
        provider = FasterWhisperProvider(model_size="small", device="cuda")
        result = provider.transcribe(audio_array, language="vi")
    """

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cuda",
        compute_type: str = "float16",
        language: str = "vi",
        beam_size: int = 5,
        vad_filter: bool = True,
    ):
        """
        Args:
            model_size: "tiny" | "base" | "small" | "medium" | "large-v2" | "large-v3"
            device: "cuda" (GPU) hoặc "cpu"
            compute_type: "float16" (GPU) hoặc "int8" (CPU)
            language: Ngôn ngữ mặc định khi transcribe không truyền language
        """
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._default_language = language
        self._beam_size = beam_size
        self._vad_filter = vad_filter
        self._model = None

    def load_model(self) -> None:
        """Load model vào GPU/CPU (gọi 1 lần khi khởi động)."""
        from faster_whisper import WhisperModel

        logger.info(
            f"Đang load faster-whisper model '{self._model_size}' "
            f"trên {self._device} ({self._compute_type})..."
        )
        # snapshot_download dùng tqdm state toàn cục và lỗi khi hai pipeline cùng
        # khởi tạo model. Chỉ tuần tự hoá giai đoạn startup, không khoá STT runtime.
        with _MODEL_INITIALIZATION_LOCK:
            if self._model is not None:
                return
            t0 = time.monotonic()
            self._model = WhisperModel(
                self._model_size,
                device=self._device,
                compute_type=self._compute_type,
            )
        elapsed = time.monotonic() - t0
        logger.info(f"faster-whisper model sẵn sàng (load mất {elapsed:.1f}s)")

    @property
    def name(self) -> str:
        return f"faster-whisper-{self._model_size}"

    def transcribe(self, audio: np.ndarray, language: str | None = None) -> STTResult:
        """
        Nhận dạng giọng nói. Load model tự động nếu chưa load.

        Args:
            audio: float32 array 16kHz mono
            language: Mã ngôn ngữ ("vi", "en", ...). None = dùng default.

        Returns:
            STTResult với văn bản đã nhận dạng
        """
        if self._model is None:
            self.load_model()

        lang_input = language or self._default_language
        lang = to_whisper_code(lang_input)
        duration_sec = len(audio) / 16000
        t0 = time.monotonic()

        # faster-whisper nhận numpy float32 array trực tiếp
        segments, info = self._model.transcribe(
            audio,
            language=lang,
            beam_size=self._beam_size,
            vad_filter=self._vad_filter,
            condition_on_previous_text=False,
            temperature=0.0,
            compression_ratio_threshold=2.2,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            without_timestamps=True,
        )

        segments_list = list(segments)

        # Gộp tất cả segment thành 1 chuỗi
        text = " ".join(seg.text.strip() for seg in segments_list).strip()
        if self._is_likely_hallucination(text, duration_sec):
            logger.warning(
                "[STT] Bỏ kết quả nghi hallucination: audio=%.2fs, text=%r",
                duration_sec,
                text,
            )
            text = ""

        latency = time.monotonic() - t0
        logger.debug(
            f"[STT] '{text[:60]}...' | "
            f"lang={info.language} | audio={duration_sec:.2f}s | latency={latency:.3f}s"
        )

        return STTResult(
            text=text,
            language=info.language,
            duration_sec=duration_sec,
            latency_sec=latency,
        )

    @staticmethod
    def _is_likely_hallucination(text: str, audio_duration_sec: float) -> bool:
        cleaned = text.strip()
        if not cleaned:
            return False

        words = re.findall(r"\w+", cleaned.lower(), flags=re.UNICODE)
        word_count = len(words)
        if word_count == 0:
            return False

        # Cụm nói quá ngắn nhưng transcript dài bất thường thường là hallucination.
        if audio_duration_sec < 0.9 and word_count >= 6:
            return True
        if audio_duration_sec < 1.2 and word_count >= 9:
            return True

        # Phát hiện lặp cụm từ quá dày, thường xuất hiện khi model "bịa" câu mẫu.
        unique_ratio = len(set(words)) / word_count
        if word_count >= 6 and unique_ratio < 0.45:
            return True

        return False

"""
vad/silero_vad.py — Wrapper Silero VAD (Voice Activity Detection)

Module này:
- Nhận từng chunk audio 16kHz mono từ queue
- Dùng Silero VAD để phát hiện đoạn có giọng nói / im lặng
- Gom các chunk có giọng thành "utterance" hoàn chỉnh
- Khi phát hiện im lặng đủ dài (threshold), đưa utterance vào queue STT

Nguyên tắc:
- Không bao giờ gửi khoảng im lặng thuần vào STT (tránh hallucination)
- Cắt câu nhanh khi im lặng >= silence_threshold_sec
- Cắt buộc nếu utterance quá dài (max_utterance_sec)
"""

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field

import numpy as np
import torch

logger = logging.getLogger(__name__)
_MODEL_INITIALIZATION_LOCK = threading.Lock()

# Silero VAD yêu cầu chunk đúng 512 sample (32ms @ 16kHz) hoặc 256/768
SILERO_CHUNK_SAMPLES = 512
SILERO_SAMPLE_RATE = 16000


@dataclass
class Utterance:
    """Một cụm nói hoàn chỉnh sẵn sàng gửi vào STT."""
    audio: np.ndarray       # float32, 16kHz mono, toàn bộ cụm nói
    start_time: float       # time.monotonic() khi bắt đầu cụm
    end_time: float         # time.monotonic() khi cắt cụm


class SileroVAD:
    """
    Bộ phát hiện giọng nói dùng Silero VAD.

    Sử dụng:
        vad = SileroVAD(
            input_queue=mic_queue,
            output_queue=stt_queue,
            silence_threshold_sec=0.8,
        )
        await vad.run()  # chạy vô hạn cho đến khi được cancel
    """

    def __init__(
        self,
        input_queue: asyncio.Queue,
        output_queue: asyncio.Queue,
        silence_threshold_sec: float = 0.8,
        vad_threshold: float = 0.5,
        max_utterance_sec: float = 10.0,
        min_utterance_sec: float = 0.35,
        sample_rate: int = 16000,
    ):
        """
        Args:
            input_queue: Queue nhận AudioChunk từ MicCapture
            output_queue: Queue gửi Utterance sang STT
            silence_threshold_sec: Im lặng bao lâu thì cắt câu (giây)
            vad_threshold: Ngưỡng xác suất của Silero VAD (0–1)
            max_utterance_sec: Độ dài tối đa 1 utterance (giây)
            min_utterance_sec: Độ dài tối thiểu 1 utterance (giây) — đoạn
                ngắn hơn mức này bị coi là nhiễu/hơi thở/tiếng click và
                bị BỎ QUA, không gửi vào STT, để tránh Whisper hallucinate
                (bịa ra câu không liên quan khi audio đầu vào quá ngắn/rỗng)
            sample_rate: Phải là 16000 Hz
        """
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.silence_threshold_sec = silence_threshold_sec
        self.vad_threshold = vad_threshold
        self.max_utterance_sec = max_utterance_sec
        self.min_utterance_sec = min_utterance_sec
        self.sample_rate = sample_rate

        self._model = None
        self._model_utils = None
        self._buffer: list[np.ndarray] = []         # chunk đang gom
        self._buffer_start_time: float = 0.0
        self._silence_start: float | None = None    # khi nào bắt đầu im lặng
        self._leftover: np.ndarray = np.array([], dtype=np.float32)  # dư từ chunk trước

    def load_model(self) -> None:
        """Load Silero VAD model (gọi 1 lần trước khi run)."""
        logger.info("Đang load Silero VAD model...")
        # Torch Hub kiểm tra GitHub để suy luận ref khi repo không có ref rõ ràng.
        # Dùng cache ref master và tuần tự hoá startup để A/B không tranh chấp cache.
        with _MODEL_INITIALIZATION_LOCK:
            if self._model is not None:
                return
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad:master",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
                skip_validation=True,
            )
            self._model = model
            self._model_utils = utils
            self._model.eval()
        logger.info("Silero VAD model đã sẵn sàng")

    def _predict_chunk(self, samples: np.ndarray) -> float:
        """
        Chạy VAD trên đúng SILERO_CHUNK_SAMPLES mẫu.

        Returns:
            Xác suất giọng nói (0.0 – 1.0)
        """
        tensor = torch.from_numpy(samples).unsqueeze(0)  # shape: (1, 512)
        with torch.no_grad():
            prob = self._model(tensor, self.sample_rate).item()
        return prob

    def _process_samples(self, samples: np.ndarray, timestamp: float) -> list[Utterance]:
        """
        Xử lý một mảng sample bất kỳ, trả về danh sách utterance đã hoàn chỉnh.
        Ghép với leftover từ lần trước để xử lý đúng kích thước chunk.
        """
        completed: list[Utterance] = []

        # Ghép leftover + samples mới
        combined = np.concatenate([self._leftover, samples])

        idx = 0
        while idx + SILERO_CHUNK_SAMPLES <= len(combined):
            chunk = combined[idx: idx + SILERO_CHUNK_SAMPLES]
            idx += SILERO_CHUNK_SAMPLES

            prob = self._predict_chunk(chunk)
            is_speech = prob >= self.vad_threshold

            now = timestamp  # dùng timestamp của chunk audio gốc (gần đúng)

            if is_speech:
                # Có giọng nói → gom vào buffer
                if not self._buffer:
                    # Bắt đầu utterance mới
                    self._buffer_start_time = now
                    logger.debug(f"[VAD] Bắt đầu utterance lúc T={now:.3f}s, prob={prob:.2f}")

                self._buffer.append(chunk)
                self._silence_start = None  # reset im lặng

                # Cắt buộc nếu utterance quá dài
                total_sec = len(self._buffer) * SILERO_CHUNK_SAMPLES / self.sample_rate
                if total_sec >= self.max_utterance_sec:
                    utt = self._accept_utterance(self._flush_buffer(now))
                    if utt:
                        completed.append(utt)
                        logger.debug(f"[VAD] Cắt buộc do quá dài ({total_sec:.1f}s)")

            else:
                # Im lặng
                if self._buffer:
                    if self._silence_start is None:
                        self._silence_start = now

                    silence_dur = now - self._silence_start
                    if silence_dur >= self.silence_threshold_sec:
                        # Im lặng đủ lâu → kết thúc utterance
                        utt = self._accept_utterance(self._flush_buffer(now))
                        if utt:
                            completed.append(utt)
                            logger.debug(
                                f"[VAD] Kết thúc utterance sau {silence_dur:.2f}s im lặng"
                            )

        # Lưu phần dư lại cho lần sau
        self._leftover = combined[idx:]
        return completed

    def _accept_utterance(self, utt: Utterance | None) -> Utterance | None:
        """
        Lọc bỏ utterance quá ngắn (dưới min_utterance_sec) — thường là
        nhiễu nền, hơi thở, tiếng click chứ không phải giọng nói thật.
        Gửi những đoạn này vào STT dễ khiến Whisper hallucinate (bịa ra
        câu không liên quan). Dùng chung cho mọi điểm tạo utterance.
        """
        if utt is None:
            return None
        dur = len(utt.audio) / self.sample_rate
        if dur < self.min_utterance_sec:
            logger.debug(
                f"[VAD] Bỏ qua utterance quá ngắn ({dur:.2f}s < "
                f"{self.min_utterance_sec:.2f}s), khả năng là nhiễu"
            )
            return None
        return utt

    def _flush_buffer(self, end_time: float) -> Utterance | None:
        """Gộp buffer thành Utterance và reset."""
        if not self._buffer:
            return None

        audio = np.concatenate(self._buffer)
        utt = Utterance(
            audio=audio,
            start_time=self._buffer_start_time,
            end_time=end_time,
        )
        self._buffer = []
        self._silence_start = None
        return utt

    async def run(self) -> None:
        """
        Vòng lặp chính: đọc chunk từ input_queue, xử lý VAD,
        đẩy utterance hoàn chỉnh vào output_queue.

        Chạy vô hạn cho đến khi asyncio.CancelledError.
        """
        if self._model is None:
            self.load_model()

        logger.info("[VAD] Bắt đầu lắng nghe...")
        try:
            while True:
                chunk = await self.input_queue.get()
                completed = self._process_samples(chunk.data, chunk.timestamp)

                for utt in completed:
                    dur = len(utt.audio) / self.sample_rate
                    logger.info(
                        f"[VAD] Utterance {dur:.2f}s → đưa vào queue STT"
                    )
                    await self.output_queue.put(utt)

        except asyncio.CancelledError:
            # Flush phần còn lại khi bị cancel (tắt app)
            utt = self._accept_utterance(self._flush_buffer(time.monotonic()))
            if utt:
                await self.output_queue.put(utt)
            logger.info("[VAD] Đã dừng")
            raise
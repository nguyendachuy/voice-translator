"""
audio/capture.py — Bắt âm thanh realtime từ microphone thật

Module này:
- Mở stream từ thiết bị mic được chỉ định (hoặc mặc định)
- Chia audio liên tục thành các chunk nhỏ (mặc định 30ms)
- Đưa từng chunk vào asyncio.Queue để VAD xử lý tiếp
- Resample tự động về 16000 Hz mono (yêu cầu của Whisper)
"""

import asyncio
import logging
import time
from asyncio import QueueEmpty, QueueFull
from dataclasses import dataclass
from typing import AsyncGenerator

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from math import gcd

logger = logging.getLogger(__name__)
_BLUETOOTH_INPUT_KEYWORDS = ("airpods", "headset", "hands-free", "hands free", "hfp")


@dataclass
class AudioChunk:
    """Một chunk audio 16kHz mono đã sẵn sàng đưa vào VAD."""
    data: np.ndarray    # float32, shape (n_samples,), đã normalize [-1, 1]
    timestamp: float    # thời điểm bắt được (time.monotonic())
    sample_rate: int = 16000


def list_audio_devices() -> str:
    """
    Liệt kê tất cả thiết bị audio trên máy theo định dạng dễ đọc.

    Returns:
        Chuỗi text mô tả tất cả thiết bị input/output
    """
    devices = sd.query_devices()
    lines = ["=" * 60, "DANH SÁCH THIẾT BỊ AUDIO", "=" * 60]
    for i, dev in enumerate(devices):
        icon = ""
        if dev["max_input_channels"] > 0:
            icon += "[MIC] "
        if dev["max_output_channels"] > 0:
            icon += "[SPK] "
        lines.append(f"  [{i:2d}] {icon}{dev['name']}")
        lines.append(f"        Sample rate mặc định: {dev['default_samplerate']:.0f} Hz")
    lines.append("=" * 60)
    return "\n".join(lines)


def find_device_index(name: str | None, kind: str = "input") -> int | None:
    """
    Tìm index thiết bị audio theo tên một phần (case-insensitive).

    Args:
        name: Tên thiết bị (hoặc một phần tên). None = dùng mặc định.
        kind: "input" hoặc "output"

    Returns:
        Index thiết bị, hoặc None nếu dùng mặc định hệ thống
    """
    if name is None:
        return None

    name_lower = name.lower()
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if name_lower in dev["name"].lower():
            channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
            if dev[channel_key] > 0:
                logger.info(f"Tìm thấy thiết bị {kind}: [{i}] {dev['name']}")
                return i

    logger.warning(f"Không tìm thấy thiết bị {kind} tên '{name}', dùng mặc định hệ thống")
    return None


class MicCapture:
    """
    Stream microphone realtime, chia thành chunk và đưa vào queue.

    Sử dụng:
        capture = MicCapture(queue, device_name="Realtek", chunk_ms=30)
        await capture.start()
        # ... dùng xong ...
        await capture.stop()
    """

    def __init__(
        self,
        queue: asyncio.Queue,
        device_name: str | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        chunk_ms: int = 30,
    ):
        """
        Args:
            queue: Queue để đưa AudioChunk vào (dùng chung với VAD)
            device_name: Tên thiết bị mic (None = mặc định)
            sample_rate: Tần số lấy mẫu đầu ra (Hz) — luôn là 16000 cho Whisper
            channels: Số kênh đầu ra (luôn 1 — mono)
            chunk_ms: Kích thước chunk tính theo millisecond
        """
        self.queue = queue
        self.device_name = device_name
        self.target_sr = sample_rate
        self.channels = channels
        self.chunk_ms = chunk_ms

        self._stream: sd.InputStream | None = None
        self._running = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream_sr = self.target_sr
        self._dropped_chunks = 0

        # Tìm device index
        self._device_idx = find_device_index(device_name, kind="input")

        # Lấy sample rate thật của thiết bị để chuẩn bị resample
        dev_info = sd.query_devices(self._device_idx, kind="input")
        self._device_sr = int(dev_info["default_samplerate"])
        device_name_lower = str(dev_info["name"]).lower()
        if any(keyword in device_name_lower for keyword in _BLUETOOTH_INPUT_KEYWORDS):
            logger.warning(
                "Thiết bị input có vẻ là Bluetooth headset (%s). "
                "Mic Bluetooth thường làm giảm mạnh độ chính xác STT tiếng Việt; "
                "khuyến nghị dùng mic có dây/USB.",
                dev_info["name"],
            )

        # Tính số frame mặc định; có thể cập nhật lại khi start stream
        self._frames_per_chunk = int(self.target_sr * chunk_ms / 1000)

        logger.info(
            f"MicCapture khởi tạo: thiết bị='{dev_info['name']}', "
            f"device_sr={self._device_sr}Hz, target_sr={self.target_sr}Hz, "
            f"chunk={chunk_ms}ms ({self._frames_per_chunk} frames)"
        )

    def _audio_callback(
        self, indata: np.ndarray, frames: int, time_info, status
    ) -> None:
        """
        Callback của sounddevice — gọi trong luồng audio riêng (không phải asyncio).
        Chuyển đổi và đưa dữ liệu vào asyncio queue một cách thread-safe.
        """
        if status:
            logger.warning(f"Audio callback status: {status}")

        ts = time.monotonic()

        # Chuyển về mono nếu cần
        audio = indata[:, 0] if indata.ndim > 1 else indata.flatten()
        audio = audio.astype(np.float32)

        # Resample về 16kHz nếu sample rate của thiết bị khác
        if self._stream_sr != self.target_sr:
            common = gcd(self._stream_sr, self.target_sr)
            up = self.target_sr // common
            down = self._stream_sr // common
            audio = resample_poly(audio, up, down).astype(np.float32)

        chunk = AudioChunk(data=audio, timestamp=ts, sample_rate=self.target_sr)

        # Đưa vào asyncio queue từ thread khác (thread-safe)
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._enqueue_chunk_from_callback, chunk)

    def _enqueue_chunk_from_callback(self, chunk: AudioChunk) -> None:
        """
        Đưa chunk vào queue theo chính sách "drop oldest when full" để tránh kẹt.
        Với realtime, giữ dữ liệu mới quan trọng hơn backlog cũ.
        """
        try:
            self.queue.put_nowait(chunk)
            return
        except QueueFull:
            pass

        try:
            _ = self.queue.get_nowait()
        except QueueEmpty:
            return

        try:
            self.queue.put_nowait(chunk)
            self._dropped_chunks += 1
            if self._dropped_chunks % 20 == 1:
                logger.warning(
                    "Mic queue bị đầy, đã bỏ %d chunk cũ để giữ realtime.",
                    self._dropped_chunks,
                )
        except QueueFull:
            return

    async def start(self) -> None:
        """Bắt đầu stream microphone."""
        self._loop = asyncio.get_running_loop()
        self._running = True

        dev_channels = sd.query_devices(self._device_idx, kind="input")["max_input_channels"]
        stream_channels = min(1, dev_channels)

        try:
            sd.check_input_settings(
                device=self._device_idx,
                channels=stream_channels,
                samplerate=self.target_sr,
                dtype="float32",
            )
            self._stream_sr = self.target_sr
            logger.info(
                "Input device hỗ trợ %dHz trực tiếp — bỏ qua bước resample trong callback.",
                self.target_sr,
            )
        except Exception:
            self._stream_sr = self._device_sr
            logger.warning(
                "Input device không hỗ trợ %dHz trực tiếp, fallback %dHz và sẽ resample.",
                self.target_sr,
                self._stream_sr,
            )

        self._frames_per_chunk = max(1, int(self._stream_sr * self.chunk_ms / 1000))
        try:
            self._stream = self._open_stream(stream_channels)
        except sd.PortAudioError as exc:
            if self._stream_sr == self._device_sr:
                raise
            logger.warning(
                "Không thể mở mic ở %dHz (%s); retry ở sample rate native %dHz "
                "và resample về %dHz.",
                self._stream_sr,
                exc,
                self._device_sr,
                self.target_sr,
            )
            self._stream_sr = self._device_sr
            self._frames_per_chunk = max(
                1, int(self._stream_sr * self.chunk_ms / 1000)
            )
            self._stream = self._open_stream(stream_channels)
        self._stream.start()
        logger.info("Bắt đầu stream microphone...")

    def _open_stream(self, stream_channels: int) -> sd.InputStream:
        """Mở stream theo sample rate đang chọn, tách riêng để retry an toàn."""
        return sd.InputStream(
            device=self._device_idx,
            channels=stream_channels,
            samplerate=self._stream_sr,
            blocksize=self._frames_per_chunk,
            dtype="float32",
            callback=self._audio_callback,
        )

    async def stop(self) -> None:
        """Dừng stream microphone."""
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        logger.info("Đã dừng stream microphone")

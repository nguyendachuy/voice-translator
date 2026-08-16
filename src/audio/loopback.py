"""Bắt system audio từ Windows output device đã chọn qua WASAPI loopback."""

from __future__ import annotations

import asyncio
import logging
import time
from asyncio import QueueEmpty, QueueFull
from math import gcd

import numpy as np
from scipy.signal import resample_poly

from src.audio.capture import AudioChunk

logger = logging.getLogger(__name__)


class WasapiLoopbackCapture:
    """Bắt audio phát ra từ output device đã cấu hình bằng pyaudiowpatch."""

    def __init__(
        self,
        queue: asyncio.Queue,
        device_name: str | None,
        sample_rate: int = 16000,
        chunk_ms: int = 30,
    ) -> None:
        self.queue = queue
        self.device_name = device_name
        self.target_sr = sample_rate
        self.chunk_ms = chunk_ms
        self._audio = None
        self._pyaudio = None
        self._stream = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream_sr = sample_rate
        self._frames_per_chunk = max(1, int(sample_rate * chunk_ms / 1000))
        self._dropped_chunks = 0

    def _find_loopback_device(self) -> dict:
        """Tìm WASAPI loopback device khớp output user đã chọn."""
        if self._audio is None:
            raise RuntimeError("WASAPI loopback chưa được khởi tạo.")

        devices = list(self._audio.get_loopback_device_info_generator())
        if not devices:
            raise RuntimeError(
                "Không tìm thấy WASAPI loopback device. Hãy kiểm tra pyaudiowpatch "
                "và thiết bị output Windows."
            )
        if self.device_name is None:
            return self._audio.get_default_wasapi_loopback()

        requested_name = self.device_name.casefold()
        for device in devices:
            if requested_name in str(device["name"]).casefold():
                return device
        available = ", ".join(str(device["name"]) for device in devices)
        raise ValueError(
            f"Không tìm thấy loopback device '{self.device_name}'. "
            f"Thiết bị loopback khả dụng: {available}"
        )

    def _audio_callback(self, in_data, _frame_count, _time_info, status):
        if self._pyaudio is None:
            raise RuntimeError("WASAPI loopback callback chạy trước khi PyAudio sẵn sàng.")
        if status:
            logger.warning("[Pipeline B] WASAPI loopback status: %s", status)

        audio = np.frombuffer(in_data, dtype=np.float32)
        if audio.size == 0:
            return in_data, self._pyaudio.paContinue
        audio = audio.reshape(-1, self._channels).mean(axis=1, dtype=np.float32)
        if self._stream_sr != self.target_sr:
            common = gcd(self._stream_sr, self.target_sr)
            audio = resample_poly(
                audio, self.target_sr // common, self._stream_sr // common
            ).astype(np.float32)

        chunk = AudioChunk(
            data=audio,
            timestamp=time.monotonic(),
            sample_rate=self.target_sr,
        )
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._enqueue_from_callback, chunk)
        return in_data, self._pyaudio.paContinue

    def _enqueue_from_callback(self, chunk: AudioChunk) -> None:
        try:
            self.queue.put_nowait(chunk)
            return
        except QueueFull:
            pass
        try:
            self.queue.get_nowait()
        except QueueEmpty:
            return
        try:
            self.queue.put_nowait(chunk)
            self._dropped_chunks += 1
            if self._dropped_chunks % 20 == 1:
                logger.warning(
                    "[Pipeline B] Loopback queue đầy, đã bỏ %d chunk cũ để giữ realtime.",
                    self._dropped_chunks,
                )
        except QueueFull:
            return

    async def start(self) -> None:
        """Mở WASAPI loopback callback stream; không block event loop."""
        try:
            import pyaudiowpatch as pyaudio
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Thiếu pyaudiowpatch. Cài dependencies trước khi bật Pipeline B."
            ) from exc

        self._loop = asyncio.get_running_loop()
        self._pyaudio = pyaudio
        self._audio = pyaudio.PyAudio()
        device = self._find_loopback_device()
        self._stream_sr = int(device["defaultSampleRate"])
        self._channels = max(1, int(device["maxInputChannels"]))
        self._frames_per_chunk = max(1, int(self._stream_sr * self.chunk_ms / 1000))
        self._stream = self._audio.open(
            format=pyaudio.paFloat32,
            channels=self._channels,
            rate=self._stream_sr,
            input=True,
            input_device_index=device["index"],
            frames_per_buffer=self._frames_per_chunk,
            stream_callback=self._audio_callback,
        )
        self._stream.start_stream()
        logger.info(
            "[Pipeline B] Bắt đầu WASAPI loopback: '%s' | %dHz -> %dHz | %dms",
            device["name"],
            self._stream_sr,
            self.target_sr,
            self.chunk_ms,
        )

    async def stop(self) -> None:
        """Đóng stream và giải phóng PyAudio sạch sẽ."""
        if self._stream is not None:
            if self._stream.is_active():
                self._stream.stop_stream()
            self._stream.close()
            self._stream = None
        if self._audio is not None:
            self._audio.terminate()
            self._audio = None
        self._pyaudio = None
        logger.info("[Pipeline B] Đã dừng WASAPI loopback")

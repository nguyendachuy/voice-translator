"""
audio/output.py — Phát audio đã tổng hợp (TTS) ra thiết bị output

Module này nhận audio PCM từ TTS provider rồi phát ra:
- VoiceMeeter Input (cho Pipeline A — người đối diện nghe)
- Tai nghe thật (cho Pipeline B — user nghe)

Đặc điểm:
- Phát không đồng bộ, không block pipeline
- Tự động resample nếu sample rate thiết bị khác với audio đầu vào
"""

import asyncio
import logging
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from math import gcd

from src.audio.capture import find_device_index

logger = logging.getLogger(__name__)


@dataclass
class AudioOutput:
    """Dữ liệu audio để phát ra loa/cable ảo."""
    data: np.ndarray    # float32, dữ liệu PCM đã normalize
    sample_rate: int    # Hz — sample rate của dữ liệu này


class AudioPlayer:
    """
    Phát audio PCM ra thiết bị output được chỉ định.

    Sử dụng:
        player = AudioPlayer(device_name="VoiceMeeter Input")
        await player.play(audio_output)
    """

    def __init__(self, device_name: str | None = None):
        """
        Args:
            device_name: Tên thiết bị output (None = mặc định hệ thống)
        """
        self.device_name = device_name
        self._device_idx = find_device_index(device_name, kind="output")

        # Lấy sample rate thật của thiết bị
        dev_info = sd.query_devices(self._device_idx, kind="output")
        self._device_sr = int(dev_info["default_samplerate"])
        self._device_channels = min(2, int(dev_info["max_output_channels"]))

        logger.info(
            f"AudioPlayer khởi tạo: thiết bị='{dev_info['name']}', "
            f"device_sr={self._device_sr}Hz, channels={self._device_channels}"
        )

    async def play(self, audio: AudioOutput) -> None:
        """
        Phát audio ra thiết bị. Chạy trong executor để không block event loop.

        Args:
            audio: Dữ liệu audio cần phát
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._play_sync, audio)

    def _play_sync(self, audio: AudioOutput) -> None:
        """Phát audio đồng bộ (chạy trong thread riêng)."""
        data = audio.data.astype(np.float32)

        # Resample nếu cần
        if audio.sample_rate != self._device_sr:
            common = gcd(audio.sample_rate, self._device_sr)
            up = self._device_sr // common
            down = audio.sample_rate // common
            data = resample_poly(data, up, down).astype(np.float32)

        # Chuyển mono → stereo nếu thiết bị cần stereo
        if self._device_channels == 2 and data.ndim == 1:
            data = np.column_stack([data, data])

        try:
            sd.play(data, samplerate=self._device_sr, device=self._device_idx, blocking=True)
        except Exception as e:
            logger.error(f"Lỗi khi phát audio: {e}")

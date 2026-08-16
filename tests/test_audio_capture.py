"""Regression tests cho microphone capture."""

from __future__ import annotations

import asyncio

import sounddevice as sd

from src.audio import capture as capture_module
from src.audio.capture import MicCapture


def test_capture_retries_native_sample_rate_after_portaudio_error(monkeypatch) -> None:
    """Một số driver Windows nhận check 16kHz nhưng chỉ mở được native rate."""

    class FakeStream:
        def __init__(self) -> None:
            self.started = False

        def start(self) -> None:
            self.started = True

    mic = MicCapture.__new__(MicCapture)
    mic._device_idx = 1
    mic.target_sr = 16000
    mic._device_sr = 44100
    mic._stream_sr = 16000
    mic.chunk_ms = 30
    mic._frames_per_chunk = 480
    mic._stream = None
    mic._audio_callback = lambda *_args: None

    monkeypatch.setattr(
        capture_module.sd,
        "query_devices",
        lambda *_args, **_kwargs: {"max_input_channels": 1},
    )
    monkeypatch.setattr(
        capture_module.sd, "check_input_settings", lambda **_kwargs: None
    )
    attempted_rates: list[int] = []
    stream = FakeStream()

    def fake_open_stream(_channels: int) -> FakeStream:
        attempted_rates.append(mic._stream_sr)
        if len(attempted_rates) == 1:
            raise sd.PortAudioError("cannot open 16kHz", -9999)
        return stream

    monkeypatch.setattr(mic, "_open_stream", fake_open_stream)

    asyncio.run(mic.start())

    assert attempted_rates == [16000, 44100]
    assert mic._stream_sr == 44100
    assert stream.started

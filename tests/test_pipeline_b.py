import asyncio
from types import SimpleNamespace

import numpy as np

from src.audio.capture import AudioChunk
from src.audio.loopback import WasapiLoopbackCapture
from src.config.loader import AppConfig
from src.pipeline.pipeline_b import PipelineB


def test_pipeline_b_uses_independent_reverse_direction_config() -> None:
    pipeline = PipelineB(
        AppConfig(
            {
                "audio": {
                    "sample_rate": 16000,
                    "chunk_ms": 30,
                    "loopback_device": "System audio speakers",
                    "headphones_device": "Headphones",
                },
                "vad": {},
                "pipeline": {},
                "pipeline_b": {"source_lang": "en", "target_lang": "vi"},
                "correction": {"vocabulary_hints_en": ["Orion ledger"]},
                "logging": {},
            }
        )
    )

    assert pipeline._source_lang == "en"
    assert pipeline._target_lang == "vi"
    assert pipeline._loopback_device == "System audio speakers"
    assert pipeline._headphones_device == "Headphones"
    assert pipeline._correction_vocabulary_hints == ("Orion ledger",)


def test_loopback_capture_drops_oldest_chunk_when_queue_is_full() -> None:
    queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=1)
    capture = WasapiLoopbackCapture(queue, device_name=None)
    old_chunk = AudioChunk(np.array([0.1], dtype=np.float32), timestamp=1.0)
    new_chunk = AudioChunk(np.array([0.2], dtype=np.float32), timestamp=2.0)
    queue.put_nowait(old_chunk)

    capture._enqueue_from_callback(new_chunk)

    queued_chunk = queue.get_nowait()
    assert queued_chunk.timestamp == 2.0
    assert capture._dropped_chunks == 1


def test_loopback_callback_uses_pyaudio_module_continue_constant() -> None:
    capture = WasapiLoopbackCapture(asyncio.Queue(), device_name=None)
    capture._pyaudio = SimpleNamespace(paContinue=42)
    capture._channels = 1
    capture._stream_sr = 16000

    callback_data = np.array([0.1], dtype=np.float32).tobytes()
    returned_data, callback_status = capture._audio_callback(
        callback_data, 1, None, None
    )

    assert returned_data == callback_data
    assert callback_status == 42

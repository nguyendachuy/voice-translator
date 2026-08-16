"""Unit tests cho logic phụ đề, không tạo cửa sổ tkinter."""

from __future__ import annotations

import asyncio
import logging
import queue
import time
from types import SimpleNamespace

import pytest

from src.pipeline.pipeline_a import _playback_task, _stt_translate_task, _tts_synth_task
from src.stt.base import STTResult
from src.ui.subtitle_overlay import SubtitleUpdate, publish_subtitle
from src.vad.silero_vad import Utterance


def test_subtitle_update_formats_all_four_live_caption_lines() -> None:
    expected_lines = {
        ("A", "raw"): "[Bạn nói - VI]: Xin chào",
        ("A", "translated"): "[Bạn nói - EN]: Hello",
        ("B", "raw"): "[Đối phương - EN]: Good morning",
        ("B", "translated"): "[Đối phương - VI]: Chào buổi sáng",
    }

    for (pipeline, phase), expected in expected_lines.items():
        update = SubtitleUpdate(pipeline, phase, expected.split(": ", 1)[1])
        assert update.format_line() == expected


def test_subtitle_update_collapses_multiline_whitespace() -> None:
    update = SubtitleUpdate("A", "raw", "  Xin chào\n  mọi người  ")

    assert update.format_line() == "[Bạn nói - VI]: Xin chào mọi người"


def test_long_subtitle_keeps_beginning_and_end_when_truncated() -> None:
    update = SubtitleUpdate("B", "translated", "bắt đầu " + "x" * 500 + " kết thúc")

    line = update.format_line(max_chars=40)

    assert "bắt đầu" in line
    assert "kết thúc" in line
    assert "…" in line


def test_publish_subtitle_keeps_latest_update_when_queue_is_full() -> None:
    updates: queue.Queue[SubtitleUpdate] = queue.Queue(maxsize=1)
    old_update = SubtitleUpdate("A", "raw", "Câu cũ")
    latest_update = SubtitleUpdate("A", "raw", "Câu mới")
    updates.put_nowait(old_update)

    publish_subtitle(updates, latest_update)

    assert updates.get_nowait() == latest_update


def test_muted_playback_consumes_tts_audio_without_audio_player() -> None:
    async def run() -> None:
        tts_queue: asyncio.Queue[object] = asyncio.Queue()
        task = asyncio.create_task(
            _playback_task(tts_queue, player=None, pipeline_name="A", mute_playback=True)
        )
        await tts_queue.put(object())
        await asyncio.sleep(0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())


def test_translated_subtitle_is_published_before_slow_tts_finishes() -> None:
    class FakeSTT:
        def transcribe(self, _audio, _language):
            return STTResult("xin chào", "vi", 1.0, 0.0)

    class FakeTranslate:
        def translate(self, _text, _source_language, _target_language):
            return SimpleNamespace(text="hello")

    class SlowFailingTTS:
        def __init__(self) -> None:
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def synthesize(self, _text, _language):
            self.started.set()
            await self.release.wait()
            raise RuntimeError("TTS test failure")

    async def run() -> None:
        stt_queue: asyncio.Queue[Utterance] = asyncio.Queue()
        translated_queue: asyncio.Queue = asyncio.Queue()
        tts_queue: asyncio.Queue = asyncio.Queue()
        subtitles: queue.Queue[SubtitleUpdate] = queue.Queue()
        slow_tts = SlowFailingTTS()
        stt_task = asyncio.create_task(
            _stt_translate_task(
                stt_queue,
                translated_queue,
                FakeSTT(),
                FakeTranslate(),
                "vi",
                "en",
                dedupe_enabled=False,
                min_translate_utterance_sec=0.0,
                subtitle_queue=subtitles,
            )
        )
        tts_task = asyncio.create_task(
            _tts_synth_task(translated_queue, tts_queue, slow_tts, "en")
        )
        now = time.monotonic()
        await stt_queue.put(Utterance(np.zeros(16000), now, now + 1.0))
        await asyncio.wait_for(slow_tts.started.wait(), timeout=1.0)

        updates = [subtitles.get_nowait() for _ in range(subtitles.qsize())]
        assert SubtitleUpdate("A", "translated", "hello") in updates

        slow_tts.release.set()
        with pytest.raises(RuntimeError, match="TTS test failure"):
            await tts_task
        stt_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stt_task

    import numpy as np

    asyncio.run(run())


def test_subtitles_continue_when_tts_synthesis_is_skipped(caplog) -> None:
    class FakeSTT:
        def transcribe(self, _audio, _language):
            return STTResult("xin chào", "vi", 1.0, 0.0)

    class FakeTranslate:
        def translate(self, _text, _source_language, _target_language):
            return SimpleNamespace(text="hello")

    async def run() -> None:
        stt_queue: asyncio.Queue[Utterance] = asyncio.Queue()
        translated_queue: asyncio.Queue = asyncio.Queue()
        subtitles: queue.Queue[SubtitleUpdate] = queue.Queue()
        task = asyncio.create_task(
            _stt_translate_task(
                stt_queue,
                translated_queue,
                FakeSTT(),
                FakeTranslate(),
                "vi",
                "en",
                dedupe_enabled=False,
                min_translate_utterance_sec=0.0,
                subtitle_queue=subtitles,
                tts_enabled=False,
            )
        )
        now = time.monotonic()
        await stt_queue.put(Utterance(np.zeros(16000), now, now + 1.0))
        for _ in range(20):
            if not subtitles.empty():
                break
            await asyncio.sleep(0.01)
        assert SubtitleUpdate("A", "translated", "hello") in list(subtitles.queue)
        assert translated_queue.empty()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    import numpy as np

    caplog.set_level(logging.INFO, logger="src.pipeline.pipeline_a")
    asyncio.run(run())
    assert "TTS=skipped" in caplog.text

"""Pipeline B: system-audio loopback EN -> STT -> VI TTS -> tai nghe that."""

from __future__ import annotations

import asyncio
import logging
from queue import Queue

from src.audio.capture import AudioChunk
from src.audio.loopback import WasapiLoopbackCapture
from src.audio.output import AudioOutput, AudioPlayer
from src.pipeline.pipeline_a import (
    _TranslatedItem,
    _playback_task,
    _stt_translate_task,
    _tts_synth_task,
    build_correction_provider,
    build_providers,
)
from src.ui.subtitle_overlay import SubtitleUpdate
from src.vad.silero_vad import SileroVAD, Utterance

logger = logging.getLogger(__name__)


class PipelineB:
    """Pipeline độc lập: system audio EN qua WASAPI loopback -> tai nghe VI."""

    def __init__(
        self, config, subtitle_queue: Queue[SubtitleUpdate] | None = None
    ) -> None:
        self.config = config
        audio_cfg = config.get("audio") or {}
        vad_cfg = config.get("vad") or {}
        pipeline_cfg = config.get("pipeline") or {}
        pipeline_b_cfg = config.get("pipeline_b") or {}
        correction_cfg = config.get("correction") or {}

        self._loopback_device = audio_cfg.get("loopback_device")
        self._headphones_device = audio_cfg.get("headphones_device")
        self._sample_rate = audio_cfg.get("sample_rate", 16000)
        self._chunk_ms = audio_cfg.get("chunk_ms", 30)
        self._silence_threshold = vad_cfg.get("silence_threshold_sec", 0.8)
        self._vad_threshold = vad_cfg.get("vad_threshold", 0.5)
        self._max_utterance_sec = vad_cfg.get("max_utterance_sec", 10.0)
        self._min_utterance_sec = vad_cfg.get("min_utterance_sec", 0.35)
        self._source_lang = pipeline_b_cfg.get("source_lang", "en")
        self._target_lang = pipeline_b_cfg.get("target_lang", "vi")
        self._log_latency = (config.get("logging") or {}).get("log_latency", True)
        subtitles_cfg = config.get("subtitles") or {}
        self._mute_playback = bool(subtitles_cfg.get("mute_playback_b", False))
        self._subtitle_queue = subtitle_queue
        tts_cfg = config.get("tts", "pipeline_b") or {}
        self._tts_enabled = bool(tts_cfg.get("synthesize", True))
        self._play_audio = (
            self._tts_enabled
            and bool(tts_cfg.get("play_audio", True))
            and not self._mute_playback
        )
        self._correction_enabled = correction_cfg.get("enabled", False)
        self._correction_history_size = correction_cfg.get("max_context_utterances", 5)
        configured_hints = correction_cfg.get("vocabulary_hints_en", [])
        if not isinstance(configured_hints, list):
            raise ValueError("correction.vocabulary_hints_en phải là một danh sách chuỗi.")
        self._correction_vocabulary_hints = tuple(
            hint for hint in configured_hints if isinstance(hint, str) and hint.strip()
        )
        self._hold_next_utterance_sec = pipeline_cfg.get("hold_next_utterance_sec", 0.0)
        self._min_translate_utterance_sec = pipeline_cfg.get(
            "min_translate_utterance_sec", 0.7
        )
        self._short_related_repeat_max_sec = pipeline_cfg.get(
            "short_related_repeat_max_sec", 1.0
        )
        self._dedupe_enabled = pipeline_cfg.get("dedupe_enabled", True)
        self._dedupe_similarity_threshold = pipeline_cfg.get(
            "dedupe_similarity_threshold", 0.92
        )
        self._dedupe_window_sec = pipeline_cfg.get("dedupe_window_sec", 6.0)

    async def run(self) -> None:
        """Chay Pipeline B voi queue va task rieng, khong chia se voi Pipeline A."""
        logger.info("=" * 60)
        logger.info("Pipeline B khởi động: EN (system-audio loopback) -> VI (tai nghe)")
        logger.info("  Loopback device: %s", self._loopback_device or "Windows default")
        logger.info("  Headphones     : %s", self._headphones_device or "Windows default")
        logger.info("=" * 60)

        stt, translate, tts = build_providers(self.config)
        correction_provider = build_correction_provider(self.config)
        loop = asyncio.get_running_loop()
        logger.info("[Pipeline B] Đang load các model AI...")
        await loop.run_in_executor(None, stt.load_model)
        await loop.run_in_executor(None, translate.load_model)
        if correction_provider is not None:
            await loop.run_in_executor(None, correction_provider.load_model)

        loopback_queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=100)
        stt_queue: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=20)
        translated_queue: asyncio.Queue[_TranslatedItem] = asyncio.Queue(maxsize=20)
        tts_queue: asyncio.Queue[AudioOutput] | None = (
            asyncio.Queue(maxsize=20) if self._play_audio else None
        )
        capture = WasapiLoopbackCapture(
            queue=loopback_queue,
            device_name=self._loopback_device,
            sample_rate=self._sample_rate,
            chunk_ms=self._chunk_ms,
        )
        vad = SileroVAD(
            input_queue=loopback_queue,
            output_queue=stt_queue,
            silence_threshold_sec=self._silence_threshold,
            vad_threshold=self._vad_threshold,
            max_utterance_sec=self._max_utterance_sec,
            min_utterance_sec=self._min_utterance_sec,
        )
        player = AudioPlayer(
            device_name=self._headphones_device
        ) if self._play_audio else None
        await capture.start()
        tasks = [
            asyncio.create_task(vad.run(), name="pipeline-b-vad"),
            asyncio.create_task(
                _stt_translate_task(
                    stt_queue,
                    translated_queue,
                    stt,
                    translate,
                    self._source_lang,
                    self._target_lang,
                    self._correction_enabled,
                    self._correction_history_size,
                    self._dedupe_enabled,
                    self._dedupe_similarity_threshold,
                    self._dedupe_window_sec,
                    self._hold_next_utterance_sec,
                    self._min_translate_utterance_sec,
                    self._short_related_repeat_max_sec,
                    correction_provider,
                    self._correction_vocabulary_hints,
                    "B",
                    self._subtitle_queue,
                    self._tts_enabled,
                    self._log_latency,
                ),
                name="pipeline-b-stt-translate",
            ),
        ]
        if self._tts_enabled:
            tasks.append(
                asyncio.create_task(
                _tts_synth_task(
                    translated_queue,
                    tts_queue,
                    tts,
                    self._target_lang,
                    self._log_latency,
                    "B",
                ),
                name="pipeline-b-tts",
                )
            )
        if self._play_audio:
            tasks.append(
                asyncio.create_task(
                _playback_task(
                    tts_queue, player, "B"
                ),
                name="pipeline-b-playback",
                )
            )
        logger.info("Pipeline B đang chạy độc lập. Nhấn Ctrl+C để dừng.")
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("[Pipeline B] Lỗi pipeline")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await capture.stop()
            logger.info("Pipeline B đã dừng hoàn toàn")

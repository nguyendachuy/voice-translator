"""
pipeline/pipeline_a.py — Pipeline A: Mic tiếng Việt → Teams nghe tiếng Anh

Luồng xử lý:
  Mic thật (VI) → VAD → STT (VI) → Correction → Dịch (VI→EN) → TTS → VoiceMeeter → Teams

Kiến trúc bất đồng bộ với queue:
  - MicCapture chạy callback trong thread sounddevice
  - VAD chạy trong asyncio task, đọc mic_queue, ghi vào stt_queue
  - STT + Translate + TTS chạy trong asyncio task, đọc stt_queue, ghi vào tts_queue
  - AudioPlayer chạy trong asyncio task, đọc tts_queue và phát audio

  Mỗi bước chạy độc lập, không chờ nhau — giảm độ trễ tổng thể.
"""

import asyncio
import logging
import re
import time
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from queue import Queue
from typing import TYPE_CHECKING

from src.audio.capture import AudioChunk, MicCapture
from src.audio.output import AudioOutput, AudioPlayer
from src.ui.subtitle_overlay import SubtitleUpdate, publish_subtitle
from src.vad.silero_vad import SileroVAD, Utterance

if TYPE_CHECKING:
    from src.config.loader import AppConfig
    from src.correction.base import BaseCorrectionProvider
    from src.stt.base import BaseSTTProvider
    from src.translate.base import BaseTranslateProvider
    from src.tts.base import BaseTTSProvider

logger = logging.getLogger(__name__)


@dataclass
class _TranslatedItem:
    stt_text: str
    translated_text: str
    stt_latency_sec: float
    correction_latency_sec: float
    correction_fallback_used: bool
    correction_fallback_count: int
    translate_latency_sec: float
    t_vad_done: float


def _enqueue_latest(queue: asyncio.Queue, item, queue_name: str) -> None:
    """
    Với realtime, khi queue đầy thì bỏ item cũ nhất để ưu tiên nội dung mới.
    """
    try:
        queue.put_nowait(item)
        return
    except asyncio.QueueFull:
        pass

    try:
        _ = queue.get_nowait()
    except asyncio.QueueEmpty:
        return

    try:
        queue.put_nowait(item)
        logger.warning("Queue '%s' đầy, đã bỏ 1 item cũ để giữ realtime.", queue_name)
    except asyncio.QueueFull:
        return


def _text_similarity(a: str, b: str) -> float:
    return SequenceMatcher(a=a.lower(), b=b.lower()).ratio()


def _is_repeated_fragment(previous_text: str, current_text: str) -> bool:
    """
    Nhận diện STT bị cắt thành hậu tố/đoạn con của câu vừa phát.

    Chỉ nhận diện ít nhất hai từ liên tiếp để không chặn một từ đơn lẻ người
    dùng có thể chủ động nói lại.
    """
    previous_words = re.findall(r"\w+", previous_text.lower(), flags=re.UNICODE)
    current_words = re.findall(r"\w+", current_text.lower(), flags=re.UNICODE)
    if len(current_words) < 2 or len(current_words) >= len(previous_words):
        return False

    fragment_length = len(current_words)
    return any(
        previous_words[index:index + fragment_length] == current_words
        for index in range(len(previous_words) - fragment_length + 1)
    )


def _is_short_related_repeat(
    previous_text: str,
    current_text: str,
    current_duration_sec: float,
    max_duration_sec: float,
) -> bool:
    """
    Nhận diện hallucination ngắn bám theo vài từ của câu vừa phát.

    Chỉ áp dụng cho utterance ngắn và khi ít nhất hai từ của câu mới trùng với
    câu trước; các câu khác chủ đề vẫn tiếp tục đi vào reviewer/Translate.
    """
    if current_duration_sec > max(0.0, max_duration_sec):
        return False

    previous_word_list = re.findall(r"\w+", previous_text.lower(), flags=re.UNICODE)
    current_word_list = re.findall(r"\w+", current_text.lower(), flags=re.UNICODE)
    if len(current_word_list) < 2 or len(current_word_list) > len(previous_word_list):
        return False

    previous_words = set(previous_word_list)
    current_words = set(current_word_list)
    shared_words = previous_words & current_words
    return len(shared_words) >= 2 and len(shared_words) / len(current_words) >= 0.5


def _utterance_duration_sec(utterance: Utterance, sample_rate: int = 16000) -> float:
    """
    Tính thời lượng audio có giọng thực tế.

    VAD chỉ flush buffer sau một khoảng lặng. Vì vậy end_time - start_time
    gồm cả khoảng lặng chờ cắt câu và không được dùng cho các ngưỡng lọc STT.
    """
    audio = getattr(utterance, "audio", None)
    if audio is not None:
        try:
            return max(0.0, len(audio) / float(sample_rate))
        except Exception:
            pass

    start_time = getattr(utterance, "start_time", None)
    end_time = getattr(utterance, "end_time", None)
    if isinstance(start_time, (int, float)) and isinstance(end_time, (int, float)):
        return max(0.0, float(end_time) - float(start_time))

    return 0.0


def _should_skip_short_utterance(duration_sec: float, min_translate_utterance_sec: float) -> bool:
    return duration_sec < max(0.0, min_translate_utterance_sec)


def build_providers(config: "AppConfig"):
    """
    Khởi tạo các provider dựa trên cấu hình.

    Returns:
        Tuple (stt_provider, translate_provider, tts_provider)
    """
    # --- STT ---
    if config.get("stt", "provider") == "faster_whisper":
        from src.stt.faster_whisper_provider import FasterWhisperProvider
        fw_cfg = config.get("stt", "faster_whisper") or {}
        stt = FasterWhisperProvider(
            model_size=fw_cfg.get("model_size", "medium"),
            device=fw_cfg.get("device", "cuda"),
            compute_type=fw_cfg.get("compute_type", "float16"),
            language=fw_cfg.get("language", "vi"),
            beam_size=fw_cfg.get("beam_size", 5),
            vad_filter=fw_cfg.get("vad_filter", True),
        )
    else:
        raise ValueError(f"STT provider '{config.get('stt', 'provider')}' chưa được hỗ trợ")

    # --- Translate ---
    if config.get("translate", "provider") == "nllb":
        from src.translate.nllb_provider import NLLBProvider
        nllb_cfg = config.get("translate", "nllb") or {}
        translate = NLLBProvider(
            model_name=nllb_cfg.get("model_name", "facebook/nllb-200-distilled-600M"),
            device=nllb_cfg.get("device", "cuda"),
            max_new_tokens=nllb_cfg.get("max_new_tokens", 256),
            num_beams=nllb_cfg.get("num_beams", 2),
            repetition_penalty=nllb_cfg.get("repetition_penalty", 1.1),
        )
    else:
        raise ValueError(f"Translate provider '{config.get('translate', 'provider')}' chưa được hỗ trợ")

    # --- TTS ---
    if config.get("tts", "provider") == "edge_tts":
        from src.tts.edge_tts_provider import EdgeTTSProvider
        et_cfg = config.get("tts", "edge_tts") or {}
        tts = EdgeTTSProvider(
            voice_en=et_cfg.get("voice_en", "en-US-JennyNeural"),
            voice_vi=et_cfg.get("voice_vi", "vi-VN-HoaiMyNeural"),
            rate=et_cfg.get("rate", "+10%"),
        )
    else:
        raise ValueError(f"TTS provider '{config.get('tts', 'provider')}' chưa được hỗ trợ")

    return stt, translate, tts


def build_correction_provider(config: "AppConfig") -> "BaseCorrectionProvider | None":
    """Tạo correction provider khi người dùng bật rõ ràng trong config."""
    correction_cfg = config.get("correction") or {}
    if not correction_cfg.get("enabled", False):
        return None

    provider_name = correction_cfg.get("provider", "local_llm")
    common = {
        "max_context_utterances": correction_cfg.get("max_context_utterances", 5),
        "max_tokens": correction_cfg.get("max_tokens", 96),
        "confidence_mode": correction_cfg.get("confidence_mode", "conservative"),
    }
    if provider_name == "local_llm":
        from src.correction.local_llm_provider import LocalLLMCorrectionProvider

        model_path = correction_cfg.get("model_path")
        if not model_path:
            raise ValueError("correction.model_path là bắt buộc cho provider local_llm.")
        return LocalLLMCorrectionProvider(
            model_path=model_path,
            n_gpu_layers=correction_cfg.get("n_gpu_layers", -1),
            n_ctx=correction_cfg.get("n_ctx", 1024),
            **common,
        )
    if provider_name == "openai_api":
        from src.correction.openai_api_provider import OpenAICorrectionProvider

        return OpenAICorrectionProvider(
            model=correction_cfg.get("model", "gpt-4o-mini"), **common
        )
    raise ValueError(f"Correction provider '{provider_name}' chưa được hỗ trợ")


async def _stt_translate_task(
    stt_queue: asyncio.Queue,
    translated_queue: asyncio.Queue,
    stt: "BaseSTTProvider",
    translate: "BaseTranslateProvider",
    source_lang: str,
    target_lang: str,
    correction_enabled: bool = False,
    correction_history_size: int = 5,
    dedupe_enabled: bool = True,
    dedupe_similarity_threshold: float = 0.92,
    dedupe_window_sec: float = 6.0,
    review_cooldown_sec: float = 0.0,
    min_translate_utterance_sec: float = 0.7,
    short_related_repeat_max_sec: float = 1.0,
    correction_provider: "BaseCorrectionProvider | None" = None,
    correction_vocabulary_hints: tuple[str, ...] = (),
    pipeline_name: str = "A",
    subtitle_queue: Queue[SubtitleUpdate] | None = None,
    tts_enabled: bool = True,
    log_latency: bool = True,
) -> None:
    """
    Task xử lý STT → Correction (tùy chọn) → Dịch.
    Đọc Utterance từ stt_queue, đưa kết quả dịch sang translated_queue.
    Chạy vô hạn cho đến khi bị cancel. Mọi utterance đủ dài để dịch cũng được
    gửi vào corrector để sửa theo ngữ cảnh; guard luôn fallback về STT gốc.
    """
    logger.info("[Pipeline %s] Task STT→Correction→Translate đã sẵn sàng", pipeline_name)
    loop = asyncio.get_running_loop()
    if correction_enabled and correction_provider is None:
        raise ValueError("Correction được bật nhưng chưa có correction provider.")
    history: deque[str] = deque(maxlen=max(1, correction_history_size))
    correction_fallback_count = 0
    last_emitted_text: str | None = None
    last_emitted_at: float = 0.0
    last_translated_text: str | None = None
    last_raw_text: str | None = None
    last_raw_at: float = 0.0

    try:
        while True:
            utterance: Utterance = await stt_queue.get()
            utterance_duration = _utterance_duration_sec(utterance)
            if _should_skip_short_utterance(utterance_duration, min_translate_utterance_sec):
                logger.info(
                    "[STT] Bỏ qua utterance quá ngắn trước STT (%.2fs < %.2fs)",
                    utterance_duration,
                    min_translate_utterance_sec,
                )
                continue
            t_stt_start = time.monotonic()
            stt_result = await loop.run_in_executor(
                None, stt.transcribe, utterance.audio, source_lang
            )
            stt_latency = time.monotonic() - t_stt_start
            raw_text = stt_result.text.strip()
            if not raw_text:
                logger.debug("[STT] Kết quả rỗng, bỏ qua utterance này")
                continue
            logger.info("[Pipeline %s][STT-raw] %r", pipeline_name, raw_text)
            publish_subtitle(
                subtitle_queue, SubtitleUpdate(pipeline_name, "raw", raw_text)
            )

            now = time.monotonic()

            # Cooldown ngắn sau khi vừa phát 1 câu để tránh xử lý lặp do VAD cắt chồng.
            if review_cooldown_sec > 0.0 and (now - last_emitted_at) <= review_cooldown_sec:
                logger.info(
                    "[STT] Bỏ qua utterance trong cooldown sau câu trước (%.1fs)",
                    review_cooldown_sec,
                )
                continue

            # Dedupe sớm trên raw STT để tránh gọi LLM correction lặp cho cùng một ý.
            if dedupe_enabled and last_raw_text:
                raw_similarity = _text_similarity(last_raw_text, raw_text)
                raw_within_window = (now - last_raw_at) <= max(0.0, dedupe_window_sec)
                if raw_within_window and _is_repeated_fragment(last_raw_text, raw_text):
                    logger.info(
                        "[STT] Bỏ qua mảnh câu lặp từ utterance trước "
                        "(window=%.1fs)",
                        dedupe_window_sec,
                    )
                    last_raw_text = raw_text
                    last_raw_at = now
                    continue
                if raw_within_window and _is_short_related_repeat(
                    last_raw_text,
                    raw_text,
                    utterance_duration,
                    short_related_repeat_max_sec,
                ):
                    logger.info(
                        "[STT] Bỏ qua utterance ngắn có nội dung lặp với câu trước "
                        "(duration=%.2fs, window=%.1fs)",
                        utterance_duration,
                        dedupe_window_sec,
                    )
                    last_raw_text = raw_text
                    last_raw_at = now
                    continue
                if raw_within_window and raw_similarity >= dedupe_similarity_threshold:
                    logger.info(
                        "[STT] Bỏ qua raw STT gần trùng trước correction (sim=%.2f, window=%.1fs)",
                        raw_similarity,
                        dedupe_window_sec,
                    )
                    continue

            current_text = raw_text
            correction_latency = 0.0
            correction_fallback_used = False
            if correction_enabled:
                t_correction_start = time.monotonic()
                correction_result = await loop.run_in_executor(
                    None,
                    correction_provider.correct,
                    raw_text,
                    tuple(history),
                    correction_vocabulary_hints,
                )
                correction_latency = time.monotonic() - t_correction_start
                current_text = correction_result.corrected_text
                correction_fallback_used = correction_result.fallback_used
                if correction_fallback_used:
                    correction_fallback_count += 1
                    logger.warning(
                        "[Pipeline %s][Correction] fallback_used=True (tổng=%d)",
                        pipeline_name,
                        correction_fallback_count,
                    )
                logger.info(
                    "[Pipeline %s][Correction] %r%s | latency=%.3fs",
                    pipeline_name,
                    current_text,
                    " (đã sửa)" if correction_result.was_changed else "",
                    correction_latency,
                )
            if dedupe_enabled and last_emitted_text:
                similarity = _text_similarity(last_emitted_text, current_text)
                within_window = (now - last_emitted_at) <= max(0.0, dedupe_window_sec)
                if within_window and similarity >= dedupe_similarity_threshold:
                    logger.info(
                        "[STT] Bỏ qua câu gần trùng trước đó (sim=%.2f, window=%.1fs)",
                        similarity,
                        dedupe_window_sec,
                    )
                    last_raw_text = raw_text
                    last_raw_at = now
                    continue

            logger.info("[Pipeline %s][STT] %r", pipeline_name, current_text)

            t_translate_start = time.monotonic()
            translate_result = await loop.run_in_executor(
                None, translate.translate, current_text, source_lang, target_lang
            )
            translate_latency = time.monotonic() - t_translate_start
            translated_text = translate_result.text.strip()
            if dedupe_enabled and last_translated_text:
                translated_similarity = _text_similarity(last_translated_text, translated_text)
                within_window = (now - last_emitted_at) <= max(0.0, dedupe_window_sec)
                if within_window and translated_similarity >= dedupe_similarity_threshold:
                    logger.info(
                        "[Translate] Bỏ qua bản dịch gần trùng trước đó "
                        "(sim=%.2f, window=%.1fs)",
                        translated_similarity,
                        dedupe_window_sec,
                    )
                    last_raw_text = raw_text
                    last_raw_at = now
                    continue

            logger.info("[Pipeline %s][Translate] %r", pipeline_name, translated_text)

            payload = _TranslatedItem(
                stt_text=current_text,
                translated_text=translated_text,
                stt_latency_sec=stt_latency,
                correction_latency_sec=correction_latency,
                correction_fallback_used=correction_fallback_used,
                correction_fallback_count=correction_fallback_count,
                translate_latency_sec=translate_latency,
                t_vad_done=utterance.end_time,
            )
            publish_subtitle(
                subtitle_queue,
                SubtitleUpdate(pipeline_name, "translated", translated_text),
            )
            if tts_enabled:
                _enqueue_latest(translated_queue, payload, "translated_queue")
            elif log_latency:
                t_done = time.monotonic()
                logger.info(
                    f"[Pipeline {pipeline_name}][Latency] STT={stt_latency:.3f}s | "
                    f"Correction={correction_latency:.3f}s | "
                    f"Translate={translate_latency:.3f}s | TTS=skipped | "
                    f"End-to-end={t_done-utterance.end_time:.3f}s | "
                    f"fallback_used={correction_fallback_used} "
                    f"(total={correction_fallback_count})"
                )
            history.append(current_text)
            last_emitted_text = current_text
            last_emitted_at = now
            last_translated_text = translated_text
            last_raw_text = raw_text
            last_raw_at = now

    except asyncio.CancelledError:
        logger.info("[Pipeline %s] Task STT→Correction→Translate đã dừng", pipeline_name)
        raise


async def _tts_synth_task(
    translated_queue: asyncio.Queue,
    tts_queue: asyncio.Queue | None,
    tts: "BaseTTSProvider",
    target_lang: str,
    log_latency: bool = True,
    pipeline_name: str = "A",
) -> None:
    """
    Task xử lý TTS độc lập để tránh nghẽn STT/Translate khi mạng TTS chậm.
    """
    logger.info("[Pipeline %s] Task TTS đã sẵn sàng", pipeline_name)
    try:
        while True:
            item: _TranslatedItem = await translated_queue.get()
            t_tts_start = time.monotonic()
            tts_result = await tts.synthesize(item.translated_text, target_lang)
            t_done = time.monotonic()

            if log_latency:
                logger.info(
                    f"[Pipeline {pipeline_name}][Latency] STT={item.stt_latency_sec:.3f}s | "
                    f"Correction={item.correction_latency_sec:.3f}s | "
                    f"Translate={item.translate_latency_sec:.3f}s | "
                    f"TTS={t_done-t_tts_start:.3f}s | "
                    f"End-to-end={t_done-item.t_vad_done:.3f}s | "
                    f"fallback_used={item.correction_fallback_used} "
                    f"(total={item.correction_fallback_count})"
                )

            audio_out = AudioOutput(
                data=tts_result.audio,
                sample_rate=tts_result.sample_rate,
            )
            if tts_queue is not None:
                _enqueue_latest(tts_queue, audio_out, "tts_queue")
    except asyncio.CancelledError:
        logger.info("[Pipeline %s] Task TTS đã dừng", pipeline_name)
        raise


async def _playback_task(
    tts_queue: asyncio.Queue,
    player: AudioPlayer | None,
    pipeline_name: str = "A",
    mute_playback: bool = False,
) -> None:
    """
    Task phát audio ra VoiceMeeter.
    Chạy vô hạn cho đến khi bị cancel.
    """
    logger.info(
        "[Pipeline %s] Task Playback đã sẵn sàng%s",
        pipeline_name,
        " (muted)" if mute_playback else "",
    )
    if not mute_playback and player is None:
        raise ValueError("Playback bật nhưng chưa có AudioPlayer.")
    try:
        while True:
            audio_out: AudioOutput = await tts_queue.get()
            if not mute_playback:
                await player.play(audio_out)
    except asyncio.CancelledError:
        logger.info("[Pipeline %s] Task Playback đã dừng", pipeline_name)
        raise


class PipelineA:
    """
    Pipeline A: VI mic → EN voice → VoiceMeeter.

    Sử dụng:
        pipeline = PipelineA(config)
        await pipeline.run()   # chạy vô hạn cho đến Ctrl+C
    """

    def __init__(
        self,
        config: "AppConfig",
        subtitle_queue: Queue[SubtitleUpdate] | None = None,
    ):
        self.config = config

        audio_cfg = config.get("audio") or {}
        vad_cfg = config.get("vad") or {}

        self._input_device = audio_cfg.get("input_device")
        self._output_device = audio_cfg.get("output_device")
        self._sample_rate = audio_cfg.get("sample_rate", 16000)
        self._chunk_ms = audio_cfg.get("chunk_ms", 30)

        self._silence_threshold = vad_cfg.get("silence_threshold_sec", 0.8)
        self._vad_threshold = vad_cfg.get("vad_threshold", 0.5)
        self._max_utterance_sec = vad_cfg.get("max_utterance_sec", 10.0)
        self._min_utterance_sec = vad_cfg.get("min_utterance_sec", 0.35)

        pipeline_a_cfg = config.get("pipeline_a") or {}
        self._source_lang = pipeline_a_cfg.get(
            "source_lang", config.get("translate", "source_lang") or "vi"
        )
        self._target_lang = pipeline_a_cfg.get(
            "target_lang", config.get("translate", "target_lang") or "en"
        )
        self._log_latency = (config.get("logging") or {}).get("log_latency", True)
        subtitles_cfg = config.get("subtitles") or {}
        self._mute_playback = bool(subtitles_cfg.get("mute_playback_a", False))
        self._subtitle_queue = subtitle_queue
        tts_cfg = config.get("tts", "pipeline_a") or {}
        self._tts_enabled = bool(tts_cfg.get("synthesize", True))
        self._play_audio = (
            self._tts_enabled
            and bool(tts_cfg.get("play_audio", True))
            and not self._mute_playback
        )
        correction_cfg = config.get("correction") or {}
        self._correction_enabled = correction_cfg.get("enabled", False)
        self._correction_history_size = correction_cfg.get("max_context_utterances", 5)
        configured_hints = correction_cfg.get("vocabulary_hints", [])
        if not isinstance(configured_hints, list):
            raise ValueError("correction.vocabulary_hints phải là một danh sách chuỗi.")
        self._correction_vocabulary_hints = tuple(
            hint for hint in configured_hints if isinstance(hint, str) and hint.strip()
        )
        pipeline_cfg = config.get("pipeline") or {}
        self._hold_next_utterance_sec = pipeline_cfg.get("hold_next_utterance_sec", 0.0)
        self._min_translate_utterance_sec = pipeline_cfg.get("min_translate_utterance_sec", 0.7)
        self._short_related_repeat_max_sec = pipeline_cfg.get("short_related_repeat_max_sec", 1.0)
        self._dedupe_enabled = pipeline_cfg.get("dedupe_enabled", True)
        self._dedupe_similarity_threshold = pipeline_cfg.get("dedupe_similarity_threshold", 0.92)
        self._dedupe_window_sec = pipeline_cfg.get("dedupe_window_sec", 6.0)

    async def run(self) -> None:
        """
        Chạy toàn bộ pipeline A.
        Dừng lại sạch sẽ khi nhận Ctrl+C (KeyboardInterrupt / CancelledError).
        """
        logger.info("=" * 60)
        logger.info("Pipeline A khởi động: VI (mic) → EN (VoiceMeeter)")
        logger.info(f"  Input device : {self._input_device or 'mặc định hệ thống'}")
        logger.info(f"  Output device: {self._output_device or 'mặc định hệ thống'}")
        logger.info(f"  Silence cut  : {self._silence_threshold}s")
        logger.info("=" * 60)

        # --- Khởi tạo provider ---
        stt, translate, tts = build_providers(self.config)
        correction_provider = build_correction_provider(self.config)

        # Pre-load model STT và Translate trong executor để không block event loop
        loop = asyncio.get_running_loop()
        logger.info("Đang load các model AI... (lần đầu có thể mất vài phút)")
        await loop.run_in_executor(None, stt.load_model)
        await loop.run_in_executor(None, translate.load_model)
        if correction_provider is not None:
            await loop.run_in_executor(None, correction_provider.load_model)
        logger.info("Tất cả model đã sẵn sàng!")

        # --- Khởi tạo Queue ---
        mic_queue: asyncio.Queue[AudioChunk] = asyncio.Queue(maxsize=100)
        stt_queue: asyncio.Queue[Utterance] = asyncio.Queue(maxsize=20)
        translated_queue: asyncio.Queue[_TranslatedItem] = asyncio.Queue(maxsize=20)
        tts_queue: asyncio.Queue[AudioOutput] | None = (
            asyncio.Queue(maxsize=20) if self._play_audio else None
        )

        # --- Khởi tạo components ---
        capture = MicCapture(
            queue=mic_queue,
            device_name=self._input_device,
            sample_rate=self._sample_rate,
            chunk_ms=self._chunk_ms,
        )
        vad = SileroVAD(
            input_queue=mic_queue,
            output_queue=stt_queue,
            silence_threshold_sec=self._silence_threshold,
            vad_threshold=self._vad_threshold,
            max_utterance_sec=self._max_utterance_sec,
            min_utterance_sec=self._min_utterance_sec,
        )
        player = AudioPlayer(device_name=self._output_device) if self._play_audio else None

        # --- Bắt đầu stream mic ---
        await capture.start()

        # --- Chạy các task song song ---
        tasks = [
            asyncio.create_task(vad.run(), name="vad"),
            asyncio.create_task(
                _stt_translate_task(
                    stt_queue, translated_queue, stt, translate,
                    self._source_lang, self._target_lang,
                    self._correction_enabled, self._correction_history_size,
                    self._dedupe_enabled,
                    self._dedupe_similarity_threshold,
                    self._dedupe_window_sec,
                    self._hold_next_utterance_sec,
                    self._min_translate_utterance_sec,
                    self._short_related_repeat_max_sec,
                    correction_provider,
                    self._correction_vocabulary_hints,
                    "A",
                    self._subtitle_queue,
                    self._tts_enabled,
                    self._log_latency,
                ),
                name="stt-translate",
            ),
        ]
        if self._tts_enabled:
            tasks.append(
                asyncio.create_task(
                _tts_synth_task(
                    translated_queue, tts_queue, tts,
                    self._target_lang, self._log_latency,
                    "A",
                ),
                name="tts-synth",
                )
            )
        if self._play_audio:
            tasks.append(
                asyncio.create_task(
                _playback_task(
                    tts_queue, player, "A"
                ),
                name="pipeline-a-playback",
                )
            )

        logger.info("Pipeline A đang chạy. Nhấn Ctrl+C để dừng.\n")

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Lỗi pipeline: {e}", exc_info=True)
        finally:
            # Dừng tất cả task
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await capture.stop()
            logger.info("Pipeline A đã dừng hoàn toàn")

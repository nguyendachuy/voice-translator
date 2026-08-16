"""Benchmark fixture-driven cho tranh chap tai nguyen Pipeline A va B.

Khong dung mic, Teams, loopback, hoac thiet bi output. Script van chay cac
buoc VAD -> STT -> Correction -> Translate -> TTS cung provider that de so
sanh latency khi chay rieng va asyncio.gather dong thoi.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def setup_faster_whisper_cuda_dll_path() -> None:
    """Dat DLL CUDA vao PATH cho CTranslate2 truoc khi load faster-whisper."""
    if sys.platform != "win32":
        return
    import nvidia.cublas
    import nvidia.cuda_runtime
    import nvidia.cudnn
    import nvidia.nvjitlink

    for package in (
        nvidia.cublas,
        nvidia.cudnn,
        nvidia.cuda_runtime,
        nvidia.nvjitlink,
    ):
        dll_dir = os.path.join(list(package.__path__)[0], "bin")
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")


setup_faster_whisper_cuda_dll_path()

from src.config.loader import AppConfig, load_config
from src.correction.base import BaseCorrectionProvider
from src.pipeline.pipeline_a import build_correction_provider, build_providers
from src.stt.base import BaseSTTProvider
from src.translate.base import BaseTranslateProvider
from src.tts.base import BaseTTSProvider
from src.vad.silero_vad import SileroVAD, Utterance
from tests.self_test import load_audio_16k_mono

logger = logging.getLogger(__name__)
STAGES = ("vad", "stt", "correction", "translate", "tts", "end_to_end")
ALERT_PERCENT = 50.0


@dataclass(frozen=True)
class Direction:
    name: str
    source_lang: str
    target_lang: str
    vocabulary_hints_key: str


@dataclass
class DirectionStack:
    direction: Direction
    stt: BaseSTTProvider
    translate: BaseTranslateProvider
    tts: BaseTTSProvider
    correction: BaseCorrectionProvider | None
    vad: SileroVAD
    correction_enabled: bool
    vocabulary_hints: tuple[str, ...]
    chunk_samples: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Do latency Pipeline A/B don le va dong thoi bang WAV fixtures."
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument(
        "--vi-fixture",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "sample_vi_02.wav",
    )
    parser.add_argument(
        "--en-fixture",
        type=Path,
        default=PROJECT_ROOT / "tests" / "fixtures" / "sample_en_02.wav",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    return parser.parse_args()


def _build_stack(config: AppConfig, direction: Direction) -> DirectionStack:
    stt, translate, tts = build_providers(config)
    correction_cfg = config.get("correction") or {}
    raw_hints = correction_cfg.get(direction.vocabulary_hints_key, [])
    if not isinstance(raw_hints, list):
        raise ValueError(f"correction.{direction.vocabulary_hints_key} phải là danh sách.")
    audio_cfg = config.get("audio") or {}
    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    if sample_rate != 16000:
        raise ValueError("Benchmark VAD yêu cầu audio.sample_rate = 16000.")
    chunk_samples = int(sample_rate * int(audio_cfg.get("chunk_ms", 30)) / 1000)
    if chunk_samples < 1:
        raise ValueError("audio.chunk_ms phải lớn hơn 0.")
    correction = build_correction_provider(config)
    correction_enabled = bool(correction_cfg.get("enabled", False))
    if correction_enabled and correction is None:
        raise ValueError("Correction bật nhưng không thể tạo provider.")
    return DirectionStack(
        direction=direction,
        stt=stt,
        translate=translate,
        tts=tts,
        correction=correction,
        vad=SileroVAD(
            input_queue=asyncio.Queue(),
            output_queue=asyncio.Queue(),
            silence_threshold_sec=(config.get("vad") or {}).get(
                "silence_threshold_sec", 0.8
            ),
            vad_threshold=(config.get("vad") or {}).get("vad_threshold", 0.5),
            max_utterance_sec=(config.get("vad") or {}).get("max_utterance_sec", 10.0),
            min_utterance_sec=(config.get("vad") or {}).get("min_utterance_sec", 0.35),
        ),
        correction_enabled=correction_enabled,
        vocabulary_hints=tuple(
            hint for hint in raw_hints if isinstance(hint, str) and hint.strip()
        ),
        chunk_samples=chunk_samples,
    )


def _load_stack(stack: DirectionStack) -> None:
    stack.stt.load_model()
    stack.translate.load_model()
    stack.vad.load_model()
    if stack.correction is not None:
        stack.correction.load_model()


def _run_vad_on_fixture(
    vad: SileroVAD, audio: np.ndarray, chunk_samples: int
) -> Utterance:
    """Feed WAV theo chunk audio cấu hình vào đúng VAD, rồi flush như khi dừng."""
    vad._buffer = []
    vad._leftover = np.array([], dtype=np.float32)
    vad._silence_start = None
    start = time.monotonic()
    utterances: list[Utterance] = []
    for offset in range(0, len(audio), chunk_samples):
        timestamp = start + offset / 16000
        utterances.extend(vad._process_samples(audio[offset : offset + chunk_samples], timestamp))
    remaining = vad._accept_utterance(
        vad._flush_buffer(start + len(audio) / 16000)
    )
    if remaining is not None:
        utterances.append(remaining)
    if not utterances:
        raise RuntimeError("VAD không phát hiện utterance trong fixture benchmark.")
    if len(utterances) != 1:
        raise RuntimeError(
            "Fixture benchmark phải tạo đúng một utterance để latency end-to-end "
            f"có ý nghĩa, nhưng VAD đã tạo {len(utterances)} utterance."
        )
    return utterances[0]


async def _run_once(stack: DirectionStack, audio: np.ndarray) -> dict[str, float]:
    """Chay mot fixture qua VAD, STT, Correction, Translate, va TTS that."""
    loop = asyncio.get_running_loop()
    timings: dict[str, float] = {}
    total_start = time.monotonic()

    started = time.monotonic()
    utterance = await loop.run_in_executor(
        None, _run_vad_on_fixture, stack.vad, audio, stack.chunk_samples
    )
    timings["vad"] = time.monotonic() - started

    started = time.monotonic()
    stt_result = await loop.run_in_executor(
        None, stack.stt.transcribe, utterance.audio, stack.direction.source_lang
    )
    timings["stt"] = time.monotonic() - started
    text = stt_result.text.strip()
    if not text:
        raise RuntimeError(f"{stack.direction.name}: STT trả transcript rỗng.")

    started = time.monotonic()
    if stack.correction_enabled:
        if stack.correction is None:
            raise RuntimeError("Correction bật nhưng provider không sẵn sàng.")
        correction_result = await loop.run_in_executor(
            None, stack.correction.correct, text, (), stack.vocabulary_hints
        )
        text = correction_result.corrected_text
    timings["correction"] = time.monotonic() - started

    started = time.monotonic()
    translate_result = await loop.run_in_executor(
        None,
        stack.translate.translate,
        text,
        stack.direction.source_lang,
        stack.direction.target_lang,
    )
    timings["translate"] = time.monotonic() - started

    started = time.monotonic()
    await stack.tts.synthesize(translate_result.text, stack.direction.target_lang)
    timings["tts"] = time.monotonic() - started
    timings["end_to_end"] = time.monotonic() - total_start
    return timings


async def _measure_isolated(
    stack: DirectionStack, audio: np.ndarray, iterations: int
) -> list[dict[str, float]]:
    return [await _run_once(stack, audio) for _ in range(iterations)]


async def _measure_concurrent(
    vi_stack: DirectionStack,
    vi_audio: np.ndarray,
    en_stack: DirectionStack,
    en_audio: np.ndarray,
    iterations: int,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    vi_results: list[dict[str, float]] = []
    en_results: list[dict[str, float]] = []
    for _ in range(iterations):
        vi_result, en_result = await asyncio.gather(
            _run_once(vi_stack, vi_audio),
            _run_once(en_stack, en_audio),
        )
        vi_results.append(vi_result)
        en_results.append(en_result)
    return vi_results, en_results


def _mean(results: list[dict[str, float]], stage: str) -> float:
    return statistics.mean(result[stage] for result in results)


def _print_comparison(
    name: str, baseline: list[dict[str, float]], concurrent: list[dict[str, float]]
) -> list[tuple[str, float]]:
    print(f"\n{name}")
    print(f"{'Bước':14} {'Riêng lẻ(s)':>13} {'Đồng thời(s)':>14} {'Tăng':>10}")
    print("-" * 54)
    alerts: list[tuple[str, float]] = []
    for stage in STAGES:
        isolated = _mean(baseline, stage)
        shared = _mean(concurrent, stage)
        increase = ((shared - isolated) / isolated * 100) if isolated else 0.0
        print(f"{stage:14} {isolated:13.3f} {shared:14.3f} {increase:9.1f}%")
        if increase > ALERT_PERCENT:
            alerts.append((stage, increase))
    return alerts


async def run_benchmark(arguments: argparse.Namespace) -> int:
    if arguments.iterations < 1:
        raise ValueError("--iterations phải >= 1.")
    for fixture in (arguments.vi_fixture, arguments.en_fixture):
        if not fixture.is_file():
            raise FileNotFoundError(f"Không tìm thấy fixture: {fixture}")

    config = load_config(arguments.config)
    vi_direction = Direction("Pipeline A (VI->EN)", "vi", "en", "vocabulary_hints")
    en_direction = Direction("Pipeline B (EN->VI)", "en", "vi", "vocabulary_hints_en")
    vi_stack = _build_stack(config, vi_direction)
    en_stack = _build_stack(config, en_direction)
    vi_audio = load_audio_16k_mono(arguments.vi_fixture)
    en_audio = load_audio_16k_mono(arguments.en_fixture)

    logger.info("Đang load hai stack model độc lập cho benchmark...")
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(None, _load_stack, vi_stack)
    await loop.run_in_executor(None, _load_stack, en_stack)

    print(f"Benchmark {arguments.iterations} lượt | VI={arguments.vi_fixture.name} | "
          f"EN={arguments.en_fixture.name}")
    print("Warm-up mỗi chiều một lượt (không tính vào báo cáo)...")
    await _run_once(vi_stack, vi_audio)
    await _run_once(en_stack, en_audio)
    print("Đo baseline từng chiều riêng lẻ...")
    vi_baseline = await _measure_isolated(vi_stack, vi_audio, arguments.iterations)
    en_baseline = await _measure_isolated(en_stack, en_audio, arguments.iterations)
    print("Đo hai chiều đồng thời bằng asyncio.gather...")
    vi_concurrent, en_concurrent = await _measure_concurrent(
        vi_stack, vi_audio, en_stack, en_audio, arguments.iterations
    )

    print("\n" + "=" * 54)
    print("BÁO CÁO TRANH CHẤP TÀI NGUYÊN")
    vi_alerts = _print_comparison(vi_direction.name, vi_baseline, vi_concurrent)
    en_alerts = _print_comparison(en_direction.name, en_baseline, en_concurrent)
    alerts = vi_alerts + en_alerts
    print("\nNgưỡng cảnh báo: tăng >50% ở cùng bước.")
    if alerts:
        alert_text = ", ".join(f"{stage} ({increase:.1f}%)" for stage, increase in alerts)
        print(
            "KHUYẾN NGHỊ: Phát hiện tăng latency đáng lo ngại ở "
            f"{alert_text}. Cân nhắc asyncio.Semaphore dùng chung cho STT, "
            "Correction và Translate; để TTS free-run."
        )
    else:
        print("Không có bước nào tăng quá 50%; chưa cần giới hạn GPU concurrency.")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    raise SystemExit(asyncio.run(run_benchmark(parse_args())))

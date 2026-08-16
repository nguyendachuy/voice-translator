"""Tự kiểm thử STT fixtures và luồng pipeline correction."""

from __future__ import annotations

import argparse
import asyncio
import io
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from jiwer import Compose, RemoveMultipleSpaces, RemovePunctuation, Strip, ToLowerCase, wer
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from src.correction.base import CorrectionResult
from src.pipeline.pipeline_a import _stt_translate_task
from src.stt.base import STTResult
from src.stt.faster_whisper_provider import FasterWhisperProvider
from src.vad.silero_vad import Utterance

NORM = Compose([ToLowerCase(), RemovePunctuation(), RemoveMultipleSpaces(), Strip()])


@dataclass
class FixtureResult:
    file_name: str
    expected: str | None
    actual: str
    wer_value: float | None
    hallucinated: bool
    latency_sec: float
    duration_sec: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Self-test STT bằng audio fixtures")
    parser.add_argument(
        "--fixtures-dir", type=Path, default=PROJECT_ROOT / "tests" / "fixtures"
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--wer-threshold", type=float, default=0.15)
    return parser.parse_args()


def load_audio_16k_mono(path: Path) -> np.ndarray:
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != 16000:
        gcd_sample_rate = np.gcd(sample_rate, 16000)
        audio = resample_poly(
            audio, 16000 // gcd_sample_rate, sample_rate // gcd_sample_rate
        ).astype(np.float32)
    return audio.astype(np.float32, copy=False)


def build_stt_provider(config_path: Path) -> FasterWhisperProvider:
    from src.config.loader import load_config

    config = load_config(config_path)
    stt_cfg = config.get("stt", "faster_whisper") or {}
    return FasterWhisperProvider(
        model_size=stt_cfg.get("model_size", "medium"),
        device=stt_cfg.get("device", "cuda"),
        compute_type=stt_cfg.get("compute_type", "float16"),
        language=stt_cfg.get("language", "vi"),
        beam_size=stt_cfg.get("beam_size", 5),
        vad_filter=stt_cfg.get("vad_filter", True),
    )


def run_pipeline_correction_flow_check() -> tuple[bool, str]:
    """Xác nhận Pipeline A truyền history vào provider và ghi nhận fallback."""

    class FakeSTT:
        def __init__(self) -> None:
            self.calls = 0

        def transcribe(self, _audio, _language):
            self.calls += 1
            return STTResult(
                text=("Câu đầu tiên." if self.calls == 1 else "Câu thứ hai."),
                language="vi",
                duration_sec=1.0,
                latency_sec=0.0,
            )

    class FakeTranslate:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def translate(self, text, _source_language, _target_language):
            self.calls.append(text)
            return type("Result", (), {"text": text})()

    class FakeCorrection:
        def __init__(self) -> None:
            self.contexts: list[tuple[str, ...]] = []

        def correct(self, raw_text, context_utterances, vocabulary_hints=()):
            self.contexts.append(tuple(context_utterances))
            return CorrectionResult(
                corrected_text=raw_text,
                was_changed=False,
                fallback_used=len(self.contexts) == 2,
                raw_model_output=raw_text,
            )

    async def run() -> tuple[FakeTranslate, FakeCorrection, list[object]]:
        stt_queue: asyncio.Queue[Utterance] = asyncio.Queue()
        translated_queue: asyncio.Queue = asyncio.Queue()
        stt = FakeSTT()
        translate = FakeTranslate()
        correction = FakeCorrection()
        task = asyncio.create_task(
            _stt_translate_task(
                stt_queue,
                translated_queue,
                stt,
                translate,
                "vi",
                "en",
                correction_enabled=True,
                correction_provider=correction,
                min_translate_utterance_sec=0.7,
            )
        )
        now = time.monotonic()
        utterance = Utterance(np.zeros(16000, dtype=np.float32), now, now + 1.0)
        await stt_queue.put(utterance)
        await stt_queue.put(utterance)
        for _ in range(100):
            if len(translate.calls) == 2:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        items = [translated_queue.get_nowait() for _ in range(translated_queue.qsize())]
        return translate, correction, items

    translate, correction, items = asyncio.run(run())
    if (
        translate.calls != ["Câu đầu tiên.", "Câu thứ hai."]
        or correction.contexts != [(), ("Câu đầu tiên.",)]
        or len(items) != 2
        or not items[-1].correction_fallback_used
        or items[-1].correction_fallback_count != 1
    ):
        return False, "FAIL: Pipeline không truyền context hoặc telemetry correction sai"
    return True, "OK: Pipeline truyền context và ghi fallback correction"


def run_self_test(fixtures_dir: Path, config_path: Path, wer_threshold: float) -> int:
    ground_truth_path = fixtures_dir / "ground_truth.yaml"
    with ground_truth_path.open(encoding="utf-8") as ground_truth_file:
        ground_truth = yaml.safe_load(ground_truth_file) or {}

    provider = build_stt_provider(config_path)
    provider.load_model()
    results: list[FixtureResult] = []
    for file_name, item in ground_truth.items():
        audio = load_audio_16k_mono(fixtures_dir / file_name)
        result = provider.transcribe(audio, language=item.get("source_lang", "vi"))
        actual = result.text.strip()
        expected = item.get("text")
        results.append(
            FixtureResult(
                file_name=file_name,
                expected=expected,
                actual=actual,
                wer_value=None if expected is None else wer(NORM(expected), NORM(actual)),
                hallucinated=expected is None and bool(actual),
                latency_sec=result.latency_sec,
                duration_sec=result.duration_sec,
            )
        )

    print(
        f"{'File':24} {'Lang':4} {'Dur(s)':>7} {'STT(s)':>7} {'WER':>7}  "
        "Expected / Actual"
    )
    wer_by_language: dict[str, list[float]] = {}
    hallucinations = 0
    for item in results:
        if item.wer_value is not None:
            source_lang = str(ground_truth[item.file_name].get("source_lang", "vi"))
            wer_by_language.setdefault(source_lang, []).append(item.wer_value)
        hallucinations += int(item.hallucinated)
        wer_value = "-" if item.wer_value is None else f"{item.wer_value:.3f}"
        print(
            f"{item.file_name:24} {str(ground_truth[item.file_name].get('source_lang', 'vi')):4} "
            f"{item.duration_sec:7.2f} {item.latency_sec:7.2f} "
            f"{wer_value:>7}  E: {item.expected} | A: {item.actual}"
        )

    correction_ok, correction_message = run_pipeline_correction_flow_check()
    average_wer = (
        sum(value for values in wer_by_language.values() for value in values)
        / sum(len(values) for values in wer_by_language.values())
        if wer_by_language
        else 0.0
    )
    for source_lang, wer_values in sorted(wer_by_language.items()):
        direction = "VI->EN (STT)" if source_lang == "vi" else "EN->VI (STT)"
        print(
            f"WER {direction}: {sum(wer_values) / len(wer_values):.3f} "
            f"({len(wer_values)} fixtures)"
        )
    print(f"WER trung bình: {average_wer:.3f} (ngưỡng <= {wer_threshold:.3f})")
    print(f"Số case hallucination: {hallucinations}")
    print(correction_message)
    return int(
        average_wer > wer_threshold or hallucinations != 0 or not correction_ok
    )


if __name__ == "__main__":
    arguments = parse_args()
    raise SystemExit(
        run_self_test(arguments.fixtures_dir, arguments.config, arguments.wer_threshold)
    )

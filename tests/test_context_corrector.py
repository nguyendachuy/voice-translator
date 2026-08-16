from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from src.correction.local_llm_provider import LocalLLMCorrectionProvider

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_PATH = PROJECT_ROOT / "tests" / "context_correction_scenarios.yaml"


def _load_scenarios() -> list[dict[str, object]]:
    with SCENARIOS_PATH.open(encoding="utf-8") as scenario_file:
        data = yaml.safe_load(scenario_file) or {}
    return data["scenarios"]


@pytest.fixture(scope="module")
def local_provider() -> LocalLLMCorrectionProvider:
    model_path = os.environ.get(
        "CORRECTION_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    )
    if not Path(model_path).is_file():
        pytest.skip(
            "Cần model GGUF để chạy scenario provider thật. "
            "Đặt CORRECTION_MODEL_PATH tới Qwen2.5-1.5B-Instruct GGUF."
        )
    provider = LocalLLMCorrectionProvider(model_path=model_path, n_gpu_layers=-1)
    provider.load_model()
    return provider


@pytest.mark.parametrize("scenario", _load_scenarios(), ids=lambda item: str(item["name"]))
def test_local_llm_corrector_scenarios(
    scenario: dict[str, object], local_provider: LocalLLMCorrectionProvider
) -> None:
    """Chạy provider local thật; chỉ kiểm tra từ khóa để không khóa cách diễn đạt."""
    result = local_provider.correct(
        str(scenario["raw_text"]),
        [str(item) for item in scenario["context_utterances"]],
        [str(item) for item in scenario.get("vocabulary_hints", [])],
    )

    if not scenario.get("expected_unchanged", False):
        assert not result.fallback_used, result.raw_model_output
    corrected = result.corrected_text.casefold()
    for keyword in scenario.get("expected_keywords_all_of", []):
        assert str(keyword).casefold() in corrected
    any_of = scenario.get("expected_keywords_any_of", [])
    if any_of:
        assert any(str(keyword).casefold() in corrected for keyword in any_of)
    min_word_count_ratio = scenario.get("min_word_count_ratio")
    if min_word_count_ratio is not None:
        raw_word_count = len(str(scenario["raw_text"]).split())
        corrected_word_count = len(result.corrected_text.split())
        assert corrected_word_count >= raw_word_count * float(min_word_count_ratio)
    if scenario.get("expected_unchanged", False):
        assert result.corrected_text == str(scenario["raw_text"])

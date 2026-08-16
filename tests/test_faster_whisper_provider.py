"""Regression tests cho khởi tạo faster-whisper."""

from __future__ import annotations

import concurrent.futures
import sys
import threading
import time
import types

from src.stt.faster_whisper_provider import FasterWhisperProvider


def test_concurrent_model_initialization_is_serialized(monkeypatch) -> None:
    """Hai pipeline không được gọi snapshot/model initialization cùng lúc."""
    active_loads = 0
    maximum_active_loads = 0
    state_lock = threading.Lock()

    class FakeWhisperModel:
        def __init__(self, *_args, **_kwargs) -> None:
            nonlocal active_loads, maximum_active_loads
            with state_lock:
                active_loads += 1
                maximum_active_loads = max(maximum_active_loads, active_loads)
            time.sleep(0.05)
            with state_lock:
                active_loads -= 1

    fake_module = types.ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)

    providers = [FasterWhisperProvider(device="cpu", compute_type="int8") for _ in range(2)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(lambda provider: provider.load_model(), providers))

    assert maximum_active_loads == 1
    assert all(provider._model is not None for provider in providers)

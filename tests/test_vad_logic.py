"""Regression tests cho khởi tạo và logic Silero VAD."""

from __future__ import annotations

import asyncio

from src.vad import silero_vad


def test_vad_load_uses_cached_explicit_ref_without_github_validation(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeModel:
        def eval(self) -> "FakeModel":
            return self

    def fake_load(**kwargs: object) -> tuple[FakeModel, object]:
        calls.update(kwargs)
        return FakeModel(), object()

    monkeypatch.setattr(silero_vad.torch.hub, "load", fake_load)
    vad = silero_vad.SileroVAD(asyncio.Queue(), asyncio.Queue())

    vad.load_model()

    assert calls["repo_or_dir"] == "snakers4/silero-vad:master"
    assert calls["skip_validation"] is True
    assert vad._model is not None

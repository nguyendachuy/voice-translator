"""Regression tests cho khởi tạo NLLB."""

from __future__ import annotations

import sys
import types

from src.translate.nllb_provider import NLLBProvider


def test_nllb_load_materializes_weights_before_moving_to_device(monkeypatch) -> None:
    """NLLB không được trả về meta tensors trước khi gọi Module.to()."""
    model_load_kwargs: dict[str, object] = {}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, _model_name: str) -> "FakeTokenizer":
            return cls()

    class FakeModel:
        def __init__(self) -> None:
            self.device = None
            self.is_evaluating = False

        def to(self, device: str) -> "FakeModel":
            self.device = device
            return self

        def eval(self) -> "FakeModel":
            self.is_evaluating = True
            return self

    fake_model = FakeModel()

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, _model_name: str, **kwargs: object) -> FakeModel:
            model_load_kwargs.update(kwargs)
            return fake_model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoModelForSeq2SeqLM=FakeAutoModel,
            AutoTokenizer=FakeTokenizer,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(float16="float16", float32="float32"),
    )

    provider = NLLBProvider(device="cuda")
    provider.load_model()

    assert model_load_kwargs["low_cpu_mem_usage"] is False
    assert fake_model.device == "cuda"
    assert fake_model.is_evaluating

"""
translate/nllb_provider.py — Translation provider dùng NLLB-200 (free, local)

NLLB-200 distilled-600M hỗ trợ tốt cặp VI-EN, chạy trên GPU với VRAM thấp.

Mã ngôn ngữ FLORES-200 (dùng cho NLLB):
  Tiếng Việt: "vie_Latn"
  Tiếng Anh:  "eng_Latn"
"""

import logging
import threading
import time

from src.config.language_codes import to_nllb_code
from src.translate.base import BaseTranslateProvider, TranslateResult

logger = logging.getLogger(__name__)
_MODEL_INITIALIZATION_LOCK = threading.Lock()


class NLLBProvider(BaseTranslateProvider):
    """
    Translation provider dùng facebook/nllb-200-distilled-600M chạy local.

    Cách dùng:
        provider = NLLBProvider(device="cuda")
        result = provider.translate("Xin chào", "vie_Latn", "eng_Latn")
    """

    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        device: str = "cuda",
        max_new_tokens: int = 256,
        num_beams: int = 2,
        repetition_penalty: float = 1.1,
    ):
        """
        Args:
            model_name: Tên model trên Hugging Face Hub
            device: "cuda" hoặc "cpu"
            max_new_tokens: Số token tối đa sinh ra (giới hạn độ dài bản dịch)
        """
        self._model_name = model_name
        self._device = device
        self._max_new_tokens = max_new_tokens
        self._num_beams = max(1, int(num_beams))
        self._repetition_penalty = repetition_penalty
        self._model = None
        self._tokenizer = None

    def load_model(self) -> None:
        """Load tokenizer và model (gọi 1 lần khi khởi động)."""
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        import torch

        logger.info(f"Đang load NLLB model '{self._model_name}' trên {self._device}...")
        t0 = time.monotonic()

        # Accelerate may otherwise load parameters as meta tensors. A meta tensor
        # cannot be moved by Module.to(), and concurrent Pipeline A/B startup makes
        # that path more likely. This lock only covers one-time model initialization.
        with _MODEL_INITIALIZATION_LOCK:
            if self._model is not None and self._tokenizer is not None:
                return
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self._model_name,
                torch_dtype=torch.float16 if self._device == "cuda" else torch.float32,
                low_cpu_mem_usage=False,
            )
            self._model.to(self._device)
            self._model.eval()

        elapsed = time.monotonic() - t0
        logger.info(f"NLLB model sẵn sàng (load mất {elapsed:.1f}s)")

    @property
    def name(self) -> str:
        return f"nllb-{self._model_name.split('/')[-1]}"

    def translate(
        self, text: str, source_lang: str, target_lang: str
    ) -> TranslateResult:
        """
        Dịch văn bản. Load model tự động nếu chưa load.

        Args:
            text: Văn bản cần dịch
            source_lang: Mã FLORES-200, ví dụ "vie_Latn"
            target_lang: Mã FLORES-200, ví dụ "eng_Latn"

        Returns:
            TranslateResult với văn bản đã dịch
        """
        if not text.strip():
            return TranslateResult(
                text="", source_lang=source_lang,
                target_lang=target_lang, latency_sec=0.0
            )

        if self._model is None:
            self.load_model()

        import torch

        t0 = time.monotonic()

        source_lang_code = to_nllb_code(source_lang)
        target_lang_code = to_nllb_code(target_lang)
        self._tokenizer.src_lang = source_lang_code

        # Tokenize với ngôn ngữ nguồn
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self._device)

        # Lấy token ID của ngôn ngữ đích để làm forced_bos_token_id
        target_lang_id = self._tokenizer.convert_tokens_to_ids(target_lang_code)

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                forced_bos_token_id=target_lang_id,
                max_new_tokens=self._max_new_tokens,
                num_beams=self._num_beams,
                repetition_penalty=self._repetition_penalty,
                do_sample=False,
            )

        translated = self._tokenizer.decode(output_ids[0], skip_special_tokens=True)
        latency = time.monotonic() - t0

        logger.debug(
            f"[Translate] '{text[:40]}' → '{translated[:40]}' | "
            f"{source_lang_code}→{target_lang_code} | latency={latency:.3f}s"
        )

        return TranslateResult(
            text=translated,
            source_lang=source_lang_code,
            target_lang=target_lang_code,
            latency_sec=latency,
        )

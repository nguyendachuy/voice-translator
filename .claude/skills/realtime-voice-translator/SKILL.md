---
name: realtime-voice-translator
description: Sử dụng skill này bất cứ khi nào làm việc với các phần audio capture, VAD, STT (speech-to-text), context-aware correction sau STT, dịch văn bản, TTS (text-to-speech), audio routing/virtual cable, cài đặt môi trường CUDA/PyTorch/CTranslate2, hoặc viết/chạy test tự động trong dự án Real-time Voice Translator VI-EN. Kích hoạt skill này trước khi viết hoặc sửa bất kỳ code nào trong các thư mục src/audio, src/vad, src/stt, src/translate, src/tts, src/pipeline, src/correction, tests/, hoặc trước khi hướng dẫn cài đặt package liên quan tới torch/cuda/nvidia.
---

# Realtime Voice Translator — Kiến thức chuyên sâu

## Nguyên tắc bắt buộc

1. **Độ trễ là ưu tiên số 1.** Trước khi thêm bất kỳ bước xử lý nào vào pipeline, tự hỏi: bước này có làm tăng độ trễ cảm nhận (perceived latency) không?
2. **Không bao giờ thiết kế theo kiểu blocking/tuần tự chờ toàn bộ.** Luôn dùng queue + async/thread để các bước VAD → STT → Dịch → TTS chạy gối đầu nhau.
3. **Provider abstraction là bắt buộc** — không viết thẳng logic gọi faster-whisper hay OpenAI API trực tiếp vào pipeline.
4. **Không được xác nhận "đã sửa xong/đã cải thiện" chỉ dựa vào 1 lần chạy thử thủ công** đối với các thay đổi ảnh hưởng độ chính xác (STT/Translate/VAD) — luôn chạy `tests/self_test.py` để có bằng chứng đo được (xem mục "Chiến lược tự kiểm thử" bên dưới).

## Cài PyTorch với CUDA — luôn kiểm tra trước

TUYỆT ĐỐI không dùng `pip install torch` trần — trên Windows sẽ ra bản CPU-only, gây lỗi `Torch not compiled with CUDA enabled`. Luôn cài qua:
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```
(hoặc bản CUDA khác khớp với `nvidia-smi` của máy). Không liệt kê `torch` như dòng thường trong `requirements.txt` — tách thành bước cài thủ công riêng, có comment giải thích.

## Setup CUDA runtime cho CTranslate2/faster-whisper — KHÁC HOÀN TOÀN với PyTorch

faster-whisper dùng CTranslate2, không dùng chung CUDA runtime với PyTorch. Dù PyTorch đã chạy CUDA OK, faster-whisper vẫn có thể lỗi `Library cublas64_12.dll is not found`.

**Fix đúng — đặt ở đầu `main.py`, TRƯỚC mọi import khác:**
```python
import os, sys

if sys.platform == "win32":
    import nvidia.cublas, nvidia.cudnn, nvidia.cuda_runtime, nvidia.nvjitlink

    dll_dirs = [
        os.path.join(list(nvidia.cublas.__path__)[0], "bin"),
        os.path.join(list(nvidia.cudnn.__path__)[0], "bin"),
        os.path.join(list(nvidia.cuda_runtime.__path__)[0], "bin"),
        os.path.join(list(nvidia.nvjitlink.__path__)[0], "bin"),
    ]
    for dll_dir in dll_dirs:
        if os.path.isdir(dll_dir):
            os.add_dll_directory(dll_dir)  # giúp Python/ctypes tìm DLL
            # CTranslate2 (.pyd biên dịch sẵn) dùng LoadLibrary kiểu cũ,
            # chỉ quét theo PATH — os.add_dll_directory KHÔNG đủ, phải thêm cả PATH:
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
```
Cài đủ 4 package: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-nvjitlink-cu12` (thiếu `nvidia-nvjitlink-cu12` là nguyên nhân phổ biến khiến vẫn lỗi dù đã cài cublas/cudnn).

**Cạm bẫy `__file__` vs `__path__`:** các package `nvidia-*-cu12` là namespace package (không `__init__.py`) → `module.__file__` luôn `None`. Phải dùng `list(module.__path__)[0]`.

**Khi vẫn lỗi sau khi làm đúng các bước trên:** viết script chẩn đoán độc lập dùng `ctypes.WinDLL("cublas64_12.dll")` để test load trực tiếp + liệt kê nội dung thư mục `bin/` của từng package — cô lập vấn đề nhanh hơn nhiều so với chạy lại toàn bộ pipeline mỗi lần debug.

## Mapping mã ngôn ngữ giữa các provider

KHÔNG BAO GIỜ share 1 biến mã ngôn ngữ thô cho nhiều provider. Mỗi provider dùng chuẩn khác nhau:
- faster-whisper (Whisper): ISO 639-1 — `vi`, `en`
- NLLB-200: FLORES-200 — `vie_Latn`, `eng_Latn`

Luôn qua lớp mapping trung gian (`src/config/language_codes.py`), `config.yaml` chỉ khai báo `vi`/`en` ở dạng ngắn gọn.

## Chất lượng audio đầu vào

**Mic Bluetooth (AirPods và tương tự) làm input gây lỗi STT nghiêm trọng**, đặc biệt với tiếng Việt (nhạy cảm dấu/thanh điệu) — do Windows chuyển sang HFP/Headset Profile, nén âm thanh mic xuống narrowband dù vẫn báo sample rate cao. Đây là nguyên nhân rất dễ bị nhầm thành "lỗi model AI" trong khi thực chất là phần cứng. `audio/capture.py` phải cảnh báo khi phát hiện tên thiết bị chứa `airpods`/`headset`/`hands-free`/`hfp`. Luôn loại trừ nguyên nhân này trước khi đổ lỗi cho model/tham số STT.

## Lựa chọn model & tham số STT

- STT: `faster-whisper`, size **`medium`** (không dùng `small` — độ chính xác tiếng Việt không đủ tốt), `device="cuda"`, `compute_type="float16"`, **`beam_size=5`** (mặc định greedy `beam_size=1` kém chính xác hơn hẳn), **`vad_filter=True`** (lớp VAD nội bộ của chính faster-whisper, lọc thêm nhiễu bên trong utterance).
- Dịch: NLLB-200 distilled-600M GPU, hoặc Argos Translate.
- TTS: Piper (ưu tiên) → fallback `edge-tts`.
- VAD ngoài (Silero): ngưỡng im lặng 0.6–1.0s để cắt cụm, **PHẢI có `min_utterance_sec` (mặc định 0.35s)** lọc bỏ utterance quá ngắn TRƯỚC khi đưa vào STT — áp dụng tại 1 điểm trung tâm (helper function) dùng chung cho mọi nơi utterance được tạo (cắt do im lặng, cắt buộc do quá dài, flush khi tắt app).

## Chống hallucination (Whisper "bịa" câu không liên quan)

Utterance quá ngắn (nhiễu nền/hơi thở/tiếng click, không phải giọng nói thật) dễ khiến Whisper bịa ra câu quen thuộc từ dữ liệu huấn luyện (ví dụ các câu kiểu quảng cáo kênh YouTube) thay vì trả về rỗng. Dấu hiệu nhận biết: cùng 1 câu lặp lại nhiều lần bất thường ở các utterance rất ngắn (dưới ~0.2s), hoặc bản dịch hoàn toàn không liên quan tới ngữ cảnh. Khắc phục bằng `min_utterance_sec` (xem trên) + `vad_filter=True`.

## Chiến lược tự kiểm thử — BẮT BUỘC, không phụ thuộc người dùng nói vào mic

Agent không thể tự nói vào mic để test mỗi lần sửa code. Phải có:
- `tests/fixtures/*.wav` (tạo bằng chính TTS engine, biết trước nội dung) + `silence_noise.wav` để test chống hallucination
- `tests/fixtures/ground_truth.yaml`: text gốc từng file
- `tests/self_test.py`: chạy STT qua từng fixture, tính WER (`jiwer`), in báo cáo, phát hiện hallucination trên file silence
- `tests/test_vad_logic.py` (pytest): test logic VAD bằng audio giả lập (numpy), không cần file thật

Sau MỌI thay đổi liên quan STT/VAD/Translate, chạy `python tests/self_test.py` trước khi báo cáo đã cải thiện. Test qua mic thật của user chỉ dùng để xác minh khâu audio I/O/routing/độ trễ cảm nhận thực tế, không dùng để đánh giá độ chính xác một cách hệ thống.

## Audio routing trên Windows — lưu ý quan trọng

- App KHÔNG được tự ý cài driver audio ảo — VoiceMeeter là công cụ user tự cài thủ công. Code chỉ liệt kê và cho user chọn đúng device qua `sounddevice.query_devices()`.
- Loopback (Pipeline B, bắt audio từ app gọi video) trên Windows cần WASAPI loopback (`pyaudiowpatch` hoặc tương đương) — API loopback chuẩn thường không đủ.
- Luôn để user xác nhận danh sách device trước khi start pipeline (tránh chọn nhầm dẫn tới audio feedback loop vô hạn).

## Context-aware ASR Correction — KHÔNG BAO GIỜ hardcode bảng sửa lỗi

Nếu STT nhận sai từ/cụm từ (tên riêng, thuật ngữ kỹ thuật) do phát âm giống nhau: **TUYỆT ĐỐI không dùng bảng thay thế chuỗi cứng** (`"X" → "Y"`, regex mapping cố định). Đây là anti-pattern — không tổng quát hóa, phình to vô hạn theo thời gian. Nếu phát hiện đang viết kiểu code này ở bất kỳ đâu, dừng lại ngay.

**Kiến trúc đúng:** thêm bước LLM nhỏ giữa STT và Translate (`src/correction/`), nhận `raw_text` + N câu ngữ cảnh gần nhất, tự suy luận cách sửa dựa vào ngữ cảnh hội thoại — xem chi tiết đầy đủ (model, prompt, provider abstraction, guard an toàn, cách test) tại `docs/PROJECT_SPEC.md` mục 12.

**Lỗi thường gặp cần tránh khi implement:** đưa cả prompt hội thoại/hướng dẫn hệ thống vào model mà không ràng buộc format output rõ ràng → model trả về prompt/meta thay vì câu đã sửa. Luôn: ép output 1 dòng, `temperature=0.0`, `max_tokens` thấp, và có guard kiểm tra output đáng ngờ (rỗng, echo prompt, độ dài lệch quá xa, nhiều dòng) để tự động fallback về câu gốc.

**Test bằng scenario, không hardcode:** đánh giá chất lượng qua `tests/context_correction_scenarios.yaml` (data-driven, kiểm tra từ khóa kỳ vọng — không so khớp chuỗi tuyệt đối), không viết test kiểu "input X phải ra đúng output Y cố định" cho từng lỗi cụ thể.

## Cạm bẫy thường gặp khác

- **Batch nhiều cụm cùng lúc để "tăng hiệu năng"**: KHÔNG làm ở phần realtime — tăng độ trễ cảm nhận dù tăng throughput tổng.
- **Sample rate không khớp** giữa mic thật, model STT (thường yêu cầu 16kHz mono), và thiết bị output — luôn resample rõ ràng, không giả định.

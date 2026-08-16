# PROJECT_SPEC.md — Đặc tả kỹ thuật chi tiết

## 1. Bài toán

Khi user gọi video (ban đầu test trên Microsoft Teams) bằng tiếng Việt, người nghe ở đầu bên kia cần nghe được tiếng Anh, và ngược lại — khi người kia nói tiếng Anh, user cần nghe được tiếng Việt. Toàn bộ quá trình phải xảy ra gần như tức thời (độ trễ thấp nhất có thể), chạy trên Windows.

## 2. Stack kỹ thuật theo từng thành phần

| Thành phần | Free (Phase 1) | Paid (Phase sau, qua API key) |
|---|---|---|
| VAD | Silero VAD (local, CPU, rất nhẹ) | — (không cần bản trả phí) |
| STT (VI & EN) | faster-whisper, model `medium` (xem mục 9), chạy CUDA (fp16) trên RTX 3060 | OpenAI Whisper API / `gpt-4o-mini-transcribe` |
| Dịch văn bản | NLLB-200 distilled-600M (chạy GPU local) hoặc Argos Translate (CPU, đơn giản hơn) | GPT-4o-mini API / Gemini API / DeepL API |
| TTS (VI & EN) | Piper (local, CPU, cực nhanh) hoặc edge-tts (miễn phí qua mạng, giọng tự nhiên hơn) | ElevenLabs API / OpenAI TTS API / Azure TTS |
| Audio I/O | `sounddevice` (PortAudio wrapper) | — |
| Routing audio ảo | VoiceMeeter (miễn phí, cần user tự cài đặt, không đi kèm trong code) | — |

### Ghi chú lựa chọn

- **faster-whisper** được chọn thay vì Whisper gốc vì nhanh hơn đáng kể (dùng CTranslate2), rất phù hợp với GPU tầm trung như RTX 3060.
- **Piper** phù hợp cho TTS tiếng Việt lẫn tiếng Anh với độ trễ cực thấp (chạy CPU, không tốn tài nguyên GPU vốn đang dùng cho STT/dịch). `edge-tts` là lựa chọn dự phòng nếu chất lượng giọng Piper chưa đạt.
- **NLLB-200** hỗ trợ tốt cặp ngôn ngữ VI-EN, chạy được trên GPU nhỏ nếu dùng bản distilled.

## 3. Provider abstraction (bắt buộc thiết kế từ đầu)

Mỗi thành phần (STT / Translate / TTS) phải có:
- Một interface/abstract base class chung (ví dụ `BaseSTTProvider`, `BaseTranslateProvider`, `BaseTTSProvider`) với method thống nhất (`transcribe()`, `translate()`, `synthesize()`).
- Từng provider cụ thể (free/paid) implement interface đó.
- Việc chọn provider nào được cấu hình qua `config.yaml`, ví dụ:

```yaml
stt:
  provider: faster_whisper   # hoặc: openai_api
  model_size: medium
  device: cuda
  beam_size: 5
  vad_filter: true

translate:
  provider: nllb             # hoặc: gpt_api, deepl_api
  device: cuda

tts:
  provider: piper             # hoặc: elevenlabs_api, azure_api

language:
  source: vi
  target: en
```

- API key cho các provider trả phí đọc từ `.env`:
```
OPENAI_API_KEY=
DEEPL_API_KEY=
ELEVENLABS_API_KEY=
AZURE_TTS_KEY=
```

**Mapping mã ngôn ngữ giữa các provider (cạm bẫy đã gặp thực tế):** `config.yaml` chỉ nên khai báo ngôn ngữ ở dạng ngắn gọn (`vi`, `en`). KHÔNG được share thẳng 1 biến mã ngôn ngữ cho nhiều provider khác nhau, vì mỗi provider dùng chuẩn mã khác nhau:
- faster-whisper (Whisper): ISO 639-1 2 ký tự — `vi`, `en`
- NLLB-200: chuẩn FLORES-200 — `vie_Latn`, `eng_Latn`

Phải có lớp mapping trung gian (ví dụ `src/config/language_codes.py` với `to_whisper_code()` / `to_nllb_code()`) để mỗi provider tự chuyển đổi từ mã chuẩn `vi`/`en` sang mã riêng của nó. Không để lộ mã đặc thù của 1 provider (như `vie_Latn`) ra ngoài `config.yaml` hay logic dùng chung.

## 4. Chiến lược giảm độ trễ (quan trọng nhất)

1. **Không chờ hết câu.** Dùng VAD để cắt theo cụm ngắn — khoảng lặng ~0.6–1.0 giây được coi là ranh giới kết thúc một cụm để xử lý, thay vì chờ cả câu dài.
2. **Pipeline bất đồng bộ theo queue**, mỗi bước (VAD → STT → Dịch → TTS) chạy trên thread/task riêng, giao tiếp qua queue, để khi cụm 2 đang STT thì cụm 1 đã có thể đang phát TTS.
3. **Đo latency thực tế trước khi đổi model size.** Xem mục 9 về đánh đổi giữa `small` và `medium`.
4. **Batch size = 1** cho các bước realtime (không gộp nhiều audio chunk để xử lý cùng lúc, sẽ tăng độ trễ cảm nhận dù tăng throughput).
5. **Đo và log latency riêng từng bước** để biết bottleneck nằm ở đâu (thường sẽ là STT hoặc TTS).
6. Cân nhắc streaming TTS (một số engine như edge-tts hỗ trợ stream audio ra ngay khi có văn bản, không cần đợi tổng hợp xong toàn bộ câu).

## 5. Audio routing trên Windows (VoiceMeeter)

Vì cần dịch 2 chiều, không đủ với 1 cặp cable ảo đơn giản (VB-CABLE mặc định) — cần VoiceMeeter (bản Banana hoặc Potato, miễn phí) để có nhiều bus ảo:

- **Hardware Input 1** = mic thật của user (Realtek/NVIDIA — cần xác định đúng thiết bị).
- **Hardware Input 2 / Virtual Input** = dùng để "nghe" audio phát ra từ Teams (loopback) — cần bật "Listen to this device" hoặc dùng WASAPI loopback trong code.
- **Virtual Output (VoiceMeeter Output)** = nơi app Python bơm audio đã dịch (giọng EN) vào, để Teams chọn làm Microphone.
- **Output vật lý (tai nghe thật)** = nơi app Python phát audio đã dịch (giọng VI) để user nghe.

Việc cài đặt VoiceMeeter là thao tác thủ công của user (không cài qua code); code chỉ cần biết tên device để chọn đúng trong `sounddevice.query_devices()`.

## 6. Cài đặt PyTorch với CUDA (BẮT BUỘC — lỗi thường gặp)

**KHÔNG BAO GIỜ chạy `pip install torch` trần** — trên Windows lệnh này mặc định cài bản **CPU-only**, sẽ gây lỗi `AssertionError: Torch not compiled with CUDA enabled` ngay khi có code gọi `.to("cuda")` (ví dụ trong `translate/nllb_provider.py`).

Kiểm tra CUDA version driver hỗ trợ bằng `nvidia-smi` (xem dòng "CUDA Version"). Vì driver tương thích ngược, cài bản `cu128` là lựa chọn ổn định nhất cho hầu hết driver hiện tại:

```powershell
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Sau khi cài, luôn xác nhận bằng:
```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```
Phải in ra `True`. Nếu `False`, kiểm tra lại driver NVIDIA đã cập nhật chưa.

Lưu ý: nếu muốn dùng đúng bản `cu130` (khớp chính xác CUDA 13.0), index `cu130` hiện có bug đóng gói (thiếu dependency `cuda-bindings` khi dùng `--index-url`) — nếu chọn bản này phải dùng `--extra-index-url` thay vì `--index-url`.

`requirements.txt` của dự án phải có comment nhắc rõ điều này ở đầu file, KHÔNG được liệt kê `torch` như một dòng thường trong requirements (vì `pip install -r requirements.txt` sẽ lại cài nhầm bản CPU) — hướng dẫn cài torch phải tách riêng thành bước thủ công trước.

## 7. Cài đặt CUDA runtime cho CTranslate2/faster-whisper (khác hoàn toàn với PyTorch — lỗi thường gặp #2)

**faster-whisper dùng CTranslate2 làm backend, KHÔNG dùng chung CUDA runtime với PyTorch.** Dù PyTorch đã chạy CUDA tốt (NLLB hoạt động), faster-whisper vẫn có thể báo lỗi `Library cublas64_12.dll is not found or cannot be loaded` vì CTranslate2 tự tìm DLL theo cơ chế riêng.

**Cách setup đúng, đặt ở đầu `main.py` (TRƯỚC mọi import khác):**

```python
import os
import sys

if sys.platform == "win32":
    import nvidia.cublas
    import nvidia.cudnn
    import nvidia.cuda_runtime
    import nvidia.nvjitlink

    dll_dirs = [
        os.path.join(list(nvidia.cublas.__path__)[0], "bin"),
        os.path.join(list(nvidia.cudnn.__path__)[0], "bin"),
        os.path.join(list(nvidia.cuda_runtime.__path__)[0], "bin"),
        os.path.join(list(nvidia.nvjitlink.__path__)[0], "bin"),
    ]
    for dll_dir in dll_dirs:
        if os.path.isdir(dll_dir):
            # os.add_dll_directory chỉ giúp Python/ctypes tìm DLL.
            # CTranslate2 (.pyd biên dịch sẵn) dùng cơ chế LoadLibrary
            # kiểu cũ của Windows, chỉ quét theo biến môi trường PATH —
            # nên BẮT BUỘC phải thêm vào PATH, không chỉ add_dll_directory.
            os.add_dll_directory(dll_dir)
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
```

Cài các package cần thiết:
```powershell
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-nvjitlink-cu12
```

**Lưu ý về `__file__` vs `__path__`:** các package `nvidia-*-cu12` là **namespace package** (không có `__init__.py`), nên `module.__file__` luôn là `None`. Phải dùng `list(module.__path__)[0]` để lấy đường dẫn thư mục, không được dùng `os.path.dirname(module.__file__)`.

**Script chẩn đoán:** nếu vẫn lỗi sau khi setup đúng như trên, viết 1 script độc lập dùng `ctypes.WinDLL("cublas64_12.dll")` để test load trực tiếp và liệt kê nội dung từng thư mục `bin/` — cách này cô lập được vấn đề nhanh hơn nhiều so với chạy thử lại toàn bộ pipeline mỗi lần.

## 8. Chất lượng audio đầu vào — yêu cầu bắt buộc

Độ chính xác STT phụ thuộc rất nhiều vào chất lượng tín hiệu mic, đặc biệt với tiếng Việt (nhạy cảm với dấu/thanh điệu). Đã xác nhận qua thực tế: dùng tai nghe Bluetooth (AirPods và tương tự) làm mic gây lỗi nhận diện nghiêm trọng.

**Nguyên nhân:** khi thiết bị Bluetooth được dùng làm INPUT (mic), Windows/driver thường chuyển sang **HFP/Headset Profile** — chế độ này nén âm thanh mic xuống chất lượng rất thấp (narrowband, méo tiếng) dù hệ thống vẫn báo sample rate cao (ví dụ 44100Hz) — con số đó không phản ánh chất lượng tín hiệu thật.

**Yêu cầu code phải làm:**
- Khi khởi động, `audio/capture.py` phải **cảnh báo rõ ràng** nếu thiết bị input được chọn có tên chứa các từ khóa gợi ý thiết bị Bluetooth headset (`airpods`, `headset`, `hands-free`, `hfp`) — in ra khuyến nghị dùng mic có dây/USB để có độ chính xác STT tốt nhất.
- Trong `README.md`/tài liệu hướng dẫn setup, ghi rõ khuyến nghị: **ưu tiên mic có dây hoặc USB**, tránh mic Bluetooth (dù dùng để nghe/output vẫn ổn, chỉ tránh dùng làm input/mic).
- Không cần tự động chặn — chỉ cảnh báo, để user tự quyết định.

## 9. Tinh chỉnh độ chính xác STT (defaults nên dùng)

Qua thực nghiệm, các default sau cho kết quả tốt hơn đáng kể so với cấu hình STT mặc định ban đầu (đặc biệt với tiếng Việt):

```yaml
stt:
  provider: faster_whisper
  model_size: medium        # 'small' cho độ chính xác tiếng Việt chưa đủ tốt; RTX 3060 đủ sức chạy medium realtime
  device: cuda
  compute_type: float16
  beam_size: 5               # mặc định greedy (beam_size=1) kém chính xác hơn hẳn
  vad_filter: true            # bật thêm lớp VAD nội bộ của chính faster-whisper, lọc thêm nhiễu bên trong utterance
```

Lưu ý đánh đổi: `medium` chậm hơn `small` — luôn đo lại latency thực tế sau khi đổi (xem mục 4), và log rõ cả 2 giá trị (latency vs độ chính xác, đo qua bộ self-test ở mục 10) để dễ quyết định.

**VAD — lọc utterance quá ngắn:** thêm tham số `min_utterance_sec` (khuyến nghị mặc định `0.35`) ở tầng Silero VAD, bỏ qua mọi utterance ngắn hơn ngưỡng này trước khi đưa vào STT. Utterance quá ngắn (< 0.1-0.2s) thường là nhiễu nền/hơi thở/tiếng click, không phải giọng nói thật, và dễ khiến Whisper "hallucinate" — bịa ra câu quen thuộc từ dữ liệu huấn luyện thay vì trả về rỗng. Áp dụng bộ lọc này tại **một điểm trung tâm duy nhất** trong code (helper function dùng chung), không rải rác nhiều nơi, để tránh bỏ sót.

## 10. Chiến lược tự kiểm thử (self-test) — bắt buộc cho agent triển khai

Vì đây là pipeline audio thời gian thực, agent (Claude Code/Copilot) **không thể tự nói vào mic thật** để test mỗi khi sửa code. Do đó bắt buộc phải xây dựng cơ chế test **offline, dùng file audio mẫu có sẵn**, để agent tự đánh giá được thay đổi (đổi model size, bật vad_filter, đổi beam_size, sửa VAD threshold...) có cải thiện hay không mà không cần con người ngồi test thủ công mỗi lần.

### Cách xây dựng

1. **Bộ audio mẫu (fixtures):** tạo thư mục `tests/fixtures/` chứa 8-10 file `.wav` mẫu (16kHz mono) — có thể tự tạo bằng cách dùng chính TTS engine (Piper/edge-tts) để đọc sẵn các câu tiếng Việt và tiếng Anh đã biết trước nội dung chính xác (ground truth), tránh phụ thuộc việc phải có người thu âm giọng thật. Kèm theo file `tests/fixtures/ground_truth.yaml` ghi rõ text gốc cho từng file:
   ```yaml
   sample_01.wav:
     source_lang: vi
     text: "Xin chào, hôm nay bạn khỏe không?"
   sample_02.wav:
     source_lang: vi
     text: "Cảm ơn bạn đã đón xem video này"
   silence_noise.wav:
     source_lang: vi
     text: null   # đoạn im lặng + nhiễu nền thuần, KHÔNG có giọng nói — dùng để test chống hallucination
   ```
2. **Script `tests/self_test.py`:** đọc từng file fixture, chạy qua STT provider hiện tại (không cần VAD/mic/pipeline realtime, chỉ test riêng module STT), so sánh kết quả với `ground_truth.yaml` bằng **Word Error Rate (WER)** (dùng thư viện `jiwer`, `pip install jiwer`), in ra bảng kết quả:
   ```
   sample_01.wav | WER: 0.05 | STT: "Xin chào hôm nay bạn khỏe không" | Expected: "Xin chào, hôm nay bạn khỏe không?"
   sample_02.wav | WER: 0.42 | STT: "Chào mừng chào" | Expected: "Cảm ơn bạn đã đón xem video này"
   silence_noise.wav | HALLUCINATION nếu STT trả về text khác rỗng
   -----
   WER trung bình: 0.18
   ```
3. **Ngưỡng chấp nhận:** agent tự đặt mục tiêu WER trung bình (ví dụ < 0.15) làm tiêu chí "đạt" khi thử nghiệm thay đổi config (model size, beam_size, vad_filter...). Khi sửa code liên quan STT/VAD, **luôn chạy `python tests/self_test.py` trước khi báo cáo là đã cải thiện**, không chỉ dựa vào cảm nhận từ 1-2 lần test thủ công của user.
4. Tương tự có thể mở rộng: `tests/self_test_translate.py` để test riêng chất lượng dịch (so khớp từ khóa chính hoặc dùng BLEU đơn giản) với các cặp câu VI/EN đã biết trước.
5. **Test VAD bằng unit test thuần (không cần audio thật):** dùng `numpy` tạo mảng audio giả (silence, sine wave giả lập giọng nói) để kiểm tra logic cắt utterance, ngưỡng `min_utterance_sec`, `silence_threshold_sec` hoạt động đúng — không phụ thuộc file audio thật, chạy nhanh, đặt trong `tests/test_vad_logic.py` dùng `pytest`.

**Nguyên tắc chung: mọi thay đổi ảnh hưởng tới độ chính xác (STT/Translate/VAD) phải đi kèm bằng chứng đo được (WER, log latency) từ script tự động, không chỉ dựa vào 1 lần chạy thử thủ công của user.** Việc test qua mic thật (do người dùng nói) chỉ dùng để xác minh khâu cuối (audio I/O, routing, độ trễ cảm nhận thực tế), không dùng để đánh giá độ chính xác STT/Translate một cách hệ thống.

## 12. Context-aware ASR Correction (sửa lỗi STT dựa trên ngữ cảnh hội thoại — dùng model, KHÔNG hardcode)

**Vấn đề đã gặp thực tế:** STT đôi khi nhận sai từ/cụm từ do phát âm giống nhau (tên riêng, thuật ngữ kỹ thuật ít gặp — ví dụ "Python" bị nhận thành "phai thường"). Cách vá bằng **bảng thay thế cứng (regex/string mapping cố định)** là **anti-pattern nghiêm trọng**: không tổng quát hóa được sang lỗi mới, không tự thích nghi theo ngữ cảnh, và phình to vô hạn theo thời gian. **TUYỆT ĐỐI không dùng cách này** — kể cả khi có vẻ "chạy được ngay".

**Kiến trúc đúng:** thêm 1 bước trung gian dùng LLM nhỏ, đặt ngay sau STT và trước Translate:

```
STT (raw text) → [Context Corrector — LLM] → corrected text → Translate → TTS
                        ↑
        nhận thêm: N câu gần nhất đã nói trong hội thoại làm ngữ cảnh
```

Model tự suy luận từ nào có khả năng bị nhận sai dựa vào ngữ cảnh (chủ đề đang nói, tên riêng đã nhắc trước đó...), KHÔNG dựa vào bảng ánh xạ cố định.

### Lựa chọn model

| | Free (Phase 1) | Paid (sau) |
|---|---|---|
| Model | LLM nhỏ chạy local (khuyến nghị: Qwen2.5-1.5B-Instruct, bản GGUF quantized Q4_K_M) qua `llama-cpp-python`, GPU offload | `gpt-4o-mini` hoặc Gemini Flash qua API |

Model phải đủ nhỏ để giữ độ trễ thấp (mục tiêu < 300ms/câu ngắn) — không dùng LLM lớn (7B+) ở bước này.

### Provider abstraction (áp dụng đúng nguyên tắc ở mục 3)

Interface chung `BaseCorrectionProvider` với method `correct(raw_text, context_utterances) -> CorrectionResult`, có 2 implementation (`LocalLLMCorrectionProvider`, `OpenAICorrectionProvider`) chọn qua `config.yaml`:

```yaml
correction:
  enabled: true
  provider: local_llm       # hoặc: openai_api
  model_path: "models/qwen2.5-1.5b-instruct-q4_k_m.gguf"   # cho local_llm
  n_gpu_layers: -1                                          # -1 = offload toàn bộ lên GPU
  max_context_utterances: 5
```

### Nguyên tắc thiết kế prompt (bắt buộc — đây là nguyên nhân gốc của lỗi đã gặp)

Lỗi cũ ("model trả về prompt/meta thay vì câu đã sửa") xảy ra vì đưa cả prompt hội thoại đầy đủ vào model mà không ràng buộc rõ format output. Prompt cho model correction phải:
- Ép buộc rõ: chỉ trả về **đúng 1 dòng** là câu đã sửa (hoặc câu gốc nếu không cần sửa), không giải thích, không lặp lại hướng dẫn.
- Nếu không chắc chắn nên sửa gì → **giữ nguyên câu gốc**, không đoán bừa/không bịa thêm nội dung không có trong câu STT gốc.
- Dùng `temperature=0.0` (tác vụ sửa lỗi cần tính nhất quán, không cần sáng tạo).
- Giới hạn `max_tokens` thấp (đủ cho 1 câu ngắn) để cắt sớm nếu model có xu hướng lảm nhảm.
- Dùng `stop sequences` phù hợp để cắt output sớm nếu model bắt đầu lặp lại phần ngữ cảnh/hướng dẫn.

### Guard bắt buộc sau khi nhận output (an toàn — không bao giờ để corrector làm hỏng câu đúng)

Sau khi nhận output từ model, PHẢI kiểm tra trước khi chấp nhận, tự động **fallback về câu STT gốc** nếu phát hiện bất kỳ dấu hiệu nào sau:
- Output rỗng
- Output chứa các cụm từ chỉ có trong system prompt (dấu hiệu model đang echo lại hướng dẫn)
- Độ dài output lệch quá xa so với câu gốc (ví dụ ngoài khoảng 0.4×–2.5× độ dài câu gốc)
- Output có nhiều hơn 1 dòng thực sự (dấu hiệu kèm giải thích thêm)

Logic guard này nên tách thành 1 module dùng chung (ví dụ `src/correction/output_guard.py`), dùng lại cho cả provider local lẫn paid — không viết trùng lặp.

### Đánh giá chất lượng (KHÔNG dùng bảng test hardcode)

Vì đây là hành vi suy luận theo ngữ cảnh (không phải quy tắc cố định), việc test phải theo hướng **data-driven scenario evaluation**, không phải unit test so khớp chuỗi tuyệt đối:

- Tạo `tests/context_correction_scenarios.yaml`: mỗi scenario gồm `context_utterances` (ngữ cảnh hội thoại), `raw_text` (câu STT có lỗi), và `expected_keywords_any_of`/`expected_keywords_all_of` (từ khóa kỳ vọng xuất hiện sau khi sửa — kiểm tra mềm, không so khớp tuyệt đối vì cách diễn đạt của LLM có thể khác nhau mỗi lần chạy).
- Phải có ít nhất 1 scenario với chủ đề/lỗi **khác hoàn toàn** so với bug gốc đã gặp, để xác nhận model tổng quát hóa được thay vì chỉ "học thuộc" đúng trường hợp cũ.
- Phải có ít nhất 1 scenario "không cần sửa gì" để test chống **over-correction** (model tự sửa dù câu đã đúng).
- Script `tests/test_context_corrector.py` (pytest) chạy provider thật qua từng scenario, in ra kết quả, assert theo từ khóa kỳ vọng.
- Test thuần logic guard (không cần model) đặt riêng ở `tests/test_output_guard.py`, chạy nhanh, luôn chạy được kể cả chưa có model.

**Nguyên tắc quan trọng nhất của mục này:** nếu phát hiện mình đang viết một bảng ánh xạ chuỗi cố định (`"X" → "Y"`) để sửa lỗi ASR ở bất kỳ đâu trong code, đây là dấu hiệu SAI HƯỚNG — dừng lại, quay về thiết kế dùng model + ngữ cảnh như mục này mô tả.

## 13. Rủi ro / vấn đề cần lưu ý khi triển khai

- Độ trễ cộng dồn qua 4 bước (VAD+STT+Dịch+TTS) có thể vượt 2-3 giây nếu không tối ưu — cần đo thực tế sớm, đừng giả định.
- faster-whisper có thể "ảo giác" (hallucinate) văn bản khi audio có khoảng lặng dài hoặc nhiễu — cần threshold VAD tốt (mục 9) để tránh gửi audio rác vào STT.
- Giọng TTS tổng hợp có thể nghe "robot" ảnh hưởng trải nghiệm — đây là đánh đổi chấp nhận được ở Phase 1 (free), sẽ cải thiện khi chuyển sang ElevenLabs ở phase paid.
- Cần xử lý trường hợp cả 2 người nói chồng nhau (overlap) — có thể để version đầu tiên bỏ qua, xử lý tuần tự.
- Mic Bluetooth (HFP profile) là nguyên nhân phổ biến gây STT sai mà rất dễ bị nhầm là lỗi model — luôn loại trừ nguyên nhân phần cứng trước khi tối ưu model/tham số (mục 8).

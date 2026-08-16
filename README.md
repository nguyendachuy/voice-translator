# Real-time Voice Translator (VI ↔ EN)

Ứng dụng dịch giọng nói realtime giữa **Tiếng Việt** và **Tiếng Anh** cho các cuộc gọi video (Teams, Zoom, Discord...) trên Windows.

> **Ưu tiên số 1: Độ trễ thấp** — toàn bộ kiến trúc được tối ưu để giảm độ trễ cảm nhận.

---

## Cách hoạt động

**Pipeline A (bạn nói → người đối diện nghe):**
```
Mic thật (VI) → VAD → STT (faster-whisper) → Correction (tùy chọn) → Dịch (NLLB) → TTS (edge-tts) → VoiceMeeter → app gọi video
```

**Pipeline B (người đối diện nói → bạn nghe):**
```
System audio output (WASAPI loopback, EN) → VAD → STT → Correction → Dịch → TTS (VI) → Tai nghe
```

---

## Yêu cầu hệ thống

- Windows 10/11
- Python 3.10+
- NVIDIA GPU với CUDA (khuyến nghị, có thể dùng CPU nhưng sẽ chậm hơn)
- [VoiceMeeter Banana hoặc Potato](https://vb-audio.com/Voicemeeter/) (miễn phí, cần cài thủ công)
- Kết nối internet (cho edge-tts)

---

## Cài đặt

### 1. Cài VoiceMeeter

1. Tải [VoiceMeeter Banana](https://vb-audio.com/Voicemeeter/banana.htm) và cài đặt
2. **Khởi động lại máy** sau khi cài (bắt buộc để driver audio hoạt động)
3. Mở VoiceMeeter, để ý tên thiết bị virtual output (thường là `"VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"`)

### 2. Cấu hình VoiceMeeter cho mọi app gọi video

Các bước này không phụ thuộc ứng dụng. Sau khi cấu hình, Teams, Zoom, Discord và
trình duyệt dùng output/microphone mặc định đều hoạt động theo cùng một cách.

1. Trong VoiceMeeter, chọn **Hardware Input 1** là microphone thật và chọn
   **Hardware Out A1** là tai nghe/loa vật lý.
2. Trong **Windows Settings > System > Sound > Output**, đặt
   **VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)** làm **default system output**.
   Audio từ mọi ứng dụng phát qua output mặc định sẽ đi vào strip **Virtual Input**
   của VoiceMeeter. Route strip này đến **A1** để bạn vẫn nghe audio gốc.
3. Đặt `audio.loopback_device` thành device VoiceMeeter Input đó. Pipeline B dùng
   WASAPI loopback để bắt **system audio** đang đi qua device này; nó không biết và
   không cần biết audio đến từ ứng dụng nào.
4. Dùng **VoiceMeeter AUX Input** làm `audio.output_device` cho Pipeline A, rồi route
   strip AUX chỉ đến **B1 / VoiceMeeter Output**. Trong app gọi video, chọn
   **VoiceMeeter Output** làm microphone. Tách AUX khỏi Virtual Input để tiếng Anh
   đã dịch không quay lại system-audio loopback.
5. Đặt `audio.headphones_device` là tai nghe/loa vật lý. Pipeline B phát tiếng Việt
   trực tiếp đến đây; không route output này vào B1 hoặc loopback device.

> Nếu app không dùng default system output, hãy đặt output của riêng app đó thành
> **VoiceMeeter Input**. Luôn chọn **VoiceMeeter Output** làm microphone của app.

### 3. Cài Python dependencies

```bash
# Cài PyTorch CUDA (ví dụ cu128, không dùng pip install torch trần)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Cài runtime CUDA cho CTranslate2/faster-whisper
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-nvjitlink-cu12

# Cài các thư viện còn lại
pip install -r requirements.txt
```

### 4. Cấu hình ứng dụng

```bash
# Sao chép file cấu hình mẫu
copy config.example.yaml config.yaml

# Xem danh sách thiết bị audio trên máy
python main.py --list-devices
```

Chỉnh `config.yaml`, đặt đúng tên thiết bị:
```yaml
audio:
  input_device: "Microphone (Realtek HD Audio Mic input)"  # tên mic thật của bạn
  output_device: "VoiceMeeter AUX Input (VB-Audio)"  # Pipeline A -> B1 microphone bus
  loopback_device: "VoiceMeeter Input (VB-Audio)"    # WASAPI bắt system audio generic
  headphones_device: "Headphones (Realtek(R) Audio)"  # Pipeline B -> tai nghe thật

pipeline:
  enable_pipeline_a: true
  enable_pipeline_b: true

pipeline_a:
  source_lang: vi
  target_lang: en

pipeline_b:
  source_lang: en
  target_lang: vi

subtitles:
  enabled: true
  mute_playback_a: true
  mute_playback_b: false

tts:
  pipeline_a:
    synthesize: true
    play_audio: true
  pipeline_b:
    synthesize: true
    play_audio: true
```

---

## Ba chế độ vận hành

### Đầy đủ: tổng hợp và phát audio

Dùng khi gọi thật; người đối diện cần nghe bản dịch.

```yaml
tts:
  pipeline_a: { synthesize: true, play_audio: true }
  pipeline_b: { synthesize: true, play_audio: true }
```

### Chỉ phụ đề: bỏ qua TTS hoàn toàn

Dùng khi chỉ cần đọc bản dịch và cần độ trễ thấp nhất. Không gọi `tts.synthesize()`,
không tạo AudioPlayer, và log latency ghi rõ `TTS=skipped`.

```yaml
tts:
  pipeline_a: { synthesize: false, play_audio: false }
  pipeline_b: { synthesize: false, play_audio: false }
```

### Tổng hợp nhưng câm: test solo / benchmark

Dùng khi cần đo latency TTS nhưng không phát ra mic/loa thật, ví dụ tránh vòng lặp
`Pipeline A -> system-audio loopback -> Pipeline B` khi tự test một mình.

```yaml
subtitles:
  enabled: true
  mute_playback_a: true
  mute_playback_b: false

tts:
  pipeline_a: { synthesize: true, play_audio: true }
  pipeline_b: { synthesize: true, play_audio: true }
```

`mute_playback_*` luôn ưu tiên hơn `play_audio`; ví dụ trên vẫn tổng hợp Pipeline A
nhưng không phát nó. Cửa sổ phụ đề luôn nổi, tự wrap câu dài và tăng chiều cao theo
nội dung; có thể kéo cửa sổ và nhấn `Esc` để đóng overlay mà không dừng pipeline.

---

## Chạy ứng dụng

```bash
python main.py
```

Output mẫu:
```
11:30:00 [INFO] Pipeline A khởi động: VI (mic) → EN (VoiceMeeter)
11:30:00 [INFO] Pipeline B khởi động: EN (system-audio loopback) → VI (tai nghe)
11:30:45 [INFO] Pipeline A đang chạy.
11:30:46 [INFO] Pipeline B đang chạy độc lập.

11:30:52 [INFO] [Pipeline A][STT] 'Xin chào, bạn có nghe rõ tôi không?'
11:30:53 [INFO] [Pipeline B][STT] 'Can you hear me clearly?'
11:30:54 [INFO] [Pipeline A][Latency] STT=0.412s | Correction=0.082s | Translate=0.523s | TTS=0.821s | End-to-end=1.756s
11:30:55 [INFO] [Pipeline B][Latency] STT=0.381s | Correction=0.071s | Translate=0.496s | TTS=0.802s | End-to-end=1.720s
```

---

## Cấu hình nâng cao

### Chọn model size khác nhau

Trong `config.yaml`:
```yaml
stt:
  faster_whisper:
    model_size: medium   # tiny/base/small/medium/large-v3
```

> **Khuyến nghị hiện tại:** Dùng `medium`, `beam_size=5`, `vad_filter=true` cho tiếng Việt; sau đó đo lại latency thực tế.

### Sửa lỗi STT theo ngữ cảnh

Correction dùng Qwen2.5-1.5B-Instruct bản GGUF qua `llama-cpp-python`, nhận vài câu
gần nhất làm ngữ cảnh và không dùng bảng thay thế chuỗi cứng. Tải model về máy trước,
rồi bật cấu hình:
```yaml
correction:
  enabled: true
  provider: local_llm
  model_path: models/qwen2.5-1.5b-instruct-q4_k_m.gguf
  n_gpu_layers: -1
  max_context_utterances: 5
```

Output phải là đúng một dòng và được guard kiểm tra; output rỗng, echo prompt, nhiều dòng
hoặc dài/ngắn bất thường sẽ fallback về transcript STT gốc. Log latency hiển thị riêng
`Correction=` và tổng số `fallback_used=True`.

### Thay đổi giọng TTS

```bash
# Xem danh sách giọng edge-tts
python -c "import asyncio, edge_tts; asyncio.run(edge_tts.list_voices())"
```

Sau đó cập nhật `config.yaml`:
```yaml
tts:
  edge_tts:
    voice_en: en-US-GuyNeural    # giọng nam Mỹ
    voice_vi: vi-VN-NamMinhNeural
```

---

## ⚠️ Lưu ý quan trọng — Tránh audio feedback loop

**KHÔNG** chọn cùng một thiết bị cho `input_device`/`loopback_device` và output
của chính pipeline đó. Điều này sẽ tạo vòng lặp audio vô tận (audio đã dịch bị bắt
lại → dịch lại → phát lại).

Đặc biệt với VoiceMeeter: đảm bảo mic thật **không** được route qua VoiceMeeter vào thiết bị mà ứng dụng đang dùng làm output.

**Khuyến nghị chất lượng STT:** tránh dùng mic Bluetooth (AirPods/headset/hands-free) làm input vì dễ rơi vào HFP profile chất lượng thấp, làm sai STT tiếng Việt.

---

## Cấu trúc thư mục

```
voice-translator/
├── main.py                       # Entry point
├── config.example.yaml           # Cấu hình mẫu
├── .env.example                  # API key mẫu (cho Phase sau)
├── requirements.txt
├── src/
│   ├── audio/
│   │   ├── capture.py            # Bắt audio từ mic
│   │   ├── output.py             # Phát audio ra thiết bị output
│   │   └── loopback.py           # WASAPI system-audio loopback cho Pipeline B
│   ├── vad/
│   │   └── silero_vad.py         # Phát hiện giọng nói
│   ├── stt/
│   │   ├── base.py               # Interface STT
│   │   └── faster_whisper_provider.py
│   ├── translate/
│   │   ├── base.py               # Interface dịch
│   │   └── nllb_provider.py      # NLLB-200 (free, local)
│   ├── tts/
│   │   ├── base.py               # Interface TTS
│   │   └── edge_tts_provider.py  # Microsoft Edge TTS (free)
│   ├── pipeline/
│   │   ├── pipeline_a.py         # Pipeline A: VI→EN
│   │   └── pipeline_b.py         # Pipeline B: EN→VI
│   └── config/
│       └── loader.py             # Đọc config.yaml + .env
└── docs/
    ├── PROJECT_SPEC.md           # Đặc tả kỹ thuật chi tiết
    └── PHASE_PLAN.md             # Roadmap theo phase
```

---

## Roadmap

- [x] **Phase 1**: Pipeline VI → EN (mic → VoiceMeeter)
- [x] **Phase 2**: Thêm chiều ngược EN → VI (loopback → tai nghe)
- [ ] **Phase 3**: Config UI, hỗ trợ provider trả phí (OpenAI, ElevenLabs...)
- [ ] **Phase 4**: Tối ưu latency, test đa nền tảng (Zoom, Discord, Meet)

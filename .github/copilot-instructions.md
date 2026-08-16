# Copilot Instructions — Real-time Voice Translator (VI ↔ EN)

File này cung cấp ngữ cảnh cho GitHub Copilot khi làm việc trong repo này. VS Code sẽ tự động đọc và áp dụng file này cho mọi request chat trong workspace.

## Tổng quan dự án

**Tên dự án:** Real-time Voice Translator (VI ↔ EN) cho ứng dụng gọi video trên Windows.

**Mục tiêu:** Xây dựng một ứng dụng trung gian chạy nền trên Windows, bắt âm thanh từ microphone thật, dịch giọng nói realtime giữa Tiếng Việt và Tiếng Anh (2 chiều), rồi phát ra một microphone ảo để các app gọi video (Microsoft Teams là mục tiêu test đầu tiên, sau đó mở rộng sang Zoom/Discord/Google Meet) nhận làm input.

**Ưu tiên số 1: độ trễ thấp (low latency) hơn là độ chính xác dịch tuyệt đối.** Mọi quyết định kỹ thuật (chọn model, kích thước batch, chiến lược cắt câu) đều phải cân nhắc tiêu chí này trước.

**Nền tảng:** Chỉ hỗ trợ Windows (không cần cross-platform).

**Ngôn ngữ lập trình:** Python.

## Cấu hình máy phát triển (tham khảo khi chọn model/tối ưu)

- CPU: Intel Core i7-13700K
- GPU: NVIDIA GeForce RTX 3060 (có CUDA — ưu tiên chạy STT/dịch trên GPU)
- RAM: 64GB
- Audio devices: NVIDIA HD Audio, Realtek HD Audio (cần xác định thiết bị nào đang dùng thật cho mic/tai nghe khi cấu hình routing)
- Có "NVIDIA Virtual Audio Device" sẵn nhưng đây là của NVIDIA Broadcast, KHÔNG dùng cho việc routing audio giữa các app — vẫn cần cài VoiceMeeter riêng.

## Kiến trúc tổng quan

Có 2 pipeline chạy song song và độc lập:

**Pipeline A — Đầu ra (giọng của user → app gọi video):**
```
Mic thật → VAD (Silero VAD) → STT tiếng Việt → Dịch VI→EN → TTS tiếng Anh → Virtual Audio Cable (VoiceMeeter) → App gọi video coi là "Microphone"
```

**Pipeline B — Đầu vào (giọng người đối diện → tai user):**
```
Loa/output của app gọi video (loopback) → VAD → STT tiếng Anh → Dịch EN→VI → TTS tiếng Việt → Phát ra tai nghe thật của user
```

Chi tiết đầy đủ về stack, lựa chọn model, chiến lược giảm độ trễ: xem `docs/PROJECT_SPEC.md`.
Roadmap và checklist theo từng phase: xem `docs/PHASE_PLAN.md`.
Kiến thức chuyên sâu về audio pipeline / model AI / cách tự kiểm thử cho dự án này: xem file path-specific instructions `.github/instructions/realtime-voice-translator.instructions.md` (tự động áp dụng khi làm việc trong `src/audio`, `src/vad`, `src/stt`, `src/translate`, `src/tts`, `src/pipeline`, `tests/`).

## Nguyên tắc khi code

- Giai đoạn đầu (Phase 1): CHỈ dùng model/thư viện miễn phí, chạy hoàn toàn local (offline được thì càng tốt).
- Thiết kế mọi module dịch (STT/Translate/TTS) theo interface chung, có thể swap giữa "free provider" và "paid API provider" chỉ bằng thay đổi config — không sửa code logic chính. Xem phần "Provider abstraction" trong PROJECT_SPEC.md.
- API key (cho các provider trả phí sau này) phải đọc từ file `.env` hoặc `config.yaml` riêng, KHÔNG bao giờ hardcode trong code, và file chứa key phải nằm trong `.gitignore`.
- Xử lý audio theo kiến trúc streaming/async (asyncio hoặc thread + queue), không được thiết kế kiểu "chờ xử lý xong toàn bộ rồi mới làm bước sau" vì sẽ phá vỡ mục tiêu độ trễ thấp.
- Luôn log rõ độ trễ (latency) từng bước (VAD, STT, dịch, TTS) ra console/log file để dễ đo và tối ưu.
- Ưu tiên chạy STT và dịch trên GPU (CUDA) vì máy có RTX 3060.
- Code có comment/docstring bằng tiếng Việt để chủ dự án (không chuyên sâu code) dễ đọc hiểu.

## Cấu trúc thư mục dự kiến

```
project/
├── .github/
│   ├── copilot-instructions.md
│   └── instructions/
│       └── realtime-voice-translator.instructions.md
├── docs/
│   ├── PROJECT_SPEC.md
│   └── PHASE_PLAN.md
├── src/
│   ├── audio/          # capture mic, loopback, output tới virtual cable
│   ├── vad/             # Silero VAD wrapper
│   ├── stt/             # provider abstraction: faster-whisper (free) / API (paid)
│   ├── translate/       # provider abstraction: NLLB/Argos (free) / GPT/DeepL API (paid)
│   ├── tts/              # provider abstraction: Piper/edge-tts (free) / ElevenLabs API (paid)
│   ├── pipeline/         # ghép các bước thành pipeline A và B, quản lý async/queue
│   └── config/           # đọc .env, config.yaml, quản lý API key
├── config.example.yaml
├── .env.example
├── requirements.txt
└── tests/
```

## Trạng thái hiện tại

Dự án đang ở giai đoạn khởi tạo — chưa có code. Bắt đầu từ Phase 1 trong `docs/PHASE_PLAN.md`.

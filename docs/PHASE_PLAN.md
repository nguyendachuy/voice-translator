# PHASE_PLAN.md — Roadmap triển khai

## Phase 0 — Môi trường & hạ tầng chạy đúng (làm trước tiên, hay bị bỏ qua)

Đây là các bước setup hay gây lỗi nhất trên Windows — xem chi tiết từng mục trong `docs/PROJECT_SPEC.md`.

- [ ] Cài PyTorch bản CUDA đúng cách (mục 6 PROJECT_SPEC.md) — KHÔNG chạy `pip install torch` trần
- [ ] Xác nhận `python -c "import torch; print(torch.cuda.is_available())"` in ra `True`
- [ ] Cài đủ 4 package `nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-nvjitlink-cu12` cho CTranslate2 (mục 7)
- [ ] Setup đoạn code thêm DLL directory + PATH ở đầu `main.py` (mục 7) — dùng `__path__`, KHÔNG dùng `__file__` (namespace package)
- [ ] Viết sẵn 1 script chẩn đoán độc lập (`diagnose_cuda_dll.py` hoặc tương đương) dùng `ctypes.WinDLL()` để test load DLL trực tiếp — dùng lại mỗi khi nghi ngờ có vấn đề CUDA/DLL, thay vì chạy lại toàn bộ pipeline để debug
- [ ] Xác nhận `python main.py --list-devices` chạy được, liệt kê đúng danh sách thiết bị audio

## Phase 1 — MVP một chiều (VI → EN), toàn bộ free/local

Mục tiêu: giọng nói tiếng Việt của user qua mic → dịch → phát ra cable ảo → Teams nhận làm mic, người nghe nghe được tiếng Anh.

- [ ] Setup project structure theo `CLAUDE.md`/`copilot-instructions.md`
- [ ] `requirements.txt`: faster-whisper, transformers, sentencepiece, sounddevice, pyyaml, python-dotenv, jiwer (cho test) — torch và các gói nvidia-*-cu12 cài riêng theo hướng dẫn Phase 0, không liệt kê trong file này
- [ ] Module `config/language_codes.py`: mapping mã ngôn ngữ `vi`/`en` → mã riêng từng provider (mục 3 PROJECT_SPEC.md) — làm SỚM, tránh lỗi `ValueError: 'vie' is not a valid language code`
- [ ] Module `audio/capture.py`: bắt audio realtime từ mic thật qua `sounddevice`, chia thành chunk nhỏ (ví dụ 30ms) đưa vào queue. Phải có cảnh báo nếu thiết bị input là Bluetooth headset (mục 8 PROJECT_SPEC.md)
- [ ] Module `vad/silero_vad.py`: nhận chunk audio, phát hiện ranh giới giọng nói/im lặng, gom thành từng "utterance" hoàn chỉnh. PHẢI có tham số `min_utterance_sec` (mặc định 0.35s) lọc utterance quá ngắn tại 1 điểm trung tâm (mục 9 PROJECT_SPEC.md)
- [ ] Module `stt/faster_whisper_provider.py`: implement `BaseSTTProvider`, dùng default `model_size=medium`, `beam_size=5`, `vad_filter=True` (mục 9 PROJECT_SPEC.md), dùng `to_whisper_code()` để convert mã ngôn ngữ
- [ ] Module `translate/nllb_provider.py`: implement `BaseTranslateProvider`, dịch VI→EN, dùng `to_nllb_code()` để convert mã ngôn ngữ
- [ ] Module `tts/piper_provider.py` (hoặc `edge_tts_provider.py`): implement `BaseTTSProvider`, tổng hợp giọng EN
- [ ] Module `audio/output.py`: phát audio đã tổng hợp ra thiết bị VoiceMeeter output đã chọn trong config
- [ ] Module `pipeline/pipeline_a.py`: ghép toàn bộ luồng VAD→STT→Dịch→TTS→Output theo kiến trúc async/queue
- [ ] `config.example.yaml` + `config/loader.py`: đọc cấu hình chọn provider, model size, device audio, các tham số STT (mục 9)
- [ ] Log latency từng bước ra console
- [ ] Hướng dẫn (README) cách cài VoiceMeeter, trỏ Teams Microphone sang VoiceMeeter Output, và khuyến nghị dùng mic có dây (mục 8)

### Bộ tự kiểm thử (BẮT BUỘC — xem mục 10 PROJECT_SPEC.md, làm song song với các module ở trên, không để tới cuối)

- [ ] `tests/fixtures/`: tạo 8-10 file `.wav` mẫu bằng chính TTS engine đã build (đọc sẵn câu tiếng Việt biết trước nội dung) + 1 file `silence_noise.wav` để test chống hallucination
- [ ] `tests/fixtures/ground_truth.yaml`: text gốc cho từng file mẫu
- [ ] `tests/self_test.py`: chạy STT qua từng fixture, tính WER bằng `jiwer`, in bảng kết quả + WER trung bình, phát hiện hallucination trên file silence
- [ ] `tests/test_vad_logic.py` (pytest): test logic cắt utterance, ngưỡng `min_utterance_sec`/`silence_threshold_sec` bằng audio giả lập (numpy), không cần file thật
- [ ] Chạy `python tests/self_test.py` để xác nhận WER trung bình < 0.15 (hoặc ngưỡng tự đặt) TRƯỚC khi báo cáo Phase 1 hoàn thành
- [ ] Test thủ công qua mic thật (dùng mic có dây, không dùng Bluetooth) CHỈ để xác minh khâu audio I/O/routing/độ trễ cảm nhận — không dùng để đánh giá độ chính xác STT một cách hệ thống

## Phase 1.5 — Context-aware ASR Correction (thay thế mọi bảng sửa lỗi cứng)

Xem đầy đủ kiến trúc, prompt, guard tại mục 12 `docs/PROJECT_SPEC.md`. Mục tiêu: model tự sửa lỗi STT dựa vào ngữ cảnh hội thoại, không dùng bảng ánh xạ chuỗi cố định.

- [ ] **Nếu đang tồn tại file kiểu `context_reviewer.py` với bảng thay thế chuỗi cứng (`"X" → "Y"`) — XÓA HOÀN TOÀN, không giữ lại như fallback.** Đây là anti-pattern, không phải giải pháp tạm thời chấp nhận được.
- [ ] `src/correction/base.py`: `BaseCorrectionProvider` (abstract), `CorrectionResult` dataclass (`corrected_text`, `was_changed`, `fallback_used`, `raw_model_output`)
- [ ] `src/correction/output_guard.py`: `is_suspicious_output()` + `extract_clean_line()` — logic guard dùng chung cho mọi provider (không viết trùng lặp trong từng provider)
- [ ] `src/correction/local_llm_provider.py`: `LocalLLMCorrectionProvider` dùng `llama-cpp-python`, model Qwen2.5-1.5B-Instruct GGUF, `temperature=0.0`, `max_tokens` thấp, `stop sequences` phù hợp
- [ ] `src/correction/openai_api_provider.py`: `OpenAICorrectionProvider` (paid, dùng chung interface + guard)
- [ ] Tích hợp vào `pipeline/pipeline_a.py` (và `pipeline_b.py` ở Phase 2): thêm bước Correction giữa STT và Translate, có thể bật/tắt qua `correction.enabled` trong config để so sánh latency/chất lượng có/không có bước này
- [ ] Cập nhật `config.example.yaml` với mục `correction:` (xem mẫu ở mục 12 PROJECT_SPEC.md)
- [ ] Log rõ: latency riêng của bước correction, số lần `fallback_used=True` (để phát hiện nếu model correction hay bị guard chặn — dấu hiệu cần chỉnh prompt)
- [ ] `tests/context_correction_scenarios.yaml`: tối thiểu 5 scenario — bao gồm 1 scenario tổng quát hóa sang chủ đề khác hoàn toàn so với bug gốc, và 1 scenario test chống over-correction (câu đã đúng, không cần sửa)
- [ ] `tests/test_output_guard.py`: unit test thuần cho guard logic, không cần model, phải chạy nhanh và luôn pass trước khi test model thật
- [ ] `tests/test_context_corrector.py`: chạy provider thật qua từng scenario, assert theo `expected_keywords_any_of`/`expected_keywords_all_of` (kiểm tra mềm, không so khớp tuyệt đối)
- [ ] Chạy `pytest tests/test_output_guard.py tests/test_context_corrector.py -v` và xác nhận pass trước khi báo cáo hoàn thành Phase 1.5
- [ ] Đo lại latency end-to-end sau khi thêm bước Correction — nếu vượt ngưỡng chấp nhận được, cân nhắc model correction nhỏ hơn hoặc tắt qua config cho các trường hợp không cần

## Phase 2 — Thêm chiều ngược lại (EN → VI)

- [x] Module `audio/loopback.py`: bắt audio phát ra từ Teams (loopback capture qua WASAPI, hoặc từ VoiceMeeter input đã cấu hình "Listen")
- [x] Provider STT/Dịch/TTS tái sử dụng, chỉ đổi chiều ngôn ngữ (EN→VI) — dùng lại lớp mapping mã ngôn ngữ đã có
- [x] Module `pipeline/pipeline_b.py`: luồng riêng, chạy song song với Pipeline A, không được block lẫn nhau
- [x] Phát audio đã dịch (VI) ra thiết bị tai nghe thật của user
- [x] Mở rộng `tests/fixtures/` thêm vài file `.wav` tiếng Anh + ground truth, chạy `self_test.py` cho cả 2 chiều
- [ ] Test 2 chiều đồng thời: 2 máy/2 tài khoản Teams gọi nhau, kiểm tra cả 2 hướng dịch hoạt động cùng lúc không giật/lag chồng chéo

## Phase 3 — Config UI & hỗ trợ Provider trả phí

- [ ] Thêm UI đơn giản (có thể dùng `tkinter` hoặc web UI nhẹ bằng `streamlit`/`gradio`) để:
  - Chọn thiết bị mic/tai nghe/cable ảo (hiển thị cảnh báo nếu chọn thiết bị Bluetooth làm input)
  - Chọn provider (free/paid) cho từng thành phần STT/Dịch/TTS
  - Nhập và lưu API key (OpenAI, DeepL, ElevenLabs...) vào `.env` một cách an toàn (không hiện lại plaintext sau khi lưu)
  - Nút Start/Stop pipeline, hiển thị trạng thái đang dịch
- [ ] Implement các provider trả phí: `stt/openai_api_provider.py`, `translate/gpt_api_provider.py`, `tts/elevenlabs_provider.py`
- [ ] Chạy lại `tests/self_test.py` với từng provider trả phí, so sánh WER/BLEU và latency với bản free, ghi kết quả vào docs

## Phase 4 — Tối ưu & mở rộng

- [ ] Đo và tối ưu lại latency tổng thể (mục tiêu đề xuất: dưới 1.5 giây/cụm nói) — dùng log latency đã có, không đoán
- [ ] Thử streaming STT/TTS nếu provider hỗ trợ (giảm thêm độ trễ)
- [ ] Test tương thích với Zoom, Discord, Google Meet (không chỉ Teams)
- [ ] Xử lý edge case: 2 người nói chồng nhau, mic bị nhiễu, mất kết nối provider trả phí (fallback về free)
- [ ] Đóng gói thành installer đơn giản cho Windows (ví dụ dùng PyInstaller) nếu muốn phân phối dễ hơn

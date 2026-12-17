# Dự án tương tự, nghiên cứu liên quan & bài học áp dụng

Rà soát ngày 16/12/2026. Mục tiêu: đối chiếu Voice Privacy QA (VPQA) với các dự án mã nguồn mở và bài báo đã công bố, rồi chuyển các bài học phù hợp thành thay đổi cụ thể trong repo. Tài liệu này **không** tải, không nhúng dữ liệu hay mô hình của bên thứ ba.

---

## 1. Dự án mã nguồn mở tương tự

| Dự án | Cách làm chính | Bài học cho VPQA |
| --- | --- | --- |
| [cleanroom-ai/audio-pii-redaction](https://github.com/cleanroom-ai/audio-pii-redaction) | 100% trong trình duyệt: Whisper tiny (transformers.js/ONNX) + BERT PII + duyệt trên waveform; nhận WAV/MP3/M4A/OGG/WebM, video, micro; xuất WAV + transcript + SRT; CSP nghiêm. | (1) Hỗ trợ nhiều định dạng đầu vào và kéo-thả là trải nghiệm người dùng tốt — VPQA hiện chỉ nhận PCM16 WAV (ghi nhận là hướng tương lai). (2) Xuất transcript/SRT tiện cho người dùng nhưng **mâu thuẫn** với nguyên tắc zero-transcript của VPQA — giữ nguyên lựa chọn không xuất transcript. (3) Cùng triết lý "mọi thứ chạy cục bộ, CSP chặn mạng". |
| [SepidehNorouziMotlagh/VoiceShield](https://github.com/SepidehNorouziMotlagh/VoiceShield) | faster-whisper + Microsoft Presidio + spaCy + Streamlit; hỗ trợ nhiều định dạng; người dùng sửa transcript, thêm PII thủ công, chỉnh biên, che silence/beep, xuất lại định dạng gốc. | Quy trình "detect → review → chỉnh biên → export" trùng với VPQA; điểm VPQA chặt hơn: không lưu transcript, ràng buộc SHA-256 giữa các chặng. Bài học: (a) chỉnh biên thủ công theo từng vùng là bắt buộc (VPQA đã có ±50ms nudge, kéo thả, thêm vùng); (b) nhiều định dạng đầu vào là khoảng trống của VPQA. |
| [Andrea-Difino/WaveRedact](https://github.com/Andrea-Difino/WaveRedact) | faster-whisper large-v3-turbo + GLiNER (NER nhẹ) + LLM cục bộ (llama.cpp) để lọc dương tính giả; thay silence/beep; cần ffmpeg. | Mô hình NER nhẹ chạy cục bộ (GLiNER/PhoBERT-ONNX) là hướng mở rộng detector tên riêng/địa chỉ mà không phụ thuộc LLM lớn; nên đặt sau cờ optional và chỉ ở mức `review` để không phá vỡ ràng buộc "core không phụ thuộc". |
| [microsoft/presidio](https://github.com/microsoft/presidio) | Framework chuẩn cho PII văn bản: recognizer registry, context enhancement, allow/deny list, anonymizer operators. | VPQA đã theo mô hình registry + context cues. Còn có thể bổ sung: allow/deny list theo miền (hotline, tổng đài, mã đơn) và context enhancement có trọng số cho OTP/tài khoản. |
| [aral-by/ortu](https://github.com/aral-by/ortu), [agi1014/PII-Detection-Pipeline](https://github.com/agi1014/PII-Detection-Pipeline), [aws-samples/sample-bedrock-whisper-pii-audio-summarizer](https://github.com/aws-samples/sample-bedrock-whisper-pii-audio-summarizer) | Regex + NER (spaCy/LLM) trên transcript; một số chỉ redact văn bản, không che âm thanh. | Khẳng định khoảng trống VPQA lấp: che **mẫu PCM16 theo khung chính xác**, có hợp đồng duyệt 2 tầng và kiểm chứng âm học — phần lớn dự án khác chỉ redact transcript hoặc cắt thô theo mốc từ. |
| [SpeechGuard](https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-jingmiao) (USENIX Security 2025), V-Cloak, VoicePrivacy Challenge | Ẩn danh giọng nói (voiceprint) và/hoặc mã hoá nội dung có thể khôi phục theo nhóm quyền. | Bài toán khác: VPQA **không** ẩn danh giọng (đã ghi out-of-scope). SpeechGuard gợi ý hướng nâng cao: phân quyền/khôi phục — nhưng với chia sẻ an toàn, che phá huỷ không khôi phục của VPQA là lựa chọn thận trọng hơn. |

---

## 2. Bài báo và nghiên cứu liên quan

| Công trình | Nội dung chính | Bài học / liên hệ với VPQA |
| --- | --- | --- |
| Cohn et al., 2019 — *Audio De-identification: A New Entity Recognition Task* ([arXiv:1903.07037](https://arxiv.org/abs/1903.07037)) | Định nghĩa bài toán audio de-ID: phát hiện **span âm thanh** chứa entity; pipeline ASR + NER + alignment; đánh giá ở mức âm thanh (audio entity recall, WER). | Xác nhận cách VPQA mô hình hoá: entity trên trục thời gian + kiểm chứng âm học (boundary energy, zero-check). Gợi ý đánh giá bổ sung ở mức "audio entity" (đã có coverage theo mốc + `verify-final`). |
| Gouvêa et al., 2023 — *Trustera: A Live Conversation Redaction System* ([arXiv:2303.09438](https://arxiv.org/abs/2303.09438)) | ASR + NLU + live audio redactor: che ngay khi khách bắt đầu nói PII, giữ tự nhiên hội thoại, dùng thực tế ở quy mô lớn. | Kiến trúc 3 chặng trùng với VPQA (ASR → detector → masker). Bài học: (a) mọi chặng đều có thể rò rỉ → cần fail-closed ở từng chặng (đã siết thêm trong đợt này); (b) real-time/streaming là hướng dài hạn; (c) nhấn mạnh "che trước khi lưu" — VPQA hiện là post-hoc, tài liệu cần nói rõ. |
| Kacprzak et al., 2026 — *Toward Complete Speaker Anonymization: a Streaming Cascaded System for Voice Privacy and PII Removal* ([arXiv:2610.39754](https://arxiv.org/abs/2610.39754)) | Cascade ASR + NLP + TTS: latency ~717 ms, 11% WER LibriSpeech, **PII SLU F1 69%**, EER 47.66%. | Bằng chứng rằng phát hiện PII trong lời nói vẫn khó (F1 ~69%) → người duyệt là bắt buộc, không được tự động hoá hoàn toàn; VPQA đã thiết kế đúng hướng (review bắt buộc, không auto-release). |
| Blau et al., 2023 — *Using Text Injection to Improve Recognition of Personal Identifiers in Speech* ([arXiv:2308.07393](https://arxiv.org/abs/2308.07393)) | Chèn văn bản giả (fake PII) khi huấn luyện để ASR nhận dạng tốt hơn tên/ngày/mã số. | ASR hay đọc sai chuỗi số → VPQA đã có `ASR_DIGIT_CONFUSIONS` + recovery một token. Hướng tương lai: đo WER trên tập số và cân nhắc model/fine-tune chuyên cho chữ số. |
| Ménestrel et al., 2026 — *ASR ensembling for phoneme intelligibility evaluation of speech anonymizers* ([arXiv:2609.28577](https://arxiv.org/abs/2609.28577)) | Hard-voting ASR ensemble tương quan **> 0,9** với đánh giá người khi tổng hợp theo điều kiện; confidence posterior không thêm giá trị. | Cơ sở trực tiếp cho `verify-final`: một lượt ASR khác trên WAV cuối là proxy hợp lệ cho nội dung còn nghe được, miễn là hiểu là proxy (không thay kiểm nghe mù). Hướng tương lai: ensemble nhiều model, không dựa vào confidence. |
| Singh et al., 2025 — *RedactOR: An LLM-Powered Framework for Automatic Clinical Data De-Identification* ([arXiv:2505.18380](https://arxiv.org/abs/2505.18380)) | Routing, hybrid rule + LLM, two-step audio redaction, thay thế nhất quán (relexicalization). | Củng cố hướng hybrid rule + model nhẹ; "two-step audio redaction" tương đồng Stage 1/Stage 2 của VPQA. |
| Zhang et al., 2025 — *SpeechGuard: Recoverable and Customizable Speech Privacy Protection* (USENIX Security 2025) | Mã hoá nội dung nhạy cảm có thể khôi phục theo nhóm quyền; phát hiện tự động/thủ công + mã hoá. | Hướng nâng cao (phân quyền, khôi phục) — ngoài phạm vi VPQA hiện tại; nên ghi vào mục "xem xét tương lai" thay vì thay đổi thiết kế che phá huỷ. |
| Cui et al., 2026 — *Task-adaptive anonymisation enables privacy-preserving sharing of clinical speech data* (CASA, [arXiv:2611.11273](https://arxiv.org/abs/2611.11273)) | Tối ưu privacy–utility theo nhiệm vụ cụ thể thay vì quy trình cố định. | VPQA đã đo over-redaction/IoU; có thể bổ sung báo cáo "utility theo kịch bản" (ví dụ tỉ lệ lời nói thường bị cắt) — đã có `over_redaction_sec`, `non_sensitive_audio_lost_ratio`. |
| Rahman et al., 2024 — *Scenario of Use Scheme: Threat Model Specification for Speaker Privacy Protection in the Medical Domain* ([arXiv:2409.16106](https://arxiv.org/abs/2409.16106)) | Khung mô tả attacker model + scenario of use cho dữ liệu giọng y tế. | Gợi ý chuẩn hoá threat model của VPQA theo attacker model rõ ràng (người nghe không có khóa, người có WAV cuối, kẻ tấn công có máy cục bộ…). `docs/ARCHITECTURE.md` mục 4 đã gần đủ; nên bổ sung bảng attacker → năng lực. |
| Roller et al., 2026 — *DialogPII: A multilingual dataset of synthetic dialog transcripts to detect personal information* ([arXiv:2606.30312](https://arxiv.org/abs/2606.30312)) | Dataset hội thoại tổng hợp đa ngôn ngữ (8 kịch bản: cấp cứu, y tế, bảo hiểm, CSKH…) cho PII detection. | Corpus tổng hợp của VPQA nên mở rộng theo **kịch bản hội thoại** (đặt hàng, ngân hàng, y tế) thay vì câu đơn lẻ; giữ nhãn độc lập. |
| Dao et al., 2025 — *CallCenterEN: Real-World En Call Center Transcripts Dataset with PII Redaction* ([arXiv:2507.02958](https://arxiv.org/abs/2507.02958)) | 91.706 cuộc gọi, 10.448 giờ, transcript đã redact PII. | Cho thấy nhu cầu thực tế rất lớn; VPQA cần pilot tiếng Việt tương tự (đã có protocol trong `EVALUATION_PROTOCOL.md`). |
| Meyer et al., 2023 — *VoicePAT: An Efficient Open-source Evaluation Toolkit for Voice Privacy Research* ([arXiv:2309.08049](https://arxiv.org/abs/2309.08049)) | Framework đánh giá module hoá cho voice privacy. | Tách `qa_eval` thành package và tự động hoá đánh giá trong CI (đã thêm `--gate`, lint, package build, browser smoke) là bước đi cùng hướng. |

---

## 3. Việc đã áp dụng trong đợt rà soát này

| Ý tưởng từ nghiên cứu / dự án | Thay đổi cụ thể trong repo |
| --- | --- |
| ASR round-trip là proxy hợp lệ cho nội dung còn nghe được (Ménestrel 2026; Cohn 2019; Trustera) | Thêm `voice_privacy_qa/leak_probe.py` và lệnh **`verify-final`**: chạy lại ASR offline (hoặc replay `--words`) trên WAV sau `finalize`, chạy lại detector, chỉ xuất **số đếm + loại + mốc thời gian** (zero-transcript), có thể gắn `--audit` để xác minh `output_sha256`. Mã thoát 0 = `probe_clear`, 2 = nghi còn PII / cần review. |
| Benchmark cần hàng rào hồi quy tự động (VoicePAT; thực hành eval trong CI) | Thêm `eval --gate`: thoát mã 2 nếu recall/FP/leaked_ms của bộ synthetic vi phạm ngưỡng, hoặc `real_speech_measured` bị đổi thành `True`. CI chạy `eval --gate`. |
| Fail-closed ở mọi đường vào (bài học Trustera/RedactOR: pipeline nhiều chặng dễ rò rỉ) | `review-ui` bắt `PrivacyLeakError` → thông báo lỗi sạch thay vì traceback; `privacy_guard` quét **cả khóa** dict (không chỉ value); `batch` **pre-validate toàn bộ** WAV + sidecar trước khi ghi bất kỳ file nào. |
| Nhất quán dữ liệu duyệt giữa các đường (Presidio: một registry, nhiều đường vào) | `audacity_reviewed` được thêm vào `NOTE_CODES`; gộp logic gộp span trùng ở `audio.py`; gom tham số Stage-1 vào `_redact_namespace`. |
| Chất lượng kỹ thuật đo được, không chỉ mô tả (VoicePAT) | CI thêm job `lint` (ruff E/F/W), job `package` (build wheel + kiểm `review_ui.js` + entry point), job `browser-smoke` (Chrome headless); xóa nhánh CI chết; thêm `--version`; thêm `[project.optional-dependencies] dev`. |

Kết quả sau thay đổi: **91/91 test qua** (75 test gốc + 16 test mới cho leak probe, regression gate, CLI hardening), `eval --gate` PASS, smoke trình duyệt PASS.

---

## 4. Hướng tương lai (chưa làm trong đợt này)

1. **ASR ensemble cho leak probe** (nhiều model, hard voting) theo Ménestrel et al. 2026 — tăng độ tin cậy của proxy, không dùng confidence.
2. **NER tiếng Việt offline** (GLiNER / PhoBERT-ONNX) chạy sau cờ optional, chỉ ở chế độ `review`, cho tên riêng và địa chỉ (học từ WaveRedact, Presidio).
3. **Chuyển đổi định dạng đầu vào** (ffmpeg optional) như VoiceShield / WaveRedact / cleanroom-ai, kèm cảnh báo metadata container.
4. **Pilot dữ liệu thật tiếng Việt** theo `EVALUATION_PROTOCOL.md` + mở rộng corpus synthetic theo kịch bản hội thoại kiểu DialogPII.
5. **Streaming / real-time redaction** (Trustera) — kiến trúc khác, dài hạn.
6. **Phân quyền / khôi phục** (SpeechGuard) và **ẩn danh giọng** (V-Cloak, VoicePrivacy Challenge) — ngoài phạm vi hiện tại, ghi nhận để tham khảo.
7. **Tăng tốc DSP bằng numpy optional** cho các vòng RMS/tương quan (đo bằng `examples/audio_benchmark.py`); hiện `mask_pcm16` đã đạt ~220–10.000× thời gian thực, còn `analyze_audio_masking`/`inspect_wav` bị chặn bởi vòng lặp Python thuần.

---

## 5. Nguồn tham khảo

- cleanroom-ai/audio-pii-redaction — https://github.com/cleanroom-ai/audio-pii-redaction
- SepidehNorouziMotlagh/VoiceShield — https://github.com/SepidehNorouziMotlagh/VoiceShield
- Andrea-Difino/WaveRedact — https://github.com/Andrea-Difino/WaveRedact
- microsoft/presidio — https://github.com/microsoft/presidio
- Cohn et al., 2019 — https://arxiv.org/abs/1903.07037
- Gouvêa et al., 2023 (Trustera) — https://arxiv.org/abs/2303.09438
- Kacprzak et al., 2026 — https://arxiv.org/abs/2610.39754
- Blau et al., 2023 — https://arxiv.org/abs/2308.07393
- Ménestrel et al., 2026 — https://arxiv.org/abs/2609.28577
- Singh et al., 2025 (RedactOR) — https://arxiv.org/abs/2505.18380
- Zhang et al., 2025 (SpeechGuard) — https://www.usenix.org/conference/usenixsecurity25/presentation/zhang-jingmiao
- Cui et al., 2026 (CASA) — https://arxiv.org/abs/2611.11273
- Rahman et al., 2024 — https://arxiv.org/abs/2409.16106
- Roller et al., 2026 (DialogPII) — https://arxiv.org/abs/2606.30312
- Dao et al., 2025 (CallCenterEN) — https://arxiv.org/abs/2507.02958
- Meyer et al., 2023 (VoicePAT) — https://arxiv.org/abs/2309.08049

# Voice Privacy QA — v0.1

An offline-first prototype for redacting Vietnamese phone numbers from recordings. Its evaluation target is sensitive speech still audible in the exported audio, not transcript accuracy alone. The shipped tests use timestamped text and synthetic WAVs; real-speech performance is not yet measured.

Công cụ thử nghiệm chạy cục bộ: nhận câu tiếng Việt có mốc thời gian → gom nhóm chữ số → che số điện thoại trong WAV bằng cách thay mẫu âm thanh bằng im lặng → xuất vị trí cần kiểm tra, không xuất transcript hay giá trị nhận dạng. Đây là **preview cần người duyệt**, chưa dùng để phát hành audio thật.

## Học từ đâu

- [Cleanroom AI Audio PII Redaction](https://github.com/cleanroom-ai/audio-pii-redaction): đã có xử lý Whisper trong trình duyệt và che nhiều loại dữ liệu. “Chạy offline” không phải điểm mới của Voice Privacy QA.
- [Microsoft Presidio](https://github.com/microsoft/presidio): tách bộ nhận diện theo loại dữ liệu. v0.1 viết một bộ nhận diện nhỏ, chưa tích hợp Presidio.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): cung cấp mốc theo từ. Adapter chỉ nhận thư mục model CTranslate2 đã cài sẵn, yêu cầu có tokenizer cục bộ; không gửi bản ghi ra ngoài. Adapter chưa được chạy trong gói demo này.

## Chạy bản thử

Python 3.10+; bộ test và chế độ replay không cần cài thư viện. Chạy ở thư mục đã giải nén:

    python -m unittest -v
    python redact.py input.wav preview.wav --words words.json --report review.json

WAV phải là PCM 16-bit. JSON đầu vào là danh sách đối tượng `{"text":"không","start":0.6,"end":0.74,"confidence":0.95}`, thời gian tính bằng giây. Test tự tạo WAV bằng tín hiệu giả; không cần tải model. Muốn thử nhận dạng thật, cài faster-whisper và tải model riêng trước, rồi dùng `--model-dir` thay cho `--words`. Sau bước cài đặt, cần kiểm tra offline thực tế trước khi dùng bản ghi thật.

## Bước cải thiện có thể đo

Tập bản thu tự tạo/được đồng ý, dùng số hư cấu hoặc dữ liệu test. Tách người nói giữa tập chỉnh và tập đo. Bao gồm đọc từng chữ số, pha cách đọc và chữ số, +84, ngắt hơi, nhiễu, trường hợp không có PII. Ghi nhãn mốc âm thanh độc lập với ASR. So bộ dò chữ số thuần với bộ dò tiếng Việt trên cùng bản ghi. Báo tỷ lệ vùng nhạy cảm còn nghe được sau khi che (hai người nghe mù trên một mẫu), tỷ lệ che nhầm, thời lượng che thừa, và độ trễ. Những gì chưa có: kết quả trên giọng thật, email đánh vần, tên/địa chỉ, giao diện timeline, và khả năng đảm bảo ẩn danh. Không đưa dữ liệu nhạy cảm thật vào repo.


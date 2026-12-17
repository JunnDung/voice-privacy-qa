# Voice Privacy QA v0.3

Offline toolkit for redacting sensitive information in Vietnamese speech. It turns timestamped words into suggested masks, lets a person review the exact audio frames, and renders a separate WAV for sharing.

Công cụ chạy cục bộ để che thông tin nhạy cảm trong bản ghi tiếng Việt. **Vùng được đề xuất vẫn phải duyệt.** Bản kiểm thử hiện tại dùng dữ liệu tổng hợp; chưa đo chất lượng trên bản ghi có người nói và người nghe thật.

## Chạy thử trên Windows

Cần **Python 3.10+**, không cần cài gói ngoài hoặc tải mô hình cho các lệnh dưới đây. Chạy từ thư mục repo:

~~~powershell
python -m unittest discover -s . -p "test_*.py" -v
python redact.py demo demo_output
~~~

Mở `demo_output/synthetic_review.html` bằng trình duyệt. Nạp `synthetic_input.wav` và `synthetic_preview.wav` trong cùng thư mục. Đây là âm tổng hợp để thử luồng xử lý, không phải bản ghi tiếng Việt thật.

## Từ WAV đến bản xuất đã duyệt

1. **Tạo preview.** Dùng WAV PCM16 không nén. Với `--words`, JSON chứa danh sách từ như `{"text":"không","start":0.6,"end":0.74,"confidence":0.95}`, thời điểm tính bằng giây. Giữ tệp này và WAV trong thư mục `private/` đã tạo từ trước. Ví dụ chỉ bật detector số điện thoại:

   ~~~powershell
   python redact.py inspect private/input.wav
   python redact.py redact private/input.wav private/preview.wav --words private/words.json --entities phone --report private/review.json --review-html private/review.html
   ~~~

2. **Nghe và quyết định.** Mở `private/review.html`, nạp đúng hai WAV. Nghe cả phần ngoài vùng gắn cờ để phát hiện chỗ bỏ sót. Chọn **Mask** hoặc **Unmask** cho từng vùng, thêm vùng thủ công nếu cần, rồi xác nhận và lưu `decisions.json` vào `private/`. Nhãn Audacity chỉ dùng tham chiếu. Bản nghe mô phỏng giữ đúng mốc chỉnh nhưng âm thay thế chỉ gần đúng.

3. **Xuất.** Dùng WAV gốc, báo cáo và phiếu duyệt cùng phiên:

   ~~~powershell
   python redact.py finalize private/input.wav private/final.wav --review-report private/review.json --decisions private/decisions.json --report private/audit.json
   ~~~

   `finalize` kiểm tra SHA-256 của WAV, đối chiếu báo cáo và yêu cầu quyết định rõ cho mọi vùng. Thay đổi vùng hay khôi phục bản nháp cần xác nhận lại. File xuất dùng đúng các khung đã duyệt, không tính lại phần đệm. Cần nghe **WAV cuối** khi đánh giá khả năng còn nghe rõ dữ liệu nhạy cảm.

### Tùy chọn: nhận dạng giọng nói offline

Trên máy được phép kết nối, chuẩn bị Python, phụ thuộc `faster-whisper` (`python -m pip install -e ".[asr]"`), và một thư mục mô hình **CTranslate2 Whisper đã tải hoàn chỉnh**. Sau khi chuẩn bị xong, ngắt mạng và thay `--words` bằng `--model-dir`:

~~~powershell
python redact.py redact private/input.wav private/preview.wav --model-dir models/whisper-vi-ct2 --entities phone --report private/review.json --review-html private/review.html
~~~

Mã nạp mô hình dùng `local_files_only=True` và bật cờ offline. Repo không kèm mô hình. Việc tích hợp được thiết kế cho xử lý cục bộ; bản xác minh v0.3 bên dưới không dùng mô hình hay đo chất lượng nhận dạng.

### Phạm vi che

- Lõi theo quy tắc chuẩn hóa nhiều cách đọc số tiếng Việt, xử lý dấu ngập ngừng, một số biến thể vùng miền và đầu số quốc tế. Các detector khác thử nghiệm với căn cước, email, thẻ, OTP và tài khoản ngân hàng. Không dùng kết quả này để xác thực danh tính hay suy ra dữ liệu hoàn chỉnh.
- Chế độ `silence`, `beep` và `comfort_noise` thay mẫu PCM16 trên tất cả kênh trong vùng che. `--snap-to-silence` có thể mở rộng mép; cảnh báo năng lượng biên là gợi ý cho người duyệt, không kết luận lời nói còn nghe được.
- Có lệnh `batch` cho WAV và sidecar `*.words.json`. Đầu ra hàng loạt vẫn cần người duyệt từng clip; nên dùng thư mục đầu vào và đầu ra riêng.

## Đo đúng thứ cần đo

| Bước | Cách chạy |
| --- | --- |
| Tiền kiểm dataset | `python redact.py corpus-check examples/corpus.synthetic.json` |
| Mô phỏng che phủ theo mốc | `python redact.py eval --drift-sweep --wer-stress --snap-eval` |
| Hàng rào hồi quy benchmark | `python redact.py eval --gate` (thoát mã 2 nếu chỉ số synthetic xấu đi) |
| Kiểm chứng sau xuất (ASR round-trip) | `python redact.py verify-final private/final.wav --model-dir models/whisper-vi-ct2 --audit private/audit.json` — chỉ xuất số đếm, loại và mốc, không transcript; thoát mã 2 nếu nghi còn PII |
| Tạo, chấm phiếu kiểm nghe mù | `audit-form` và `audit-score --blind-key`; xem [hướng dẫn](docs/KIEM_NGHE_MU.md) |
| Khoảng bất định theo người nói | Bootstrap theo cụm, không coi nhiều vùng của cùng một người là độc lập. Không tính khoảng khi thiếu mã nhóm, dưới 20 nhóm hoặc dữ liệu suy biến. [Ví dụ tổng hợp](docs/KIEM_NGHE_MU.md#4-khoảng-bất-định-lấy-mẫu-lại-theo-người-nói) |

Tiền kiểm manifest giúp tách tập theo mã người nói khai báo, chặn trùng fingerprint khai báo và không gộp các nguồn bằng chứng. Nó không chứng thực danh tính, quyền dùng hoặc sự đồng thuận. `eval` đo che phủ theo thời điểm và kiểm tra năng lượng trên tín hiệu tổng hợp, không đo tai người có nhận ra chữ số. `verify-final` chạy lại ASR offline trên WAV đã xuất rồi chạy lại detector: đây chỉ là **proxy** phát hiện sớm, không thay thế kiểm nghe mù trên WAV cuối. Phiếu kiểm nghe chỉ lưu loại dấu và mốc thời gian, không ghi chữ số nghe được.

## Giới hạn và dữ liệu

- Chưa đo khả năng che số điện thoại nói tiếng Việt trên người nói có đồng thuận hoặc kiểm nghe mù với người thật. `0` lỗi trong fixture không có nghĩa rủi ro bằng không.
- Không ẩn danh giọng nói, không đảm bảo tìm hết PII trong nói chồng nhau hoặc khi ASR bỏ sót. Địa chỉ và tên riêng chỉ có detector thử nghiệm theo cụm từ gợi ý, **luôn ở mức `review` (không tự động che)** và chỉ bật khi chọn `--entities all+extended`; không hỗ trợ địa chỉ/tên tự do ngoài ngữ cảnh đó. Báo cáo kỹ thuật không chứa transcript theo thiết kế, nhưng **WAV preview/final vẫn có thể còn nội dung nhạy cảm**.
- Không commit bản ghi, tệp sidecar chứa transcript, khóa kiểm nghe, phiếu thật, credentials hay đầu ra. Các ví dụ JSON trong repo được tự tạo, không trích từ dữ liệu người dùng.

## Tài liệu

- [Kiến trúc và mô hình đe dọa](docs/ARCHITECTURE.md)
- [Chọn dataset tiếng Việt và lưu ý giấy phép](docs/DATASET_SELECTION_VI.md)
- [Thiết kế đánh giá và manifest](docs/EVALUATION_PROTOCOL.md)
- [Kiểm nghe mù và bootstrap theo người nói](docs/KIEM_NGHE_MU.md)
- [Dự án tương tự, nghiên cứu liên quan & bài học áp dụng](docs/RELATED_WORK.md)
- [Bằng chứng kiểm thử v0.3 và cách tái chạy](docs/VERIFICATION.md)

Tham khảo thiết kế: [Audio PII Redaction](https://github.com/cleanroom-ai/audio-pii-redaction) cho reviewer offline; [Microsoft Presidio](https://github.com/microsoft/presidio) cho tổ chức bộ nhận diện; [faster-whisper](https://github.com/SYSTRAN/faster-whisper) cho mốc từ. Quy trình duyệt theo frame, kiểm tra nguồn và giao thức đánh giá tiếng Việt được mô tả trong tài liệu của dự án.

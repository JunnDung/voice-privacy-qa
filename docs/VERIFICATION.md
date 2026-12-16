# Xác minh v0.3

Lần chạy tích hợp ngày 16/12/2026: **Windows, Python 3.14.7, Node.js 24.20.0 và Chrome 159 ở chế độ headless**. Các lệnh chạy trên mã nguồn và dữ liệu mẫu tự tạo. Không truy cập bản ghi cá nhân, không cài ASR/mô hình cho lần chạy này.

| Kiểm tra đã chạy | Kết quả |
| --- | --- |
| Full bộ test Python, gồm các test v0.1 đã có và hồi quy v0.3 | **75/75 qua**. |
| Smoke reviewer Chrome, từ nạp WAV đến xuất | Chặn WAV sai ngay cả khi dữ liệu PCM giống; không phát WAV gốc thay preview; không xuất khi vùng còn chờ; sửa/undo/import đều phải xác nhận lại. Phiếu xuất từ Chrome được CLI nhận, WAV cuối trùng từng byte với preview khi không đổi quyết định. |
| Benchmark mốc thời gian với drift/ASR stress/silence snap | Bộ đa thực thể che phủ theo mốc **32/32 vùng** trên **34 ca tổng hợp**. Đây không phải kết quả nghe. |
| Tiền kiểm corpus, kiểm nghe mù và bootstrap qua CLI | Manifest mẫu có 3 ca. Hai phiếu giả có kết quả 2/2 vùng mục tiêu được ít nhất một phiếu đánh dấu. Ví dụ bootstrap giả có 20 nhóm, 50/100 vùng và khoảng thăm dò 95% 25–70%. Các lệnh chấm này không mở WAV. |

## Tái chạy

~~~powershell
python -m unittest discover -s . -p "test_*.py" -v
python redact.py eval --drift-sweep --wer-stress --snap-eval
python redact.py corpus-check examples/corpus.synthetic.json
python redact.py audit-score examples/listening.synthetic/answers-a.json examples/listening.synthetic/answers-b.json --blind-key examples/listening.synthetic/key.json
python examples/speaker_bootstrap_demo.py private/bootstrap-demo
python redact.py audit-score private/bootstrap-demo/answers-a.json private/bootstrap-demo/answers-b.json --blind-key private/bootstrap-demo/key.json
~~~

Smoke trình duyệt tùy chọn cần Node.js 22+ và Chrome/Edge có sẵn. Truyền đường dẫn thực thi của Python và trình duyệt. Lệnh mở hồ sơ tạm và chỉ dùng WAV tổng hợp:

~~~powershell
node tests/browser_review_smoke.mjs "<python executable>" "<chrome-or-edge executable>"
~~~

GitHub Actions chạy test Python và các lệnh tổng hợp ở trên, không chạy mô hình ASR hay smoke trình duyệt này. Bộ benchmark và khoảng bất định từ ví dụ không chứng minh khả năng che dữ liệu giọng thật; cần bản ghi có quyền sử dụng, nhãn độc lập và kiểm nghe WAV cuối. Xem [quy trình đánh giá](EVALUATION_PROTOCOL.md) và [hướng dẫn kiểm nghe](KIEM_NGHE_MU.md).

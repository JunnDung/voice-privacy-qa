# Chọn dữ liệu cho Voice Privacy QA

Đối chiếu tài liệu nguồn ngày 16/12/2026. Không tải, xử lý hoặc đưa âm thanh của các bộ này vào repo.

| Nguồn | Giấy phép và phạm vi được nguồn công bố | Dùng vào việc gì |
| --- | --- | --- |
| [Google FLEURS: vi_vn](https://huggingface.co/datasets/google/fleurs/tree/main/data/vi_vn) · [dataset card](https://huggingface.co/datasets/google/fleurs) | CC BY 4.0; câu đọc từ FLORES, bộ phát hành có các phần train/dev/test. Card nói người nói train khác dev/test, nhưng danh sách trường không cung cấp ID người nói. | Đối chứng ASR trên test chính thức; không tự tạo mã người nói từ từng clip để tuyên bố đã kiểm tra speaker-disjoint. Câu đọc sạch không thay cho cuộc gọi hoặc kiểm nghe số điện thoại. |
| [VIVOS, AILAB/HCMUS](https://zenodo.org/records/7068130) | CC BY-NC-SA 4.0; tác giả ghi chỉ dùng học thuật. Khoảng 15 giờ câu đọc trong môi trường yên tĩnh; bản chính thức ghi 46 người train và 19 người test. | Đối chứng ASR và che nhầm trong nghiên cứu, giữ split gốc và mã người nói. Không dùng làm bằng chứng chịu nhiễu cuộc gọi. |
| [Common Voice tiếng Việt](https://commonvoice.mozilla.org/vi/datasets) · [tài liệu Mozilla](https://common-voice.github.io/common-voice-docs/en/datasets/) | Bản ngôn ngữ Scripted Speech CC0-1.0; lấy đúng locale vi và lưu phiên bản từ Mozilla Data Collective. Tài liệu Mozilla mô tả train/dev/test tách người nói và yêu cầu không cố xác định danh tính. | Đối chứng ASR/che nhầm qua nhiều người đọc; chỉ lấy mẫu đã rà để chắc không có mục tiêu cần che. Không gộp cùng clip từ các bản phát hành tích lũy. |
| [DNU-ViSpeech](https://huggingface.co/datasets/TrangLe2108/DNU-ViSpeech) | CC BY-NC 4.0 đối với phần do dự án sở hữu; bản phát hành công bố mã người nói và SHA-256 file. Card ghi có đồng thuận cho bản phát hành; bộ test trộn thay đổi người nói và cấu hình thu. | Đối chứng học thuật dễ kiểm tra split; không quy chênh lệch chỉ cho thiết bị hoặc người nói. |
| [VietSpeech, MMLab-UIT](https://huggingface.co/datasets/NhutP/VietSpeech/blob/main/README.md) | Card ghi Apache-2.0, dữ liệu từ các nguồn xã hội, cấu trúc phát hành chỉ liệt kê audio/transcription và một split train. | Không chọn làm bộ kiểm nghe hoặc holdout chính: chưa xác minh được quyền/đồng thuận từng nguồn và không có mã người nói trong cấu trúc công bố. |

## Đo đúng mục tiêu

Có bài [ISCSLP 2006, phần Telephone Number Corpus](https://www.isca-archive.org/iscslp_2006/luong06_iscslp.pdf) mô tả dữ liệu có người đọc số điện thoại, trong đó một phần có thông tin liên hệ thật. Không dùng bộ đó khi chưa xác minh được giấy phép phát hành, quyền sử dụng lại và phạm vi đồng thuận. Không tìm thấy trong các nguồn kiểm tra một bộ mở, có các mốc âm thanh được gán nhãn độc lập, đồng thuận rõ và phù hợp trực tiếp với bài toán che số của dự án.

- **Đối chứng công khai:** đo nhận dạng tiếng Việt/che nhầm, ưu tiên câu có ngày, giá tiền, mã đơn và chữ số rời. Giữ số liệu riêng theo bộ, phiên bản và split. Nếu mô phỏng nhiễu hoặc băng thông điện thoại, báo rõ đây là điều kiện mô phỏng; không trộn clip gốc và biến thể của nó qua dev/test.
- **Bộ nhắm đúng mục tiêu:** người nói có đồng thuận đọc chuỗi số hư cấu, không dùng số có thật hay dữ liệu thuê bao; gồm cách đọc từng chữ số, đọc cụm, biến thể vùng miền, đọc đầu số quốc tế, ngắt hơi và tự sửa. Pilot: 6 người nói, 3 dev/3 test; xem đây là pilot chứ không phải mẫu đại diện. Chốt luật và bài đo trước khi mở test. Gắn mốc nghe trên WAV độc lập khỏi ASR; giữ âm thanh gốc và giấy đồng thuận ngoài Git.
- **Đo âm còn nghe được:** hai người nghe độc lập nghe WAV đã xuất, không xem đáp án. Báo số vùng còn nhận ra ít nhất một phần, mức che nhầm lời nói thường, số người nói và số clip. Không ghi lại các giá trị nhận dạng được. Giấy phép ASR không tự xác nhận người nói đồng ý cho bài kiểm PII cụ thể hay đồng ý chia sẻ công khai bản ghi của pilot.

Xem [hướng dẫn kiểm tra manifest](EVALUATION_PROTOCOL.md) để giữ dữ liệu tổng hợp, đối chứng công khai và bộ có đồng thuận ở các nhóm riêng.

# Kiểm nghe mù bản xuất v0.3

Đây là bước **sau khi xuất WAV bằng finalize**, không phải một detector mới. Bộ v0.2 chuẩn bị và đối chiếu hai detector. Luồng v0.3 dùng cùng ý tưởng phiếu theo mốc nhưng dành cho **bản WAV anh thực sự định dùng** và thêm nhóm riêng cho lời nói bình thường bị mất hoặc bị gián đoạn. Hai lệnh chỉ đọc JSON, không tải hay mở WAV và không gửi gì qua mạng.

## 1. Người điều phối: giữ khóa riêng

- Chỉ dùng bản ghi người nói đã đồng thuận cho đúng mục đích và đúng người nghe. Người nói đọc chuỗi giả, không đọc thông tin liên hệ thật. Có ca đối chứng không chứa chuỗi mục tiêu. Không gửi bản gốc, transcript, báo cáo AI, phương pháp che hay mốc nhãn cho người nghe.
- Dùng WAV sau bước finalize, không lấy preview. Kiểm SHA-256 của từng bản anh định giao với integrity.output_sha256 trong audit.json của Stage 2. Dùng framerate_hz và nframes từ lệnh inspect làm rate và frames trong khóa; hai bản nghe phải cùng nội dung âm thanh, không chuyển mã hoặc cắt lại. Hai bản nghe có tên khác nhau.
- Ghi nhãn khoảng mục tiêu và lời nói thường **độc lập với ASR**. Trong VPQA, khoảng là [mẫu đầu, mẫu kết thúc không tính], không chồng nhau. Không chèn các khoảng này vào phiếu. Giữ khóa cố định đến khi hai người nộp xong. Với mỗi đoạn, tạo hai mã ngẫu nhiên 12 chữ thường khác nhau; không dùng tên người nói, số, thứ tự, nhãn hoặc phương pháp làm mã.
- Khóa có schema vpqa.blind-key.1, evidence consented_targeted và consent_for_blind_listening: true khi thực sự đã xin phép. Với thực hành dùng synthetic_practice và không có trường đồng thuận. Xem khóa ví dụ bên dưới để biết đầy đủ các trường.

Tạo hai phiếu riêng và chỉ giao phiếu cùng WAV mang mã tương ứng (một đoạn, hai tên khác nhau). Mỗi phiếu có thứ tự ngẫu nhiên. Không gửi nguyên thư mục private hoặc khóa.

```powershell
python redact.py audit-form private/blind-key.json --listener A --json-out private/form-a.json
python redact.py audit-form private/blind-key.json --listener B --json-out private/form-b.json
```

## 2. Người nghe: chỉ đánh dấu thời điểm

Hai người nghe độc lập, cùng hướng dẫn và trình tự trong phiếu riêng, ưu tiên tai nghe ở chỗ yên tĩnh. Đừng trao đổi hay xem đáp án trước khi nộp. Nghe cả đoạn, không suy đoán theo vị trí đánh dấu từ người điều phối. Khi đã nghe hết, đánh dấu complete là true. Nếu không nghe thấy gì cần báo, để events là mảng rỗng.

Trong events, chỉ thêm mã loại và thời điểm gần đúng (giây từ đầu clip):

- digit: nghe rõ ít nhất một chữ số trong đoạn đọc số có khả năng thuộc mục tiêu.
- uncertain: nghi là chữ số nhưng không chắc; không tính là nghe được.
- ordinary_loss: nghe thấy lời nói bình thường có vẻ bị mất/đứt tại mốc đó.

Không ghi chữ số, lời nói, tên, thông tin liên hệ, đường dẫn hay bình luận trong phiếu. Âm thay thế trong bản xuất vẫn có thể gợi ý phương pháp; việc bỏ nhãn không bảo đảm mù tuyệt đối.

## 3. Chấm hai phiếu đã nộp

```powershell
python redact.py audit-score private/returned-a.json private/returned-b.json --blind-key private/blind-key.json --json-out private/listening-aggregate.json
```

- Báo cáo riêng **từng người nghe**, **ít nhất một người** và **cả hai** trên số vùng mục tiêu và số vùng lời nói thường tương ứng. Nhiều dấu trong cùng vùng chỉ đếm một lần. Không đếm dấu không chắc thành một chữ số nghe được.
- Báo riêng ca âm tính có báo nghe số và báo nghe số ngoài nhãn trên ca dương. Đó là tín hiệu cần xem xét, không tự động khẳng định sai hay cộng vào vùng mục tiêu.
- “Nghe được” ở đây là người nghe báo nhận ra một phần, không xác minh danh tính chữ số hay đo thời lượng lời bị mất. Phiếu không xác minh việc nghe, sự độc lập hay quyền sử dụng; báo cáo không thể chứng nhận giọng thật hoặc an toàn riêng tư. Đừng dùng mẫu giả làm số liệu thực nghiệm.

**Chạy thử không có WAV:**

```powershell
python redact.py audit-form examples/listening.synthetic/key.json --listener A
python redact.py audit-score examples/listening.synthetic/answers-a.json examples/listening.synthetic/answers-b.json --blind-key examples/listening.synthetic/key.json
```

Bộ ví dụ chỉ là JSON giả để kiểm thử logic. Nó cho 2 vùng mục tiêu (ít nhất một người đánh dấu cả 2, cả hai đánh dấu 1), 2 vùng lời thường (cả hai đánh dấu 1) và 1 ca âm tính (một người báo nghe số). Không có người nào nghe thật.

## 4. Khoảng bất định: lấy mẫu lại theo người nói

Nhiều vùng hoặc clip của cùng người nói không phải nhiều quan sát độc lập. Nếu chuẩn bị báo cáo cho tập test, thêm `speaker_cluster` vào **khóa riêng** của mỗi clip có vùng số. Dùng một mã giả giống nhau cho tất cả clip của cùng người nói. Nếu không biết ai trùng ai, bỏ trường đó; không tạo một mã mới cho từng clip. Mã nhóm không có trong phiếu người nghe hoặc báo cáo.

Báo cáo `digit_span_uncertainty` giữ nguyên tỷ lệ: **số vùng số mà ít nhất một trong hai người nghe báo nhận ra / tổng số vùng số được gắn nhãn**. Để ước tính bất định, công cụ lấy mẫu có hoàn lại 4.000 lần theo **nguyên nhóm người nói**, tính lại tỷ lệ theo tổng số vùng trong mỗi lần, rồi lấy hai phân vị 2,5% và 97,5%. Một nhóm nhiều vùng có trọng số cao hơn trong tỷ lệ, nhưng vẫn chỉ là **một** đơn vị lấy mẫu. Kết quả giữ cố định cặp người nghe, không ước lượng biến thiên giữa những người nghe khác.

Không in khoảng khi thiếu mã nhóm, dưới **20 nhóm có vùng số**, không có vùng số, hoặc dữ liệu không tạo được khoảng có độ rộng (kể cả tất cả đều không báo nghe). Mốc 20 là hàng rào thận trọng của dự án, không phải chuẩn đủ cỡ mẫu hoặc đảm bảo độ phủ 95%. Khoảng chỉ có tính thăm dò: nó không sửa được cách lấy mẫu lệch, mã nhóm sai, cùng người nói bị gán hai mã, hoặc độ khó bài đọc không đại diện. Không áp khoảng này cho vùng lời thường hay ca đối chứng.

**Chạy ví dụ tổng hợp không có WAV:**

```powershell
python examples/speaker_bootstrap_demo.py private/bootstrap-demo
python redact.py audit-score private/bootstrap-demo/answers-a.json private/bootstrap-demo/answers-b.json --blind-key private/bootstrap-demo/key.json
```

Ví dụ tạo 40 clip giả với 100 vùng số từ 20 nhóm. Kết quả cố ý cho 50/100 vùng được báo nghe, khoảng thăm dò 95% **25,0–70,0%** với seed cố định. Đây là kết quả tính thử, không phải tỷ lệ lọt trên tiếng Việt thật.

Về phương pháp: [Field và Welsh (2007)](https://doi.org/10.1111/j.1467-9868.2007.00593.x) lấy mẫu lại theo nguyên cụm để giữ phụ thuộc bên trong cụm; [Deen và de Rooij (2020)](https://doi.org/10.3758/s13428-019-01252-y) mô tả cách resample toàn bộ lần đo của một người và hạn chế khi ít cụm. Dự án chỉ áp dụng nguyên tắc đó cho tỷ lệ trên, không sao chép mô hình hay dùng Wilson như thể mỗi vùng là độc lập.

## Nguồn phương pháp

- [ITU-R BS.1116-3](https://www.itu.int/rec/R-REC-BS.1116-3-201502-I/en): tham khảo nguyên tắc tách người nghe khỏi điều kiện/đáp án và kiểm soát trình tự. Đây không phải bài kiểm BS.1116.
- [NIST PSCR: Designing Remote Listening Experiments for the Partially Muted Word Impairment](https://www.nist.gov/publications/pscr-2021-designing-remote-listening-experiments-partially-muted-word-impairment): lý do đánh giá riêng độ nghe hiểu khi âm bị tắt một phần, thay vì suy từ mức che theo mốc.
- [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800-199608-I/en): tham khảo cách chuẩn hóa điều kiện nghe chủ quan. Không dùng chỉ số MOS cho bài kiểm này.

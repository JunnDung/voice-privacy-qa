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

## Cập nhật sau rà soát 16/12/2026

- Bổ sung 16 test hồi quy (`tests/test_leak_probe.py`, `tests/test_cli_hardening.py`) cho leak probe, regression gate và đường lỗi CLI: tổng **91/91 qua** (Windows, Python 3.13.14).
- Thêm lệnh `verify-final` (ASR round-trip leak probe, zero-transcript) và `eval --gate` (regression gate cho benchmark tổng hợp).
- CI thêm job `lint` (ruff), `package` (build wheel + kiểm `review_ui.js`), `browser-smoke` (Chrome headless); `eval` trong CI chạy kèm `--gate`.
- Đã chạy lại tại chỗ: `eval --gate` PASS, smoke trình duyệt (Edge headless) PASS, `ruff check` 0 lỗi.
- Xem [RELATED_WORK.md](RELATED_WORK.md) cho nguồn gốc các cải tiến này.

## Cập nhật sau rà soát 16/12/2026 (đợt 2 — độ chính xác & tốc độ)

**Độ chính xác**

- Mở rộng ngữ cảnh: OTP thêm `mã xác minh`, `mã kích hoạt`, `mã khôi phục`, `mã đặt lại`, `mã đăng nhập`, `smart otp`; tài khoản ngân hàng thêm tên ngân hàng phổ biến (`vietcombank`, `techcombank`, `bidv`, …), `ngân hàng`, `chuyển tiền`, `tài khoản thụ hưởng`; email thêm nhiều TLD (`online`, `site`, `tech`, `store`, …) và domain trường/đại học Việt Nam (`hcmut`, `neu`, `ueh`, …).
- Thẻ thanh toán có tiền tố mạng hợp lệ + ngữ cảnh nhưng **trượt Luhn** (thường do ASR đọc sai 1 chữ số) trước đây bị bỏ qua → nay gắn cờ `review` (`card_prefix_context_non_luhn`), không tự che.
- Thêm detector **địa chỉ** (`address`, opt-in trong `all+extended`): chỉ gắn cờ `review` sau cụm từ gợi ý (`địa chỉ`, `nơi ở`, `chỗ ở`, `nhà ở`), không bao giờ tự động che; không bắt nhầm "địa chỉ email".
- Bộ corpus tổng hợp: **34 → 37 ca**, **32 → 35 span** (thêm `syn_bank_02`, `syn_otp_02`, `syn_email_04`); vẫn **100% full-coverage recall**, **0 FP**, `eval --gate` PASS.

**Tốc độ** (`python examples/audio_benchmark.py --seconds 30 --rate 16000`, mono, 10 vùng che, Python 3.13, Windows)

| Giai đoạn | Trước (ms) | Sau (ms) | Nhanh hơn | Hệ số thời gian thực |
| --- | ---: | ---: | ---: | ---: |
| `mask_pcm16` silence + fade 10ms | 12.1 | 2.9 | ~4.2× | ~10.400× |
| `mask_pcm16` beep + fade 10ms | 118.0 | 57.1 | ~2.1× | ~525× |
| `mask_pcm16` comfort_noise + fade 10ms | 204.2 | 135.1 | ~1.5× | ~222× |
| `mask_pcm16` silence + snap-to-silence | 28.3 | 28.2 | ~1.0× | ~1.065× |
| `analyze_audio_masking` (beep) | 51.1 | ~55 | ~1.0× (nhiễu đo) | ~540× |
| `inspect_wav` | 122.5 | 107.6 | ~1.1× | ~279× |

Thay đổi kỹ thuật: tính beep một lần cho cả kênh (thay vì gọi `_apply_edge_envelope` mỗi mẫu), gom pha trộn kênh bằng gán lát cắt `array` có bước nhảy, thay vòng lặp zero từng mẫu bằng gán khối `array("h", bytes(...))`, kiểm tra zero bằng `bytes.strip(b"\x00")`, dùng `math.sumprod` (Python 3.12+, có fallback) cho RMS/tương quan, đếm mẫu clip bằng `array.count`.

Ghi chú: `analyze_audio_masking` và `inspect_wav` gần như không đổi vì chi phí chính là tính RMS từng khung 40ms bằng Python thuần (trần ~45µs/khung 640 mẫu trên máy đo); muốn nhanh hơn nữa cần numpy/extension — xem mục 4 của [RELATED_WORK.md](RELATED_WORK.md).

**Kiểm thử**: **102/102 qua** (thêm 11 test: `tests/test_accuracy_improvements.py`, `tests/test_audio_optimizations.py`); smoke trình duyệt PASS; `ruff check` 0 lỗi.

## Cập nhật sau rà soát 16/12/2026 (đợt 3 — hoàn thiện cấu trúc & độ ổn định)

**Cấu trúc mã nguồn**

- `voice_privacy_qa/detectors.py` (1769 dòng) → gói `voice_privacy_qa/detectors/` gồm `core.py` (context, protocol, `_Candidate`), `phone.py`, `cards.py`, `email.py`, `names.py`, `api.py` (`DETECTOR_REGISTRY`, resolution) và `__init__.py` re-export nguyên API cũ — không phá vỡ import hiện có.
- `voice_privacy_qa/qa_eval.py` (1112 dòng) → gói `voice_privacy_qa/qa_eval/` gồm `models.py`, `metrics.py`, `evaluator.py`, `corpus.py`, `benchmarks.py`, `reporting.py`, `blind_audit_metrics.py`, `__init__.py`.
- `review.py` tách template HTML ra `review_template.html` (đọc bằng `importlib.resources`, khai báo trong `package-data` của `pyproject.toml`).
- Tương đương hành vi: đã đối chiếu trước/sau khi tách — `eval --gate`, snap A/B, WER stress, drift sweep và corpus cho kết quả trùng nhau (chỉ khác các trường thời gian).

**Độ ổn định & xử lý lỗi**

- `cli.py`: kiểm tra sớm các tùy chọn số của Stage 1 (`_validate_render_numeric_options`: `--pad`, `--pad-before/after`, `--fade-ms`, `--max-gap`, `--review-join-gap`, `--low-confidence`, `--max-snap-ms`) — từ chối NaN/inf/âm/ngoài [0,1] với exit code 2 và thông báo sạch, không traceback; `batch` kiểm tra trước khi tạo thư mục đầu ra nên lỗi không để lại thư mục rỗng.
- `batch`: pre-flight toàn bộ WAV + sidecar trước khi ghi bất kỳ file nào (fail-closed).
- `audio.inspect_wav`: báo cáo các RIFF chunk phi-audio (`LIST`, `INFO`, `bext`, …) qua `metadata_chunk_ids` / `has_metadata_chunks` / `metadata_hint` mà không chép nội dung tag; bắt thêm `struct.error`/`EOFError` khi WAV cắt cụt.
- `privacy_guard`: quét cả khóa dict (`FORBIDDEN_KEYS`) và bổ sung khóa hash hợp lệ (`input_sha256`, `output_sha256`, `decisions_sha256`, …).

**Kiểm thử**: **105/105 qua** (thêm 3 test hồi quy trong `tests/test_cli_hardening.py`: kiểm tra số của `batch`/`redact`, báo cáo metadata chunk); `ruff check` 0 lỗi; wheel build chứa đủ hai gói mới + `review_template.html`; `eval --gate` PASS.

## Cập nhật sau rà soát 16/12/2026 (đợt 4 — hoàn thiện biên & tách CLI)

**Lỗi tiềm ẩn đã sửa**

- `parse_words_json` trước đây gọi `float()` trực tiếp: giá trị JSON `null`/`true`/`{}` ở trường `start`/`end`/`confidence` gây `TypeError` lọt ra traceback (exit 1) ở `redact`/`batch`. Nay chuyển thành `ValueError` có chỉ số từ, CLI bắt và thoát mã 2 sạch; `text` không phải chuỗi cũng bị từ chối.
- `RedactionConfig`, `Finding`, `ReviewDecision` trước đây chấp nhận NaN/inf qua API Python (CLI đã chặn nhưng API thư viện thì không): ví dụ `RedactionConfig(max_gap=float("nan"))` tạo được config. Nay mọi trường số đều qua kiểm tra finite + kiểu (`bool` bị loại), kèm kiểm tra `context_window_words` nguyên dương.
- `audio.mask_pcm16` / `render_frame_mask` chấp nhận `beep_freq_hz`, `beep_dbfs`, `noise_dbfs`, `fade_ms`, `pad`, `max_snap_ms` là NaN/inf → lỗi muộn `ValueError: cannot convert float NaN to integer` hoặc âm thầm bỏ qua fade. Nay validate ngay ranh giới audio bằng `_validate_render_options`.

**Cấu trúc**

- `voice_privacy_qa/cli.py` (975 dòng) → gói `voice_privacy_qa/cli/`: `options.py` (flag schema dùng chung + `_validate_render_numeric_options`), `stage1.py`, `commands.py`, `batch.py` (batch/demo), `parser.py` (parser + dispatcher), `__init__.py` re-export toàn bộ tên cũ. Đã so sánh **12/12 đầu ra `--help`** (root + 11 subcommand) trùng byte-for-byte trước/sau khi tách; `main`, `build_parser`, `run_redact_stage` và mọi hàm `_run_*` vẫn import được như cũ.

**Kiểm thử**: **114/114 qua** (thêm 9 test `tests/test_round4_hardening.py`); `eval --gate` PASS; `corpus-check` PASS; smoke trình duyệt Edge headless PASS; wheel build (sau khi dọn `build/` cũ) chứa đủ 6 module CLI mới, không còn `cli.py` legacy. `ruff` không có bản cài local → dùng kiểm tra AST: không còn import thừa mới.

## Rà soát lỗi cuối cùng (16/12/2026)

**Lỗi đã xác nhận và sửa**

- `redact --beep-freq 0`, `--noise-dbfs 5`, `--beep-dbfs 2` gây `ValueError` lọt traceback (exit 1) vì validation mới ở `RedactionConfig` chạy sau argparse. `_validate_render_numeric_options` nay kiểm tra cả beep frequency (>0), beep/noise dBFS (≤0), dùng `getattr` với default để tái dùng cho `verify-final`.
- `verify-final --pad -1`, `--max-gap nan`, `--low-confidence 2` cũng lọt traceback; giờ dùng chung validator ở trên và bọc thêm `RedactionConfig` trong `try/except ValueError`.
- `inspect` báo `valid_wav: true` / exit 0 cho WAV bị cụt payload mà `redact` sau đó từ chối. `inspect_wav` giờ kiểm tra `len(raw) == nframes * channels * sampwidth`, trả `error` + `conversion_hint`, và CLI exit 2.
- `privacy_guard` bỏ qua giá trị `set`/`frozenset`/`bytes` → PII có thể lọt qua nếu payload chứa kiểu này. Giờ quét cả collection lẫn bytes (decode UTF-8; bytes nhị phân bị từ chối).
- Xóa item trùng trong `EMAIL_STOP_WORDS`; dọn 2 import thừa trong test.

**Kiểm chứng**: **120/120 test OK** (thêm `tests/test_bug_sweep.py`, 6 test); `ruff check .` All checks passed; `eval --gate` PASS; smoke Edge headless PASS; wheel 41 file (không còn module legacy). Các lệnh `inspect`, `audit-form`, `audit-score`, `finalize`, `corpus-check`, `review-ui` với JSON hỏng/file thiếu đều thoát mã 2, không traceback.

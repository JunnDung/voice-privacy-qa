"""Local Vietnamese WAV review. Audio stays in memory until explicit export."""
import argparse
from array import array
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import redact
from review_session import DRAFT_SUFFIX, DraftError, DraftSourceMismatch, analyze, restore_draft, wav_bytes


LABELS = {
    "low": "Đã che · Độ tin cậy thấp",
    "auto": "Đã che · Tự động",
    "manual": "Đã che · Thủ công",
    "suspect": "Chưa che · Cần quyết định",
}
DRAFT_FILETYPES = [("Nháp Voice Privacy QA", "*" + DRAFT_SUFFIX)]
WAV_FILETYPES = [("WAV PCM", "*.wav")]
BG = "#eef3f6"
INK = "#142f43"
MUTED = "#4b6476"
TEAL = "#04766b"
WARN = "#a34311"


def peaks(raw, channels, columns=1500):
    """Absolute peak across every channel in each display column."""
    samples = array("h", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    frames = len(samples) // channels
    columns = min(columns, frames)
    values = []
    for i in range(columns):
        start = (i * frames // columns) * channels
        end = ((i + 1) * frames // columns) * channels
        part = samples[start:end]
        values.append(max(abs(min(part)), max(part)))
    return values


def load_worker(outbox, token, source, model, words):
    # No Tk access from worker threads; errors never echo file contents or paths.
    try:
        session = analyze(source, model_dir=model, words_path=words, allow_manual_fallback=True)
        points = peaks(session.original, session.params.nchannels)
        outbox.put(("load", token, session, points))
    except Exception:
        outbox.put(("load", token, None, None))


def draft_worker(outbox, token, draft_path, wav_path):
    try:
        session = restore_draft(draft_path, wav_path)
        points = peaks(session.original, session.params.nchannels)
        outbox.put(("draft", token, session, points, None))
    except DraftSourceMismatch:
        outbox.put(("draft", token, None, None, "wrong_wav"))
    except redact.InputError:
        outbox.put(("draft", token, None, None, "invalid_wav"))
    except (DraftError, OSError, ValueError, RuntimeError):
        outbox.put(("draft", token, None, None, "invalid_draft"))


class Player:
    """No audio filenames on subprocess command lines, no temporary playback files."""
    def __init__(self, outbox):
        self.outbox = outbox
        self.token = 0
        self.process = None
        self.native_active = False

    def stop(self):
        self.token += 1
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.terminate()
            except OSError:
                pass
        self.process = None
        if self.native_active:
            import winsound
            self.native_active = False
            try:
                winsound.PlaySound(None, 0)
            except RuntimeError:
                pass

    def play(self, audio):
        self.stop()
        token = self.token
        if sys.platform == "win32":
            self.native_active = True

            def play_audio():
                import winsound
                if token == self.token:
                    winsound.PlaySound(audio, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
                return True
        else:
            process = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-hide_banner", "-loglevel", "error",
                 "-nostats", "-f", "wav", "-i", "pipe:0"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            )
            self.process = process

            def play_audio():
                _, error = process.communicate(audio)
                return not error and process.returncode == 0

        def run():
            try:
                ok = play_audio()
            except (OSError, RuntimeError):
                ok = False
            self.outbox.put(("play", token, ok))

        Thread(target=run, daemon=True).start()


class ReviewApp:
    def __init__(self, root, model_dir, words_path=None):
        self.root = root
        self.model_dir = model_dir
        self.words_path = words_path
        self.session = None
        self.points = []
        self.pending_draft = False
        self.saved_regions = ()
        self.outbox = Queue()
        self.generation = 0
        self.player = Player(self.outbox)
        self.play_interval = None
        self.current = None
        self.filling = self.dirty = False
        self.drag = None
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.confirmed = tk.BooleanVar()
        self.only_region = tk.BooleanVar()
        root.title("Voice Privacy QA  ·  Duyệt bản ghi")
        root.geometry("980x650")
        root.minsize(840, 600)
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.on_error
        self.build()
        for variable in (self.start, self.end):
            variable.trace_add("write", self.on_edit)
        root.bind("<Control-o>", lambda _: self.choose())
        root.bind("<Control-r>", lambda _: self.choose_draft())
        root.bind("<Control-Shift-S>", lambda _: self.save_draft())
        root.bind("<Escape>", lambda _: self.stop())
        root.bind("<Control-s>", lambda _: self.export())
        self.sync()
        self.root.after(60, self.poll)

    def on_error(self, *_):
        self.revoke()
        self.message("Không thể hoàn tất thao tác. Kiểm tra lại bản ghi.", True)

    def build(self):
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Arial", 11))
        style.configure("Treeview", rowheight=30, background="white", fieldbackground="white",
                        foreground=INK, borderwidth=0)
        style.map("Treeview", background=[("selected", "#d7f2ee")], foreground=[("selected", INK)])
        style.configure("TButton", padding=(9, 7), foreground=INK, background="white")
        style.configure("Primary.TButton", foreground="white", background=TEAL)
        style.map("Primary.TButton", background=[("disabled", "#c1d0d7"), ("active", "#035e57")],
                  foreground=[("disabled", "#486170")])
        style.configure("TCheckbutton", background=BG, foreground=INK)
        outer = tk.Frame(self.root, bg=BG, padx=22, pady=16)
        outer.pack(fill="both", expand=True)

        def row(parent=outer, **pack):
            frame = tk.Frame(parent, bg=BG)
            frame.pack(fill="x", **pack)
            return frame

        def label(parent, text, size=11, color=INK):
            return tk.Label(parent, text=text, fg=color, bg=BG, anchor="w",
                            font=("Arial", size, "bold" if size > 11 else "normal"))

        def button(parent, text, command, primary=False):
            return ttk.Button(parent, text=text, command=command,
                              style="Primary.TButton" if primary else "TButton")

        header = row()
        label(header, "Voice Privacy QA", 18).pack(side="left")
        label(header, "PHÁT LẠI MỐC TỪ" if self.words_path else
              ("NGOẠI TUYẾN" if self.model_dir else "DUYỆT THỦ CÔNG"),
              10, TEAL).pack(side="left", padx=14)
        self.open_btn = button(header, "Mở WAV…   Ctrl+O", self.choose, True)
        self.open_btn.pack(side="right")
        self.load_draft_btn = button(header, "Mở nháp…", self.choose_draft)
        self.save_draft_btn = button(header, "Lưu nháp…", self.save_draft)
        self.load_draft_btn.pack(side="right", padx=(5, 6))
        self.save_draft_btn.pack(side="right")
        self.meta = label(outer, "Chọn tệp WAV PCM 16-bit để bắt đầu.", 11, MUTED)
        self.meta.pack(fill="x", pady=(6, 8))
        self.wave = tk.Canvas(outer, background=INK, highlightthickness=0, height=135)
        self.wave.pack(fill="x")
        self.wave.bind("<Configure>", lambda _: self.draw())
        self.wave.bind("<Button-1>", self.drag_start)
        self.wave.bind("<B1-Motion>", self.drag_move)
        self.wave.bind("<ButtonRelease-1>", self.drag_end)

        transport = row(pady=(9, 7))
        self.original_btn = button(transport, "Nghe bản gốc", lambda: self.play(False))
        self.preview_btn = button(transport, "Nghe bản che", lambda: self.play(True))
        self.stop_btn = button(transport, "Dừng   Esc", self.stop)
        for control in (self.original_btn, self.preview_btn, self.stop_btn):
            control.pack(side="left", padx=(0, 7))
        self.region_btn = ttk.Checkbutton(transport, text="Chỉ vùng chọn ±0,5 giây",
                                          variable=self.only_region)
        self.region_btn.pack(side="right")
        self.summary = label(outer, "Vùng cần duyệt", 12)
        self.summary.pack(fill="x", pady=(3, 6))

        body = tk.Frame(outer, bg=BG)
        body.pack(fill="both", expand=True)
        editor = tk.Frame(body, bg=BG)
        editor.pack(side="right", fill="y", padx=(14, 0))
        fields = row(editor)
        self.fields = []
        for title, value in (("Bắt đầu (s)", self.start), ("Kết thúc (s)", self.end)):
            col = tk.Frame(fields, bg=BG)
            col.pack(side="left", padx=4)
            label(col, title, 10, MUTED).pack(fill="x")
            entry = ttk.Entry(col, width=14, textvariable=value)
            entry.pack(fill="x", ipady=3)
            self.fields.append(entry)
        actions = row(editor, pady=(10, 6))
        self.add_btn = button(actions, "Thêm vùng che", lambda: self.save_range(True))
        self.edit_btn = button(actions, "Áp dụng", lambda: self.save_range(False), True)
        self.add_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.edit_btn.pack(side="left", expand=True, fill="x")
        secondary = row(editor)
        self.remove_btn = button(secondary, "Bỏ vùng", self.remove)
        self.undo_btn = button(secondary, "Hủy sửa", self.discard)
        self.remove_btn.pack(side="left", expand=True, fill="x", padx=(0, 5))
        self.undo_btn.pack(side="left", expand=True, fill="x")
        label(editor, "Kéo trên sóng hoặc nhập giây.\nMốc áp dụng không cộng đệm.", 10, MUTED
              ).pack(fill="x", pady=(5, 0))

        self.tree = ttk.Treeview(body, columns=("kind", "start", "end"), selectmode="browse",
                                 show="headings", height=4)
        for key, title, size in (("kind", "Trạng thái", 225), ("start", "Từ (s)", 86),
                                 ("end", "Đến (s)", 86)):
            self.tree.heading(key, text=title, anchor="w")
            self.tree.column(key, width=size, minwidth=size, stretch=True)
        self.tree.tag_configure("low", foreground=WARN)
        self.tree.tag_configure("suspect", foreground=WARN, background="#fff0dc")
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self.select)
        self.tree.bind("<Delete>", lambda _: self.remove())
        self.status = label(outer, "Không thấy số không có nghĩa là an toàn. Hãy nghe toàn bộ bản che.",
                            10, MUTED)
        self.status.pack(fill="x", pady=(10, 7))
        bottom = row()
        self.consent = ttk.Checkbutton(bottom, variable=self.confirmed, command=self.confirm,
                                       text="Tôi đã nghe và duyệt bản che hiện tại.")
        self.consent.pack(side="left")
        self.export_btn = button(bottom, "Xuất WAV đã duyệt…   Ctrl+S", self.export, True)
        self.export_btn.pack(side="right")

    def message(self, text, error=False):
        self.status.configure(text=text, fg=WARN if error else MUTED)

    def allow_discard(self):
        if not self.session or (not self.dirty and self.session.regions == self.saved_regions):
            return True
        return messagebox.askyesno(
            "Rời bản đang duyệt?",
            "Có thay đổi chưa được lưu. Bỏ thay đổi và tiếp tục?",
            parent=self.root,
        )

    def choose(self):
        if self.pending_draft:
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=WAV_FILETYPES)
        if not path:
            return
        words = None
        if self.words_path is not None:
            words = filedialog.askopenfilename(title="Mốc từ của bản ghi này",
                                               filetypes=[("JSON", "*.json")])
            if not words:
                return
        if self.allow_discard():
            self.load(path, words)

    def choose_draft(self):
        if self.pending_draft:
            return
        draft_path = filedialog.askopenfilename(
            parent=self.root, title="Mở bản nháp cục bộ", filetypes=DRAFT_FILETYPES)
        if not draft_path:
            return
        wav_path = filedialog.askopenfilename(
            parent=self.root, title="Chọn đúng WAV gốc của bản nháp", filetypes=WAV_FILETYPES)
        if wav_path and self.allow_discard():
            self.load_draft(draft_path, wav_path)

    def load_draft(self, draft_path, wav_path):
        if self.pending_draft:
            return
        self.stop()
        self.revoke()
        self.generation += 1
        self.pending_draft = True
        self.drag = None
        self.wave.delete("drag")
        self.sync()
        self.message("Đang kiểm tra bản nháp với WAV gốc…")
        Thread(target=draft_worker, args=(self.outbox, self.generation, draft_path, wav_path),
               daemon=True).start()

    def save_draft(self):
        """Save only applied range edits; do not store in-progress field values."""
        s = self.session
        if self.pending_draft or not s or self.dirty:
            return
        dest = filedialog.asksaveasfilename(
            parent=self.root, title="Lưu bản nháp cục bộ", initialfile="review" + DRAFT_SUFFIX,
            defaultextension=DRAFT_SUFFIX, filetypes=DRAFT_FILETYPES, confirmoverwrite=False)
        if not dest or self.pending_draft or self.session is not s or self.dirty:
            return
        try:
            s.save_draft(dest)
        except FileExistsError:
            self.message("Tên nháp đã có. Chọn tên mới để không ghi đè.", True)
        except (DraftError, OSError, RuntimeError):
            self.message("Không thể lưu nháp. Chọn tệp .vpqa-draft.json mới trên ổ đĩa cục bộ.", True)
        else:
            self.saved_regions = s.regions
            self.message("Đã lưu nháp cục bộ. Khi mở lại, hãy nghe bản che và xác nhận lại.")

    def install_session(self, session, points, *, draft=False):
        self.session, self.points = session, points
        if not session:
            self.saved_regions = ()
            self.meta.configure(text="Chưa mở được bản ghi.")
            self.message("Kiểm tra WAV PCM 16-bit (tối đa 64 MiB), model cục bộ hoặc mốc từ.", True)
            return
        self.saved_regions = session.regions
        p = session.params
        label = "NHÁP" if draft else "WAV"
        self.meta.configure(text=f"{label}   /   {p.nframes / p.framerate:.3f} giây   /   "
                                 f"{p.framerate} Hz   /   {p.nchannels} kênh")
        self.refresh(0 if self.session.regions else None)
        if draft:
            self.message("Đã mở nháp. Hãy nghe bản che và xác nhận lại trước khi xuất.")
        elif session.analysis == "manual":
            self.message("Chế độ thủ công không dò số. Hãy nghe toàn bộ và tự thêm vùng che.", True)
        elif session.analysis == "failed":
            self.message("Không phân tích được. Chưa có vùng tự động; hãy nghe toàn bộ và tự đánh dấu.", True)
        else:
            self.message("Vùng tự động đã gồm đệm. Hãy nghe toàn bộ bản che trước khi xác nhận.")

    def load(self, path, words=None):
        if self.pending_draft:
            return
        self.stop()
        self.generation += 1
        self.session = None
        self.points = []
        self.drag = None
        self.refresh()
        self.meta.configure(text="Đang phân tích trên máy…")
        self.message("Chưa thể xuất khi chưa duyệt.")
        Thread(target=load_worker, args=(self.outbox, self.generation, path, self.model_dir, words),
               daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, token, *data = self.outbox.get_nowait()
                if kind == "load" and token == self.generation:
                    self.install_session(*data)
                elif kind == "draft" and token == self.generation and self.pending_draft:
                    session, points, error = data
                    self.pending_draft = False
                    if session is not None:
                        self.install_session(session, points, draft=True)
                    else:
                        self.sync()
                        self.message({
                            "wrong_wav": "WAV đã chọn không khớp với nháp. Chọn lại đúng WAV gốc.",
                            "invalid_wav": "Không đọc được WAV gốc (PCM 16-bit, tối đa 64 MiB).",
                            "invalid_draft": "Nháp không đọc được hoặc đã hỏng. Bản đang duyệt không đổi.",
                        }[error], True)
                elif kind == "play" and token == self.player.token:
                    self.play_interval = None
                    self.sync()
                    self.draw()
                    if not data[0]:
                        self.message("Không phát được. Kiểm tra thiết bị âm thanh và ffplay ngoài Windows.", True)
        except Empty:
            pass
        if self.play_interval:
            self.playhead()
        self.root.after(60, self.poll)

    def sync(self):
        ready = self.session is not None and not self.pending_draft
        selected = ready and self.current is not None
        for widget, enabled in (
            (self.open_btn, not self.pending_draft), (self.load_draft_btn, not self.pending_draft),
            (self.save_draft_btn, ready and not self.dirty),
            (self.add_btn, ready), (self.edit_btn, selected), (self.remove_btn, selected),
            (self.undo_btn, ready and self.dirty), (self.original_btn, ready),
            (self.preview_btn, ready and not self.dirty), (self.stop_btn, bool(self.play_interval)),
            (self.region_btn, selected), (self.export_btn, ready and self.session.approved and not self.dirty),
            (self.consent, ready and not self.dirty and not self.session.unresolved),
            *((field, ready) for field in self.fields),
        ):
            widget.configure(state="normal" if enabled else "disabled")
        if not selected and not self.pending_draft:
            self.only_region.set(False)

    def refresh(self, selected=None):
        self.current = selected
        self.tree.delete(*self.tree.get_children())
        regions = self.session.regions if self.session else ()
        for i, item in enumerate(regions):
            self.tree.insert("", "end", iid=str(i), tags=(item.kind,),
                             values=(LABELS[item.kind], f"{item.start/self.session.rate:.3f}",
                                     f"{item.end/self.session.rate:.3f}"))
        if selected is not None:
            self.tree.selection_set(str(selected))
            self.tree.focus(str(selected))
            self.tree.see(str(selected))
        low = sum(r.kind == "low" for r in regions)
        todo = self.session.unresolved if self.session else 0
        summary = f"{len(regions)} vùng   /   {low} độ tin cậy thấp   /   {todo} chưa quyết định"
        if self.session and self.session.analysis in ("manual", "failed"):
            prefix = "Phân tích thất bại" if self.session.analysis == "failed" else "Không chạy bộ dò"
            summary = f"{prefix} · {len(regions)} vùng che thủ công"
        elif self.session and not regions:
            summary = "Chưa có vùng che. Bản ghi vẫn có thể chứa số điện thoại."
        self.summary.configure(text=summary if self.session else "Vùng cần duyệt",
                               fg=WARN if todo or low or (self.session and
                               (not regions or self.session.analysis in ("manual", "failed"))) else INK)
        self.revoke()
        self.discard()

    def select(self, _=None):
        selected = self.tree.selection()
        if selected and not self.pending_draft and self.current != int(selected[0]):
            self.current = int(selected[0])
            self.discard()

    def discard(self):
        self.filling = True
        if self.session and self.current is not None:
            region = self.session.regions[self.current]
            self.start.set(f"{region.start/self.session.rate:.6f}")
            self.end.set(f"{region.end/self.session.rate:.6f}")
        else:
            self.start.set("")
            self.end.set("")
        self.filling = self.dirty = False
        self.sync()
        self.draw()

    def revoke(self):
        if self.session:
            self.session.unconfirm()
        self.confirmed.set(False)
        self.export_btn.configure(state="disabled")

    def on_edit(self, *_):
        if self.filling or not self.session:
            return
        if not self.dirty:
            self.stop()
            self.revoke()
        self.dirty = True
        self.sync()
        self.draw_draft()
        self.message("Thêm vùng mới, áp dụng cho vùng đang chọn hoặc hủy sửa.")

    def bounds(self):
        return tuple(round(float(v.get().replace(",", ".")) * self.session.rate)
                     for v in (self.start, self.end))

    def draw_draft(self):
        self.wave.delete("draft")
        if not self.dirty or not self.session:
            return
        try:
            lo, hi = self.bounds()
        except (ValueError, OverflowError):
            return
        frames = self.session.params.nframes
        if 0 <= lo < hi <= frames:
            scale = self.wave.winfo_width() / frames
            self.wave.create_rectangle(lo*scale, 2, hi*scale, self.wave.winfo_height()-2,
                                       outline="#ffd278", width=2, tags="draft")

    def save_range(self, add):
        s = self.session
        if self.pending_draft or not s or (not add and self.current is None):
            return
        self.stop()
        self.revoke()
        try:
            lo, hi = self.bounds()
            index = s.set_mask(lo, hi, None if add else self.current)
        except (ValueError, OverflowError):
            self.message("Mốc không hợp lệ. Cần 0 ≤ bắt đầu < kết thúc ≤ thời lượng.", True)
            return
        self.refresh(index)
        self.message("Đã cập nhật vùng che. Nghe lại trước khi duyệt.")

    def remove(self):
        if not self.pending_draft and self.session and self.current is not None:
            self.stop()
            self.session.remove(self.current)
            self.refresh()
            self.message("Vùng đã bỏ không còn được che. Hãy nghe lại.", True)

    def confirm(self):
        if (not self.pending_draft and self.session and not self.dirty
                and self.confirmed.get() and not self.session.unresolved):
            self.session.confirm()
        else:
            self.revoke()
        self.sync()

    def export(self):
        s = self.session
        if self.pending_draft or self.dirty or not s or not s.approved:
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile="reviewed.wav",
                                             filetypes=[("WAV", "*.wav")], confirmoverwrite=False)
        if not path or self.pending_draft or self.session is not s or self.dirty or not s.approved:
            return
        try:
            s.export(path)
        except FileExistsError:
            self.message("Tệp đã tồn tại. Chọn tên mới để không ghi đè.", True)
        except (OSError, ValueError, RuntimeError):
            self.message("Không thể xuất. Chọn tệp WAV mới trên ổ đĩa hỗ trợ liên kết cứng.", True)
        else:
            self.message("Đã xuất WAV đã duyệt. Bản gốc không thay đổi.")

    def play(self, masked):
        s = self.session
        if self.pending_draft or not s or (masked and self.dirty):
            return
        lo, hi = 0, s.params.nframes
        if self.only_region.get() and self.current is not None:
            region = s.regions[self.current]
            if not self.dirty:
                lo, hi = max(lo, region.start - s.rate//2), min(hi, region.end + s.rate//2)
            else:
                try:
                    start, end = self.bounds()
                    if not 0 <= start < end <= hi:
                        raise ValueError
                    lo, hi = max(lo, start - s.rate//2), min(hi, end + s.rate//2)
                except (ValueError, OverflowError):
                    self.message("Sửa mốc thời gian hoặc tắt chế độ chỉ nghe vùng chọn.", True)
                    return
        width = s.params.nchannels * 2
        data = s.preview_pcm() if masked else s.original
        self.stop()
        try:
            self.player.play(wav_bytes(s.params, data[lo*width:hi*width]))
        except OSError:
            self.message("Thiếu ffplay. Cài FFmpeg có ffplay và kiểm tra thiết bị âm thanh.", True)
            return
        self.play_interval = (lo, hi, time.monotonic())
        self.sync()

    def stop(self):
        self.player.stop()
        self.play_interval = None
        self.wave.delete("head")
        self.sync()

    def playhead(self):
        self.wave.delete("head")
        lo, hi, started = self.play_interval
        frame = min(hi, lo + (time.monotonic() - started) * self.session.rate)
        x = self.wave.winfo_width() * frame / self.session.params.nframes
        self.wave.create_line(x, 0, x, self.wave.winfo_height(), fill="#faffff", width=2, tags="head")

    def draw(self):
        c = self.wave
        c.delete("all")
        if not self.session or not self.points:
            return
        w, h = c.winfo_width(), c.winfo_height()
        s = self.session
        scale = w / s.params.nframes
        for i, r in enumerate(s.regions):
            color = {"suspect": "#794316", "low": "#755128"}.get(r.kind, "#14635f")
            c.create_rectangle(r.start*scale, 0, r.end*scale, h, fill=color,
                               outline="#fff4c5" if i == self.current else color, width=2)
        maximum = max(max(self.points), 1)
        for x in range(w):
            a = x * len(self.points) // w
            b = max(a+1, (x+1)*len(self.points)//w)
            height = max(1, max(self.points[a:b]) / maximum * (h/2 - 24))
            c.create_line(x, h/2-height, x, h/2+height, fill="#8ee5d5")
        for i in range(6):
            x = w*i/5
            c.create_text(max(28, min(w-28, x)), h-12, text=f"{s.params.nframes/s.rate*i/5:.2f}",
                          font=("Arial", 9), fill="#ebf1f4")
        self.draw_draft()

    def drag_start(self, event):
        if self.session and not self.pending_draft:
            self.drag = event.x

    def drag_move(self, event):
        if self.drag is not None:
            self.wave.delete("drag")
            self.wave.create_rectangle(self.drag, 1, event.x, self.wave.winfo_height()-1,
                                       outline="#ffd278", width=2, tags="drag")

    def drag_end(self, event):
        if self.drag is None or not self.session:
            return
        left, right = sorted((self.drag, event.x))
        self.drag = None
        self.wave.delete("drag")
        w = self.wave.winfo_width()
        s = self.session
        if right-left < 2:
            for i, r in enumerate(s.regions):
                if r.start <= event.x * s.params.nframes / w < r.end:
                    self.tree.selection_set(str(i))
                    self.tree.see(str(i))
                    break
            return
        for var, x in ((self.start, left), (self.end, right)):
            var.set(f"{min(w, max(0, x)) * s.params.nframes / w / s.rate:.6f}")

    def close(self):
        if not self.allow_discard():
            return
        self.generation += 1
        self.player.stop()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--model-dir", type=Path, help="Local faster-whisper model directory.")
    source.add_argument("--words", type=Path, help="Private replay JSON for the selected --wav.")
    source.add_argument("--draft", type=Path, help="Private review draft for the matching --wav.")
    parser.add_argument("--wav", type=Path, help="Optional initial PCM16 WAV.")
    args = parser.parse_args()
    if (args.words or args.draft) and not args.wav:
        parser.error("--words or --draft requires its matching --wav")
    try:
        root = tk.Tk()
    except tk.TclError:
        parser.exit(2, "Review requires a local graphical desktop with Tk.\n")
    app = ReviewApp(root, args.model_dir, args.words)
    if args.draft:
        app.load_draft(args.draft, args.wav)
    elif args.wav:
        app.load(args.wav, args.words)
    root.mainloop()


if __name__ == "__main__":
    main()

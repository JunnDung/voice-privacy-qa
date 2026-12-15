"""Linux smoke test with a mandatory, inherited network deny filter."""
import argparse
import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import wave


ROOT = Path(__file__).resolve().parents[1]


def block_network():
    # seccomp is enforced by the kernel and inherited by exec and backend threads;
    # offline flags alone cannot prove the process does not require network access.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError("Cannot initialize seccomp.")
    try:
        for name in (b"socket", b"connect", b"io_uring_setup"):
            nr = lib.seccomp_syscall_resolve_name(name)
            if nr < 0 or lib.seccomp_rule_add(ctx, 0x00050000 | errno.EPERM, nr, 0):
                raise RuntimeError("Cannot configure mandatory network block.")
        if lib.seccomp_load(ctx):
            raise RuntimeError("Cannot load mandatory network block.")
    finally:
        lib.seccomp_release(ctx)

    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM):
                raise RuntimeError("Network guard failed: socket opened.")
        except PermissionError as exc:
            if exc.errno != errno.EPERM:
                raise


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def launch(audio, model, preview, report):
    env = dict(os.environ, UCX_VFS_ENABLE="n")
    return subprocess.run(
        [sys.executable, str(ROOT / "redact.py"), str(audio), str(preview),
         "--model-dir", str(model), "--report", str(report)],
        capture_output=True, timeout=180, env=env,
    )


def pcm(path):
    with wave.open(str(path), "rb") as stream:
        return stream.getparams(), stream.readframes(stream.getnframes())


def verify_preview(source, preview, result, expect):
    require(set(result) == {"state", "source", "unmasked_audio_may_contain_sensitive_data",
                            "findings", "masked_sample_ranges"}, "Unexpected review fields.")
    require(result["state"] == "review_required" and result["source"] == "local_asr"
            and result["unmasked_audio_may_contain_sensitive_data"] is True,
            "Preview must always require review.")
    params, raw = pcm(source)
    other_params, exported = pcm(preview)
    require(params == other_params, "Preview PCM format or length changed.")
    ranges = result["masked_sample_ranges"]
    require(bool(ranges) == (expect == "mask"), "Unexpected mask result for this clip.")
    for item in result["findings"]:
        require(set(item) == {"start", "end", "kind", "action"}
                and type(item["start"]) in (int, float) and type(item["end"]) in (int, float)
                and item["kind"] in ("phone", "ambiguous_numeric_span")
                and item["action"] in ("mask", "mask_and_review", "review"),
                "Unexpected values in review report.")
    expected = bytearray(raw)
    width = params.nchannels * params.sampwidth
    for lo, hi in ranges:
        require(type(lo) is int and type(hi) is int and 0 <= lo < hi <= params.nframes,
                "Invalid mask range.")
        expected[lo * width:hi * width] = b"\0" * ((hi - lo) * width)
    require(expected == exported, "The exported audio does not match reported masking.")
    if ranges:
        require(raw != exported, "Mask did not change any input samples.")
    return len(ranges)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wav", type=Path, required=True, help="Local, non-sensitive Vietnamese PCM16 fixture.")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--expect", choices=("mask", "no-mask"), default="mask")
    args = ap.parse_args()
    block_network()
    print("Network guard: IPv4 and IPv6 socket creation denied (EPERM).", flush=True)
    with tempfile.TemporaryDirectory() as area:
        folder = Path(area)
        preview, report = folder / "preview.wav", folder / "review.json"
        before = digest(args.wav)
        start = time.perf_counter()
        outcome = launch(args.wav, args.model_dir, preview, report)
        elapsed = time.perf_counter() - start
        require(outcome.returncode == 0, "Offline CLI failed on the supplied fixture.")
        require(not outcome.stdout and not outcome.stderr, "Unexpected CLI log output.")
        result = json.loads(report.read_text(encoding="utf-8"))
        count = verify_preview(args.wav, preview, result, args.expect)
        require(digest(args.wav) == before, "Input changed during the run.")
        print(f"Offline ASR preview: {count} mask range(s), original unchanged, {elapsed:.2f}s wall-clock.")

        preview.unlink()
        report.unlink()
        empty = folder / "empty.wav"
        with wave.open(str(empty), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        corrupt = folder / "corrupt.wav"
        corrupt.write_bytes(b"not WAV")
        for clip, model, expected in (
            (empty, args.model_dir, b"no audio frames"),
            (corrupt, args.model_dir, b"Cannot read input WAV"),
            (args.wav, folder / "absent-model", b"Local model missing or incomplete"),
        ):
            outcome = launch(clip, model, preview, report)
            require(outcome.returncode == 2 and expected in outcome.stderr and not outcome.stdout
                    and b"Traceback" not in outcome.stderr
                    and str(clip).encode() not in outcome.stderr and str(model).encode() not in outcome.stderr
                    and not preview.exists() and not report.exists(),
                    "An error case leaked details or published output.")
        require(digest(args.wav) == before, "Input changed after failed attempts.")
        print("Empty WAV, corrupt WAV, missing model: clear errors; no output files.")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        sys.exit(str(exc))
    except (OSError, EOFError, ValueError, subprocess.TimeoutExpired, wave.Error):
        sys.exit("Smoke test could not complete; check libseccomp, model and fixture.")

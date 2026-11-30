#!/usr/bin/env python3
"""
Fahh MIDI · headless automation helper
======================================

Drive the Fahh MIDI web app from Python with zero manual interaction:
upload a MIDI file, tweak ANY setting, export / import settings files,
and capture lossless RGBA frames streamed directly into ffmpeg for
single-pass high-quality MP4 encoding (1920x1200 @ 60fps default).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import mimetypes
import os
import queue
import shutil
import socket
import subprocess
import time
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Optional
from urllib.parse import parse_qs, urlparse

try:
    from playwright.sync_api import Browser, Page, sync_playwright
    _PLAYWRIGHT_IMPORT_ERR: Optional[ImportError] = None
except ImportError as _pw_exc:  # pragma: no cover
    Browser = Any  # type: ignore[misc,assignment]
    Page = Any  # type: ignore[misc,assignment]
    sync_playwright = None  # type: ignore[assignment]
    _PLAYWRIGHT_IMPORT_ERR = _pw_exc

HERE = Path(__file__).resolve().parent
_FORWARD_PROGRESS_JS = """
window.addEventListener('fahhmidi-export-progress', e => { try { window.__fahhProgress(e.detail) } catch (_) {} });
"""


def _default_dist_dir() -> Path:
    built = HERE.parent / "dist"
    if (built / "index.html").exists():
        return built
    raise RuntimeError("No built app in ../dist/index.html. Run `npm run build` first.")


def _default_url() -> str:
    env = os.environ.get("FAHH_MIDI_URL")
    if env:
        return env
    return _default_dist_dir().joinpath("index.html").as_uri()


class FahhMidiError(RuntimeError):
    pass


def _parse_fps_ratio(val: Any) -> float:
    s = str(val or "").strip()
    if not s or s == "0/0":
        return 0.0
    if "/" in s:
        num, den = s.split("/", 1)
        d = float(den)
        return float(num) / d if d else 0.0
    return float(s)


def verify_mp4(
    path: str | Path,
    expected_width: int,
    expected_height: int,
    min_frames: int = 1,
    exact_frames: Optional[int] = None,
    expected_fps: Optional[int] = None,
    require_audio: bool = False,
    min_bytes: int = 512,
    decode_check: bool = False,
) -> dict[str, Any]:
    """Validate an encoded MP4 via ffprobe and return its stream metadata."""
    p = Path(path)
    if not p.exists() or p.stat().st_size < min_bytes:
        raise FahhMidiError(f"Output MP4 is missing or too small: {p}")
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise FahhMidiError("ffprobe is required to verify MP4 integrity.")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,pix_fmt,width,height,nb_frames,avg_frame_rate,r_frame_rate,sample_rate,channels",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise FahhMidiError(f"ffprobe failed for {p}: {res.stderr.strip()}")
    info = json.loads(res.stdout or "{}")
    streams = info.get("streams") or []
    fmt = info.get("format") or {}
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not v_streams:
        raise FahhMidiError(f"No video stream present in {p}")
    if require_audio and not a_streams:
        raise FahhMidiError(f"No audio stream present in {p}")
    st = v_streams[0]
    w = int(st.get("width") or 0)
    h = int(st.get("height") or 0)
    nb_frames = int(st.get("nb_frames") or 0)
    if nb_frames == 0:
        cf = subprocess.run(
            [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "default=noprint_wrappers=1:nokey=1", str(p)],
            capture_output=True,
            text=True,
        )
        if cf.returncode == 0 and cf.stdout.strip().isdigit():
            nb_frames = int(cf.stdout.strip())
    duration = float(fmt.get("duration") or 0.0)
    codec = str(st.get("codec_name") or "")
    if codec != "h264":
        raise FahhMidiError(f"Unexpected video codec '{codec}' in {p}")
    if w != expected_width or h != expected_height:
        raise FahhMidiError(f"Dimension mismatch in {p}: expected {expected_width}x{expected_height}, got {w}x{h}")
    if duration <= 0.01:
        raise FahhMidiError(f"Invalid duration {duration}s in {p}")
    if nb_frames and nb_frames < min_frames:
        raise FahhMidiError(f"Truncated frame count in {p}: {nb_frames} < {min_frames}")
    if exact_frames is not None and nb_frames != exact_frames:
        raise FahhMidiError(f"Exact frame count mismatch in {p}: got {nb_frames}, expected {exact_frames}")
    avg_fps = _parse_fps_ratio(st.get("avg_frame_rate"))
    r_fps = _parse_fps_ratio(st.get("r_frame_rate"))
    if expected_fps is not None:
        if abs(avg_fps - expected_fps) > 0.05 or abs(r_fps - expected_fps) > 0.05:
            raise FahhMidiError(
                f"Non-CFR frame rate in {p}: expected {expected_fps}fps, got avg={avg_fps:.3f} r={r_fps:.3f}"
            )
    if decode_check:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            dec = subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(p), "-f", "null", "-"],
                capture_output=True,
                text=True,
            )
            if dec.returncode != 0 or (dec.stderr or "").strip():
                raise FahhMidiError(
                    f"Full stream decode check failed for {p}: {(dec.stderr or '').strip() or f'exit {dec.returncode}'}"
                )
    return {
        "codec": codec,
        "pix_fmt": st.get("pix_fmt"),
        "width": w,
        "height": h,
        "nb_frames": nb_frames,
        "avg_fps": round(avg_fps, 4),
        "duration": duration,
        "size_bytes": int(fmt.get("size") or p.stat().st_size),
        "audio_streams": len(a_streams),
    }


def concat_mp4_chunks(
    chunk_paths: list[str | Path],
    out_path: str | Path,
    *,
    expected_width: int,
    expected_height: int,
    expected_fps: int,
    expected_total_frames: int,
) -> dict[str, Any]:
    """
    Concatenate frame-exact CFR H.264 chunks (`-bf 0`) with zero frame loss and
    zero microsecond PTS drift, then verify exact frame count and duration.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FahhMidiError("ffmpeg binary not found in PATH.")
    p_out = Path(out_path).resolve()
    p_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = p_out.with_name(f".{p_out.stem}.concat.tmp.{os.getpid()}.mp4")
    list_file = p_out.with_name(f".{p_out.stem}.concat.txt.{os.getpid()}")

    resolved_chunks = [Path(c).resolve() for c in chunk_paths]
    if not resolved_chunks:
        raise FahhMidiError("No chunks supplied for concatenation")

    if len(resolved_chunks) == 1:
        shutil.copy2(str(resolved_chunks[0]), str(tmp_out))
    else:
        lines = []
        for cp in resolved_chunks:
            safe_p = cp.as_posix().replace("'", "'\\''")
            lines.append(f"file '{safe_p}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-c",
            "copy",
            "-video_track_timescale",
            "60000",
            "-movflags",
            "+faststart",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode != 0 or not tmp_out.exists():
            list_file.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
            raise FahhMidiError(f"Chunk concatenation failed: {res.stderr.strip()}")

    try:
        probe = verify_mp4(
            tmp_out,
            expected_width=expected_width,
            expected_height=expected_height,
            min_frames=expected_total_frames,
            exact_frames=expected_total_frames,
            expected_fps=expected_fps,
        )
        expected_dur = expected_total_frames / float(expected_fps)
        drift_ms = abs(probe["duration"] - expected_dur) * 1000.0
        if drift_ms > 5.0:
            raise FahhMidiError(
                f"Concatenated video duration drift too high: {probe['duration']:.6f}s vs expected {expected_dur:.6f}s ({drift_ms:.2f}ms)"
            )
        tmp_out.replace(p_out)
        probe["drift_ms"] = round(drift_ms, 3)
        return probe
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise
    finally:
        list_file.unlink(missing_ok=True)


def _available_ram_mb() -> int:
    """Return approximate free/available system memory in MB across Linux and Windows."""
    try:
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) // 1024
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class _MEMSTAT(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MEMSTAT()
            ms.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass
    return -1


def _detect_nvidia_gpus() -> list[int]:
    """Return list of NVIDIA GPU indices exposed in this environment."""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi:
        try:
            res = subprocess.run([nvsmi, "-L"], capture_output=True, text=True, timeout=3)
            if res.returncode == 0:
                lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("GPU ")]
                if lines:
                    return list(range(len(lines)))
        except Exception:
            pass
    ids = []
    for i in range(16):
        if os.path.exists(f"/dev/nvidia{i}"):
            ids.append(i)
        else:
            break
    return ids


def _has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU device is exposed in this environment."""
    return len(_detect_nvidia_gpus()) > 0


class _PipeServer:
    """Single-origin localhost HTTP server that serves dist/ and asynchronously decouples RGBA pipe writes to ffmpeg."""

    def __init__(self, dist_dir: Optional[Path] = None) -> None:
        self.dist_dir = dist_dir
        self._stdin_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._expected_frame_bytes = 0
        self._frames_written = 0
        self._pipe_error: Optional[str] = None
        self._last_frame_monotonic: float = time.monotonic()
        self._write_q: Optional[queue.Queue[Optional[bytes]]] = None
        self._writer_thread: Optional[threading.Thread] = None
        self._order_cond = threading.Condition(self._stdin_lock)
        self._next_frame: int = 0
        self._next_seq: int = 0
        self._pipe_ended: bool = False
        self._pending_frames: dict[int, bytes] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            rbufsize = 2 * 1024 * 1024

            def setup(self) -> None:
                super().setup()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                except Exception:
                    pass

            def log_message(self, format: str, *args: Any) -> None:  # silence per-frame access logs
                return

            def _send_cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def do_OPTIONS(self) -> None:
                self.send_response(HTTPStatus.NO_CONTENT)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                if outer.dist_dir is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                req_path = urlparse(self.path).path.lstrip("/") or "index.html"
                target = (outer.dist_dir / req_path).resolve()
                if not str(target).startswith(str(outer.dist_dir.resolve())) or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = target.read_bytes()
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                parsed = urlparse(self.path)
                if parsed.path != "/frame":
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Empty frame body")
                    return
                body = self.rfile.read(length)
                if len(body) != outer._expected_frame_bytes:
                    outer._pipe_error = f"Expected {outer._expected_frame_bytes} RGBA bytes, got {len(body)}"
                    self.send_error(HTTPStatus.BAD_REQUEST, outer._pipe_error)
                    return
                qs = parse_qs(parsed.query)
                frame_idx_vals = qs.get("frame")
                frame_idx: Optional[int] = None
                if frame_idx_vals:
                    try:
                        frame_idx = int(frame_idx_vals[0])
                    except ValueError:
                        self.send_error(HTTPStatus.BAD_REQUEST, "Invalid frame index")
                        return

                with outer._order_cond:
                    while (
                        frame_idx is not None
                        and frame_idx != outer._next_frame
                        and len(outer._pending_frames) >= 32
                        and not outer._pipe_error
                    ):
                        outer._order_cond.wait(timeout=0.25)
                    if outer._pipe_error:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, outer._pipe_error)
                        return
                    proc = outer._proc
                    if proc is None or proc.stdin is None:
                        self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "No active ffmpeg pipe")
                        return
                    key = outer._next_seq if frame_idx is None else frame_idx
                    if frame_idx is None:
                        outer._next_seq += 1
                    if key < outer._next_frame or key in outer._pending_frames:
                        outer._pipe_error = f"Duplicate or out-of-window frame {key} (next={outer._next_frame})"
                        outer._order_cond.notify_all()
                        self.send_error(HTTPStatus.BAD_REQUEST, outer._pipe_error)
                        return
                    outer._pending_frames[key] = body
                    outer._last_frame_monotonic = time.monotonic()
                    outer._order_cond.notify_all()
                resp = b"ok"
                self.send_response(HTTPStatus.OK)
                self._send_cors()
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _pipe_writer_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stdin = proc.stdin
        if stdin is None:
            return
        while True:
            with self._order_cond:
                while (
                    self._next_frame not in self._pending_frames
                    and not self._pipe_ended
                    and not self._pipe_error
                ):
                    self._order_cond.wait(timeout=0.25)
                if self._pipe_error:
                    break
                if self._next_frame not in self._pending_frames:
                    if self._pipe_ended:
                        break
                    continue
                item = self._pending_frames.pop(self._next_frame)
                self._next_frame += 1
                self._frames_written += 1
                self._last_frame_monotonic = time.monotonic()
                self._order_cond.notify_all()
            try:
                stdin.write(item)
            except Exception as exc:
                with self._order_cond:
                    if not self._pipe_error:
                        self._pipe_error = str(exc)
                    self._order_cond.notify_all()
                break

    def begin_pipe(self, proc: subprocess.Popen[bytes], width: int, height: int, bytes_per_pixel: int = 4, start_frame: int = 0) -> None:
        with self._order_cond:
            self._proc = proc
            self._expected_frame_bytes = width * height * bytes_per_pixel
            self._frames_written = 0
            self._pipe_error = None
            self._pipe_ended = False
            self._next_frame = int(start_frame)
            self._next_seq = int(start_frame)
            self._pending_frames.clear()
            self._last_frame_monotonic = time.monotonic()
            t = threading.Thread(target=self._pipe_writer_loop, args=(proc,), daemon=True)
            self._writer_thread = t
            t.start()

    def activity_age_seconds(self) -> float:
        with self._stdin_lock:
            return max(0.0, time.monotonic() - self._last_frame_monotonic)

    def abort_pipe(self, reason: str) -> None:
        """Terminate active ffmpeg pipe immediately when watchdog or SIGTERM interrupts a render."""
        proc: Optional[subprocess.Popen[bytes]]
        wq: Optional[queue.Queue[Optional[bytes]]]
        with self._order_cond:
            if not self._pipe_error:
                self._pipe_error = reason
            self._pipe_ended = True
            self._pending_frames.clear()
            self._order_cond.notify_all()
            proc = self._proc
            wq = self._write_q
        if wq is not None:
            while True:
                try:
                    wq.get_nowait()
                    wq.task_done()
                except queue.Empty:
                    break
            try:
                wq.put_nowait(None)
            except queue.Full:
                pass
        if proc and proc.stdin:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    def end_pipe(self) -> tuple[int, Optional[str]]:
        with self._order_cond:
            proc = self._proc
            wt = self._writer_thread
            self._pipe_ended = True
            self._order_cond.notify_all()
            self._proc = None
            self._writer_thread = None
        if wt is not None:
            wt.join(timeout=60.0)
        with self._stdin_lock:
            written = self._frames_written
            err = self._pipe_error
            if proc and proc.stdin:
                try:
                    proc.stdin.flush()
                    proc.stdin.close()
                except Exception:
                    pass
            return written, err

    def close(self) -> None:
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        except Exception:
            pass


class FahhMidi:
    """A running, scriptable Fahh MIDI page with lossless RGBA->ffmpeg piping."""

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        headless: bool = True,
        channel: Optional[str] = None,
        viewport: tuple[int, int] = (1920, 1200),
        startup_settings: Optional[dict | str | Path] = None,
        on_progress: Optional[Callable[[float, int, int], None]] = None,
        timeout_s: float = 120,
        stall_timeout_s: Optional[float] = None,
        gpu_id: Optional[int] = None,
    ):
        self.explicit_url = url or os.environ.get("FAHH_MIDI_URL")
        self.headless = headless
        self.channel = channel
        self.viewport = viewport
        self.startup_settings = startup_settings
        self.on_progress = on_progress
        self.timeout_ms = int(timeout_s * 1000)
        self.stall_timeout_s = float(
            stall_timeout_s if stall_timeout_s is not None else os.environ.get("FAHH_STALL_TIMEOUT_S", "180")
        )
        self._pw = None
        self._browser: Optional[Browser] = None
        self.page: Optional[Page] = None
        self._pipe_server: Optional[_PipeServer] = None
        self._prog_frame = 0
        self._prog_total = 0
        self._midi_source: Optional[tuple[str, Any]] = None
        self._gpu_enabled: bool = (os.environ.get("FAHH_GPU") == "1")
        self.gpu_id: Optional[int] = gpu_id

    def __enter__(self) -> "FahhMidi":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    def _launch_browser(self) -> Browser:
        assert self._pw is not None
        launch_args = [
            "--autoplay-policy=no-user-gesture-required",
            "--disable-dev-shm-usage",
            "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding",
            "--disable-backgrounding-occluded-windows",
            "--mute-audio",
        ]
        launch_env = None
        if self._gpu_enabled:
            angle_backend = os.environ.get("FAHH_ANGLE_BACKEND", "gl-egl")
            launch_args.extend([
                "--enable-gpu",
                "--ignore-gpu-blocklist",
                "--use-gl=angle",
                f"--use-angle={angle_backend}",
            ])
            if self.gpu_id is not None:
                launch_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.gpu_id)}
        if self.channel:
            return self._pw.chromium.launch(headless=self.headless, channel=self.channel, args=launch_args, env=launch_env)

        bundled_exe = getattr(self._pw.chromium, "executable_path", None)
        if bundled_exe and Path(bundled_exe).exists():
            return self._pw.chromium.launch(headless=self.headless, args=launch_args, env=launch_env)

        # Fallback cleanly to system Chrome / Edge when Playwright's bundled browser is absent (e.g., local Windows dev)
        for cand_channel in ("chrome", "msedge"):
            try:
                return self._pw.chromium.launch(headless=self.headless, channel=cand_channel, args=launch_args, env=launch_env)
            except Exception:
                continue
        return self._pw.chromium.launch(headless=self.headless, args=launch_args, env=launch_env)

    def start(self) -> "FahhMidi":
        if sync_playwright is None:
            raise FahhMidiError(
                "Playwright is required to launch Chromium: pip install playwright && python -m playwright install chromium"
            ) from _PLAYWRIGHT_IMPORT_ERR
        dist_dir: Optional[Path] = None
        if not self.explicit_url:
            dist_dir = _default_dist_dir()
        self._pipe_server = _PipeServer(dist_dir=dist_dir)
        target_url = self.explicit_url or f"{self._pipe_server.base_url}/index.html"

        self._pw = sync_playwright().start()
        self._browser = self._launch_browser()
        ctx = self._browser.new_context(viewport={"width": self.viewport[0], "height": self.viewport[1]}, accept_downloads=True)
        self.page = ctx.new_page()
        self.page.set_default_timeout(self.timeout_ms)
        self.page.add_init_script("window.FAHH_MIDI_AUTOMATION = true;")
        if self.startup_settings is not None:
            cfg = self._read_settings(self.startup_settings)
            self.page.add_init_script(f"window.FAHH_MIDI_CONFIG = {json.dumps(cfg)};")

        def _progress(d: dict) -> None:
            self._prog_frame = int(d.get("frame", 0))
            self._prog_total = int(d.get("total", 0))
            if self.on_progress:
                self.on_progress(float(d.get("pct", 0)), int(d.get("frame", 0)), int(d.get("total", 0)))

        self.page.expose_function("__fahhProgress", _progress)
        self.page.add_init_script(_FORWARD_PROGRESS_JS)
        self.page.goto(target_url)
        self.page.wait_for_function("window.FahhMIDI && window.FahhMIDI.isReady()", timeout=self.timeout_ms)
        return self

    def close(self) -> None:
        for obj in (self._browser, self._pw, self._pipe_server):
            try:
                if obj:
                    obj.close() if hasattr(obj, "close") else obj.stop()
            except Exception:
                pass
        self._browser = self._pw = self.page = self._pipe_server = None

    # ------------------------------------------------------------------ plumbing
    def js(self, expression: str, arg: Any = None) -> Any:
        assert self.page, "call start() or use `with FahhMidi() as fm:`"
        try:
            return self.page.evaluate(expression, arg) if arg is not None else self.page.evaluate(expression)
        except Exception as e:
            msg = str(e).split("\n")[0].replace("Page.evaluate: Error: ", "")
            raise FahhMidiError(msg) from None

    def api(self, method: str, *args: Any) -> Any:
        return self.js("([m, a]) => window.FahhMIDI[m](...a)", [method, list(args)])

    @staticmethod
    def _read_settings(src: dict | str | Path) -> Any:
        if isinstance(src, dict):
            return src
        p = Path(str(src))
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return json.loads(str(src))

    # ------------------------------------------------------------------ MIDI input
    def load_midi(self, path: str | Path) -> dict:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        self._midi_source = ("file", str(path.resolve()))
        data = base64.b64encode(path.read_bytes()).decode()
        return self.api("loadMidiBase64", data, path.name)["song"]

    def load_midi_url(self, url: str) -> dict:
        self._midi_source = ("url", url)
        return self.api("loadMidiUrl", url)["song"]

    def load_builtin(self, song_id: str) -> dict:
        self._midi_source = ("builtin", song_id)
        return self.api("loadBuiltInSong", song_id)

    def builtin_songs(self) -> list[dict]:
        return self.api("listBuiltInSongs")

    def song_info(self) -> dict:
        return self.api("getSongInfo")

    def set_track_hand(self, track: int, hand: str) -> None:
        self.api("setTrackHand", track, hand)

    # ------------------------------------------------------------------ key & tempo
    def get_key_estimate(self, time_s: Optional[float] = None) -> dict:
        return self.api("getKeyEstimate", *([time_s] if time_s is not None else []))

    def get_tempo_summary(self, time_s: Optional[float] = None) -> dict:
        return self.api("getTempoSummary", *([time_s] if time_s is not None else []))

    # ------------------------------------------------------------------ settings
    def list_settings(self) -> list[dict]:
        return self.api("listSettings")

    def get_settings(self) -> dict:
        return self.api("getSettings")

    def get(self, path: str) -> Any:
        return self.api("get", path)

    def set(self, path: str, value: Any) -> Any:
        return self.api("set", path, value)

    def update(self, settings: dict) -> dict:
        return self.api("setSettings", settings)

    def load_settings(self, source: dict | str | Path) -> dict:
        res = self.api("importSettings", self._read_settings(source))
        if res["rejected"]:
            print(f"[fahh-midi] ignored {len(res['rejected'])} unknown/invalid settings: {res['rejected'][:3]}", file=sys.stderr)
        return res

    def save_settings(self, path: str | Path, only_changed: bool = False) -> Path:
        text = self.api("exportSettings", {"onlyChanged": only_changed})
        p = Path(path)
        p.write_text(text, encoding="utf-8")
        return p

    def reset(self, path: Optional[str] = None) -> None:
        self.api("resetSettings", *([path] if path else []))

    def presets(self) -> list[dict]:
        return self.api("listPresets")

    def apply_preset(self, preset_id: str) -> None:
        self.api("applyPreset", preset_id)

    # ------------------------------------------------------------------ pictures
    def render_frame(self, out: str | Path, *, frame: Optional[int] = None, time: Optional[float] = None, width: Optional[int] = None, height: Optional[int] = None, fmt: str = "png") -> Path:
        opts: dict[str, Any] = {"type": f"image/{fmt}"}
        if frame is not None:
            opts["frame"] = frame
        if time is not None:
            opts["time"] = time
        if width:
            opts["width"] = width
        if height:
            opts["height"] = height
        b64 = self.api("renderFrameBase64", opts)
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(base64.b64decode(b64))
        return p

    def abort_active_render(self, reason: str = "Aborted by caller") -> None:
        """Immediately abort any active ffmpeg pipe stream (e.g. on SIGTERM)."""
        if self._pipe_server is not None:
            self._pipe_server.abort_pipe(reason)

    # ------------------------------------------------------------------ video (lossless raw RGBA pipe -> single-pass ffmpeg)
    def render_mp4_lossless(
        self,
        out: str | Path,
        *,
        fps: int = 60,
        width: int = 1920,
        height: int = 1200,
        crf: int = 10,
        preset: str = "slow",
        lead_in: Optional[float] = None,
        tail_out: Optional[float] = None,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        manifest_path: Optional[str | Path] = None,
        write_manifest: bool = True,
        log_interval_s: Optional[float] = None,
        log_label: str = "render",
        stall_timeout_s: Optional[float] = None,
        stop_check: Optional[Callable[[], bool]] = None,
        workers: Optional[int] = None,
        pixel_format: str = "rgba",
        ffmpeg_threads: Optional[int] = None,
    ) -> dict[str, Any]:
        """Stream lossless raw RGBA frames straight into single-pass high-quality H.264 MP4 via ffmpeg."""
        assert self._pipe_server is not None
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise FahhMidiError("ffmpeg binary not found in PATH.")

        w = max(320, int(width)) & ~1
        h = max(240, int(height)) & ~1
        fps_i = max(1, int(fps))

        # Auto-enable parallel chunk rendering when rendering a full video with >= 120 frames
        eff_workers = workers
        if eff_workers is None:
            if start_frame is None and end_frame is None and self._midi_source is not None:
                cpus = os.cpu_count() or 1
                eff_workers = min(3, cpus) if cpus >= 2 else 1
            else:
                eff_workers = 1
        eff_workers = max(1, int(eff_workers))

        if eff_workers > 1 and start_frame is None and end_frame is None and self._midi_source is not None:
            video_patch: dict[str, Any] = {"fps": fps_i, "width": w, "height": h}
            if lead_in is not None:
                video_patch["leadInSeconds"] = lead_in
            if tail_out is not None:
                video_patch["tailOutSeconds"] = tail_out
            self.update({"video": video_patch})
            manifest = self.api("getSyncManifest")
            total_frames = int(((manifest.get("video") or {}).get("totalFrames")) or 0)
            if total_frames >= eff_workers * 60:
                return self._render_mp4_parallel(
                    out,
                    total_frames=total_frames,
                    manifest=manifest,
                    workers=eff_workers,
                    fps=fps_i,
                    width=w,
                    height=h,
                    crf=crf,
                    preset=preset,
                    lead_in=lead_in,
                    tail_out=tail_out,
                    manifest_path=manifest_path,
                    write_manifest=write_manifest,
                    log_interval_s=log_interval_s,
                    log_label=log_label,
                    stall_timeout_s=stall_timeout_s,
                    stop_check=stop_check,
                    pixel_format=pixel_format,
                )

        if pixel_format not in ("rgb24", "rgba"):
            raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
        bpp = 3 if pixel_format == "rgb24" else 4

        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.mp4")
        if tmp_path.exists():
            tmp_path.unlink()

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pixel_format,
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps_i),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-tune",
            "animation",
            "-bf",
            "0",
            "-g",
            str(fps_i * 2),
            "-keyint_min",
            str(fps_i),
            "-force_key_frames",
            "expr:eq(n,0)",
            "-fps_mode",
            "cfr",
            "-r",
            str(fps_i),
            "-video_track_timescale",
            "60000",
            "-color_range",
            "tv",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            *(["-threads", str(ffmpeg_threads)] if ffmpeg_threads else []),
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._pipe_server.begin_pipe(proc, w, h, bytes_per_pixel=bpp, start_frame=int(start_frame or 0))
        if log_interval_s is None:
            log_interval_s = float(os.environ.get("FAHH_LOG_INTERVAL_S", "300"))
        eff_stall = float(stall_timeout_s if stall_timeout_s is not None else self.stall_timeout_s)
        expected_chunk_frames = (int(end_frame) - int(start_frame)) if (start_frame is not None and end_frame is not None) else None
        stop_evt = threading.Event()
        mon = threading.Thread(
            target=self._monitor,
            args=(stop_evt, proc, log_interval_s, log_label, fps_i, w, h, eff_stall, expected_chunk_frames, stop_check),
            daemon=True,
        )
        mon.start()

        opts: dict[str, Any] = {
            "endpoint": f"{self._pipe_server.base_url}/frame",
            "width": w,
            "height": h,
            "fps": fps_i,
            "pixelFormat": pixel_format,
            "willReadFrequently": os.environ.get("FAHH_GPU_CANVAS") != "1",
        }
        if lead_in is not None:
            opts["leadInSeconds"] = lead_in
        if tail_out is not None:
            opts["tailOutSeconds"] = tail_out
        if start_frame is not None:
            opts["startFrame"] = int(start_frame)
        if end_frame is not None:
            opts["endFrame"] = int(end_frame)

        try:
            res = self.api("streamFramesToLocalServer", opts)
        except Exception as exc:
            stop_evt.set()
            _, pipe_err = self._pipe_server.end_pipe()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stderr:
                proc.stderr.close()
            if tmp_path.exists():
                tmp_path.unlink()
            if pipe_err:
                raise FahhMidiError(f"Frame stream aborted ({pipe_err}): {exc}") from exc
            raise

        stop_evt.set()
        written, pipe_err = self._pipe_server.end_pipe()
        print(f"[{log_label}] frames streamed: {written}; waiting for ffmpeg to finalize...", flush=True)
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        if proc.stderr:
            proc.stderr.close()
        ret = proc.wait()
        if pipe_err:
            if tmp_path.exists():
                tmp_path.unlink()
            raise FahhMidiError(f"Frame pipe error: {pipe_err}")
        if ret != 0:
            if tmp_path.exists():
                tmp_path.unlink()
            raise FahhMidiError(f"ffmpeg exited with {ret}: {stderr_bytes.decode(errors='replace').strip()}")

        expected_frames = int(res["renderedFrames"])
        if written != expected_frames:
            tmp_path.unlink(missing_ok=True)
            raise FahhMidiError(f"Pipe frame count mismatch: wrote {written} vs rendered {expected_frames}")
        probe = verify_mp4(tmp_path, w, h, min_frames=expected_frames, exact_frames=expected_frames, expected_fps=fps_i)
        tmp_path.replace(out_path)

        manifest = res["manifest"]
        if write_manifest:
            mp = Path(manifest_path) if manifest_path else out_path.with_suffix(".mp4.sync.json")
            mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {"manifest": manifest, "probe": probe, "framesWritten": written}


    def _render_mp4_parallel(
        self,
        out: str | Path,
        *,
        total_frames: int,
        manifest: dict[str, Any],
        workers: int,
        fps: int,
        width: int,
        height: int,
        crf: int,
        preset: str,
        lead_in: Optional[float],
        tail_out: Optional[float],
        manifest_path: Optional[str | Path],
        write_manifest: bool,
        log_interval_s: Optional[float],
        log_label: str,
        stall_timeout_s: Optional[float],
        stop_check: Optional[Callable[[], bool]],
        pixel_format: str,
    ) -> dict[str, Any]:
        """Split full-video render across multiple headless browser workers and concat losslessly."""
        out_path = Path(out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        settings_snapshot = self.get_settings()
        midi_src = self._midi_source
        assert midi_src is not None

        chunk_ranges: list[tuple[int, int]] = []
        base = total_frames // workers
        rem = total_frames % workers
        cur = 0
        for i in range(workers):
            sz = base + (1 if i < rem else 0)
            chunk_ranges.append((cur, cur + sz))
            cur += sz

        chunk_paths = [
            out_path.with_name(f".{out_path.stem}.chunk{i}.{os.getpid()}.mp4")
            for i in range(workers)
        ]
        ff_threads = max(1, (os.cpu_count() or 2) // workers)
        print(
            f"[{log_label}] parallel render: {workers} workers | {total_frames} frames @ {width}x{height} {fps}fps | ffmpeg -threads {ff_threads}",
            flush=True,
        )

        def _worker(idx: int, sf: int, ef: int, cpath: Path) -> dict[str, Any]:
            if idx == 0:
                return self.render_mp4_lossless(
                    cpath,
                    fps=fps,
                    width=width,
                    height=height,
                    crf=crf,
                    preset=preset,
                    lead_in=lead_in,
                    tail_out=tail_out,
                    start_frame=sf,
                    end_frame=ef,
                    write_manifest=False,
                    log_interval_s=log_interval_s,
                    log_label=f"{log_label}-w{idx}",
                    stall_timeout_s=stall_timeout_s,
                    stop_check=stop_check,
                    workers=1,
                    pixel_format=pixel_format,
                    ffmpeg_threads=ff_threads,
                )
            gpus = _detect_nvidia_gpus() if self._gpu_enabled else []
            w_gpu = self.gpu_id if self.gpu_id is not None else (gpus[idx % len(gpus)] if gpus else None)
            with FahhMidi(
                url=self.explicit_url,
                headless=self.headless,
                channel=self.channel,
                viewport=self.viewport,
                timeout_s=self.timeout_ms / 1000.0,
                stall_timeout_s=self.stall_timeout_s,
                gpu_id=w_gpu,
            ) as wfm:
                kind, val = midi_src
                if kind == "file":
                    wfm.load_midi(val)
                elif kind == "url":
                    wfm.load_midi_url(val)
                elif kind == "builtin":
                    wfm.load_builtin(val)
                wfm.load_settings(settings_snapshot)
                return wfm.render_mp4_lossless(
                    cpath,
                    fps=fps,
                    width=width,
                    height=height,
                    crf=crf,
                    preset=preset,
                    lead_in=lead_in,
                    tail_out=tail_out,
                    start_frame=sf,
                    end_frame=ef,
                    write_manifest=False,
                    log_interval_s=log_interval_s,
                    log_label=f"{log_label}-w{idx}",
                    stall_timeout_s=stall_timeout_s,
                    stop_check=stop_check,
                    workers=1,
                    pixel_format=pixel_format,
                    ffmpeg_threads=ff_threads,
                )

        try:
            # Run chunk 0 on the calling thread (Playwright sync API is thread-affine), chunks 1..N-1 in worker threads
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers - 1)) as pool:
                futs = [
                    pool.submit(_worker, i, sf, ef, cp)
                    for i, ((sf, ef), cp) in enumerate(zip(chunk_ranges, chunk_paths))
                    if i > 0
                ]
                _worker(0, chunk_ranges[0][0], chunk_ranges[0][1], chunk_paths[0])
                for f in futs:
                    f.result()
            probe = concat_mp4_chunks(
                chunk_paths,
                out_path,
                expected_width=width,
                expected_height=height,
                expected_fps=fps,
                expected_total_frames=total_frames,
            )
            if write_manifest:
                mp = Path(manifest_path) if manifest_path else out_path.with_suffix(".mp4.sync.json")
                mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return {"manifest": manifest, "probe": probe, "framesWritten": total_frames}
        finally:
            for cp in chunk_paths:
                cp.unlink(missing_ok=True)

    def _monitor(
        self,
        stop: threading.Event,
        proc: Any,
        interval: float,
        label: str,
        fps: int,
        w: int,
        h: int,
        stall_timeout_s: float = 0.0,
        expected_chunk_frames: Optional[int] = None,
        stop_check: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Heartbeat: prints frames captured, fps, ETA, health, and enforces stall timeout & signal watchdog."""
        srv = self._pipe_server
        t0 = time.monotonic()
        last_t, last_n = t0, 0
        next_log_t = t0 + min(30.0, interval)  # first line early so you know it is alive
        base_tick = min(interval, max(0.05, stall_timeout_s / 3.0)) if stall_timeout_s > 0 else interval
        tick = min(1.0, base_tick) if (stop_check is not None or stall_timeout_s > 0) else base_tick
        while not stop.wait(tick):
            if stop_check is not None and stop_check():
                msg = "External stop signal received during chunk render"
                print(f"[{label}] !! SIGNAL WATCHDOG: {msg} — aborting stream cleanly!", file=sys.stderr, flush=True)
                if srv:
                    srv.abort_pipe(msg)
                break
            now = time.monotonic()
            stalled_s = srv.activity_age_seconds() if srv else 0.0
            if stall_timeout_s > 0 and stalled_s >= stall_timeout_s:
                msg = f"Render stalled for {stalled_s:.1f}s without new frames (limit={stall_timeout_s:.1f}s)"
                print(f"[{label}] !! STALL WATCHDOG: {msg} — aborting hung stream cleanly!", file=sys.stderr, flush=True)
                if srv:
                    srv.abort_pipe(msg)
                break
            if now < next_log_t:
                continue
            next_log_t = now + interval
            n = srv._frames_written if srv else 0
            total = expected_chunk_frames or self._prog_total
            avg = n / max(1e-6, now - t0)
            cur = (n - last_n) / max(1e-6, now - last_t)
            last_t, last_n = now, n
            if total:
                pct = 100.0 * n / total
                eta = (total - n) / avg if avg > 0 else float("inf")
                prog = f"{n}/{total} frames ({pct:.1f}%)"
                eta_s = f"ETA {eta / 60:.1f} min" if eta != float("inf") else "ETA ?"
            else:
                prog, eta_s = f"{n} frames", "ETA ?"
            try:
                load = os.getloadavg()[0]
            except Exception:
                load = -1.0
            mem = _available_ram_mb()
            ff = "alive" if proc.poll() is None else f"EXITED({proc.returncode})"
            warn = "  !! NO NEW FRAMES since last log (stalled?)" if cur == 0 else ""
            print(
                f"[{label}] t+{(now - t0) / 60:.1f}m | {prog} | avg {avg:.2f} fps, last-interval {cur:.2f} fps "
                f"| video {n / fps:.0f}s @ {w}x{h} | {eta_s} | ffmpeg {ff} | load {load:.1f} | mem free {mem} MB{warn}",
                flush=True,
            )

    def render_mp4(self, out: str | Path, *, fps: int = 60, width: int = 1920, height: int = 1200, lead_in: Optional[float] = None, tail_out: Optional[float] = None, manifest_path: Optional[str | Path] = None) -> dict:
        return self.render_mp4_lossless(
            out,
            fps=fps,
            width=width,
            height=height,
            lead_in=lead_in,
            tail_out=tail_out,
            manifest_path=manifest_path,
        )["manifest"]


# ---------------------------------------------------------------------- CLI
def _parse_kv(items: Iterable[str]) -> dict:
    out: dict[str, Any] = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--set expects path=value, got {it!r}")
        k, v = it.split("=", 1)
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Render a MIDI file with Fahh MIDI (lossless single-pass 16:10 MP4).")
    ap.add_argument("midi", nargs="?", help=".mid / .midi file to load")
    ap.add_argument("-o", "--out", help="output .mp4")
    ap.add_argument("--url", help="app URL (default: serves ../dist on localhost)")
    ap.add_argument("--settings", help="settings .json")
    ap.add_argument("--preset", help="theme preset id")
    ap.add_argument("--set", action="append", default=[], metavar="PATH=VALUE", help="override one setting")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1200)
    ap.add_argument("--crf", type=int, default=10)
    ap.add_argument("--preset-x264", default="slow")
    ap.add_argument("--workers", type=int, default=None, help="parallel browser workers (default: auto)")
    ap.add_argument("--frame", type=int, help="render a single PNG of this video frame instead of an MP4")
    ap.add_argument("--save-settings", help="write the final settings used to this file")
    ap.add_argument("--channel", help="browser channel, e.g. chrome / msedge")
    ap.add_argument("--headed", action="store_true", help="show the browser window")
    ap.add_argument("--list-settings", action="store_true", help="print every setting and exit")
    ap.add_argument("--list-presets", action="store_true")
    a = ap.parse_args(argv)

    def progress(pct: float, frame: int, total: int) -> None:
        sys.stderr.write(f"\r[fahh-midi] rendering {pct:5.1f}%  ({frame}/{total})")
        sys.stderr.flush()

    with FahhMidi(a.url, headless=not a.headed, channel=a.channel, on_progress=progress) as fm:
        if a.list_settings:
            for s in fm.list_settings():
                rng = f"[{s['min']}..{s['max']}]" if s["min"] is not None else (str(s["options"]) if s["options"] else "")
                print(f"{s['path']:42} {s['type']:8} default={json.dumps(s['default'])} {rng}")
            return 0
        if a.list_presets:
            for p in fm.presets():
                print(p["id"], "-", p["label"])
            return 0
        if a.midi:
            info = fm.load_midi(a.midi)
            tempo = fm.get_tempo_summary(1.0)
            key = fm.get_key_estimate()
            print(f"[fahh-midi] loaded {info['displayTitle']} ({info['displaySub']}): {info['noteCount']} notes, {info['durationSeconds']:.1f}s | {key['global']['name']} | ~{tempo['initialBpm']:.0f} BPM")
        if a.settings:
            fm.load_settings(a.settings)
        if a.preset:
            fm.apply_preset(a.preset)
        if a.set:
            res = fm.update(_parse_kv(a.set))
            if res["rejected"]:
                print("[fahh-midi] rejected:", res["rejected"], file=sys.stderr)
        if a.save_settings:
            print("[fahh-midi] settings ->", fm.save_settings(a.save_settings))
        if a.out and a.frame is not None:
            print("[fahh-midi] frame ->", fm.render_frame(a.out, frame=a.frame, width=a.width, height=a.height))
        elif a.out:
            out = fm.render_mp4_lossless(a.out, fps=a.fps, width=a.width, height=a.height, crf=a.crf, preset=a.preset_x264, workers=a.workers)
            sys.stderr.write("\n")
            v = out["manifest"]["video"]
            p = out["probe"]
            print(f"[fahh-midi] {a.out}: {v['width']}x{v['height']} @ {v['fps']}fps, {p['nb_frames']} frames, {p['size_bytes'] / (1024 * 1024):.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

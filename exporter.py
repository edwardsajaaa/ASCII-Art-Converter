"""
Modul ekspor Video (.mp4 H.264 + Audio Asli), Foto (.png/.txt/animasi), & Rekaman Webcam
memakai satu pipeline FFmpeg terpadu (zero temp file, kompatibel universal).
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from ascii_engine import AsciiConfig, AsciiConverter, SubjectSegmenter, load_image_bgr
from audio_player import AudioEnvelope

_POPEN_KWARGS = {"creationflags": 0x08000000} if os.name == "nt" else {}


@dataclass
class ExportOptions:
    output_path: str
    include_audio: bool = True
    split_view: bool = False
    crf: int = 18
    gif_fps: float = 15.0
    gif_max_width: int = 960


@dataclass
class ExportResult:
    success: bool
    output_path: str
    frames_written: int = 0
    elapsed_sec: float = 0.0
    file_size_bytes: int = 0
    cancelled: bool = False
    error: Optional[str] = None


class _ExportCancelled(Exception):
    pass


def _ensure_even(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    pb, pr = h % 2, w % 2
    return cv2.copyMakeBorder(img, 0, pb, 0, pr, cv2.BORDER_REPLICATE) if (pb or pr) else img


def _compose_split(orig_bgr: np.ndarray, ascii_rgb: np.ndarray, grid_shape: tuple[int, int]) -> np.ndarray:
    ah, aw = ascii_rgb.shape[:2]
    left = cv2.cvtColor(cv2.resize(orig_bgr, (aw, ah), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    right = ascii_rgb.copy()
    for im, txt in ((left, "ASLI"), (right, f"ASCII ({grid_shape[1]}x{grid_shape[0]})")):
        tw = len(txt) * 9 + 18
        cv2.rectangle(im, (10, 10), (10 + tw, 36), (16, 20, 28), -1)
        cv2.rectangle(im, (10, 10), (10 + tw, 36), (62, 74, 96), 1)
        cv2.putText(im, txt, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (232, 238, 246), 1, cv2.LINE_AA)
    return np.hstack([left, np.full((ah, 8, 3), (15, 17, 23), dtype=np.uint8), right])


class _FFmpegPipe:
    """Wrapper tunggal untuk streaming raw-RGB ke FFmpeg (MP4 H.264 / GIF) beserta stderr drain & cleanup."""

    def __init__(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: float,
        *,
        is_gif: bool = False,
        audio_source: Optional[str] = None,
        crf: int = 18,
        preset: str = "fast",
        gif_max_width: int = 960,
    ) -> None:
        self.output_path = output_path
        self.width, self.height = width, height
        self.frames_written = 0
        self._stderr: list[str] = []

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "pipe:0",
        ]
        if is_gif:
            vf = (
                f"scale='min({gif_max_width},iw)':-1:flags=lanczos,"
                "split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
            )
            cmd += ["-vf", vf, "-loop", "0", output_path]
        else:
            if audio_source:
                cmd += ["-i", audio_source, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"]
            cmd += [
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", str(crf), "-preset", preset, "-movflags", "+faststart", output_path,
            ]

        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, **_POPEN_KWARGS,
        )
        self._err_thread = threading.Thread(target=self._drain, daemon=True)
        self._err_thread.start()

    def _drain(self) -> None:
        if not self.proc.stderr:
            return
        for raw in iter(self.proc.stderr.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._stderr.append(line)
                if len(self._stderr) > 30:
                    self._stderr.pop(0)

    def write(self, rgb: np.ndarray) -> None:
        frame = _ensure_even(rgb)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        assert self.proc.stdin is not None
        self.proc.stdin.write(frame.tobytes())
        self.frames_written += 1

    def finish(self, t0: float) -> ExportResult:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait(timeout=15.0)
        self._err_thread.join(timeout=2.0)
        if rc != 0:
            err = "\n".join(self._stderr[-5:]) or f"FFmpeg exit code {rc}"
            return ExportResult(False, self.output_path, self.frames_written, error=err)
        size = os.path.getsize(self.output_path) if os.path.exists(self.output_path) else 0
        return ExportResult(True, self.output_path, self.frames_written, time.perf_counter() - t0, size)

    def abort(self, remove_file: bool = True) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.terminate()
            self.proc.wait(timeout=2.0)
        except Exception:
            pass
        if remove_file and os.path.exists(self.output_path):
            try:
                os.remove(self.output_path)
            except OSError:
                pass


def _prepare_segmenter(cfg: AsciiConfig) -> tuple[Optional[SubjectSegmenter], Optional[str]]:
    if cfg.bg_mode not in ("subject_only", "hybrid_bg"):
        return None, None
    seg = SubjectSegmenter()
    if not seg.load():
        return None, f"Gagal memuat model AI segmentasi: {seg.load_error}"
    return seg, None


def _render_output_frame(
    conv: AsciiConverter, frame_bgr: np.ndarray, cfg: AsciiConfig,
    seg: Optional[SubjectSegmenter], t_sec: float, split_view: bool,
    audio_env: Optional[AudioEnvelope] = None,
) -> tuple[np.ndarray, np.ndarray]:
    a_lvl, a_phase = audio_env.sample(t_sec) if (cfg.audio_reactive and audio_env) else (0.0, -1.0)
    rgb, grid = conv.render_composed_frame(
        frame_bgr, cfg, segmenter=seg, t_sec=t_sec,
        audio_level=a_lvl, text_phase=(a_phase if a_phase >= 0.0 else None),
    )
    if split_view:
        rgb = _compose_split(frame_bgr, rgb, grid.shape)
    return _ensure_even(rgb), grid


def export_video_ascii(
    source_video_path: str,
    config: AsciiConfig,
    options: ExportOptions,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ExportResult:
    """Konversi seluruh video ke `.mp4` (H.264 + audio asli) atau `.gif` adaptif."""
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(source_video_path)
    if not cap.isOpened():
        return ExportResult(False, options.output_path, error="Tidak dapat membuka file video sumber.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if (fps and fps > 1 and not math.isnan(fps)) else 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    is_gif = options.output_path.lower().endswith(".gif")
    cfg = replace(config)
    seg, seg_err = _prepare_segmenter(cfg)
    if seg_err:
        cap.release()
        return ExportResult(False, options.output_path, error=seg_err)

    conv = AsciiConverter(font_size=14)
    audio_env: Optional[AudioEnvelope] = None
    if cfg.audio_reactive:
        audio_env = AudioEnvelope()
        audio_env.load(source_video_path)
    pipe: Optional[_FFmpegPipe] = None
    try:
        ret, first = cap.read()
        if not ret or first is None:
            return ExportResult(False, options.output_path, error="Video kosong atau tidak dapat dibaca.")

        first_rgb, _ = _render_output_frame(conv, first, cfg, seg, 0.0, options.split_view, audio_env)
        step = max(1, int(round(fps / options.gif_fps))) if (is_gif and fps > options.gif_fps) else 1
        pipe = _FFmpegPipe(
            options.output_path, first_rgb.shape[1], first_rgb.shape[0], fps / step,
            is_gif=is_gif, audio_source=(source_video_path if options.include_audio and not is_gif else None),
            crf=options.crf, gif_max_width=options.gif_max_width,
        )
        pipe.write(first_rgb)
        src_idx = 1
        if progress_callback:
            progress_callback(1, max(1, total), 0.0)

        while True:
            if cancel_event and cancel_event.is_set():
                raise _ExportCancelled()
            for _ in range(step - 1):
                if not cap.grab():
                    break
                src_idx += 1
            ret, frm = cap.read()
            if not ret or frm is None:
                break
            src_idx += 1
            rgb, _ = _render_output_frame(conv, frm, cfg, seg, src_idx / fps, options.split_view, audio_env)
            pipe.write(rgb)
            if progress_callback and (pipe.frames_written % 3 == 0 or src_idx >= total):
                est_tot = max(src_idx, total)
                rate = src_idx / max(0.01, time.perf_counter() - t0)
                progress_callback(src_idx, est_tot, max(0.0, (est_tot - src_idx) / max(0.1, rate)))

        res = pipe.finish(t0)
        if res.success and progress_callback:
            progress_callback(max(src_idx, total), max(src_idx, total), 0.0)
        return res
    except _ExportCancelled:
        if pipe:
            pipe.abort(remove_file=True)
        return ExportResult(False, options.output_path, pipe.frames_written if pipe else 0, cancelled=True)
    except Exception as exc:
        if pipe:
            pipe.abort(remove_file=False)
        return ExportResult(False, options.output_path, pipe.frames_written if pipe else 0, error=str(exc))
    finally:
        cap.release()
        if seg:
            seg.close()
        gc.collect()


def export_image_ascii(
    source_image_path: str,
    config: AsciiConfig,
    options: ExportOptions,
    duration_sec: float = 4.0,
    fps: float = 20.0,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ExportResult:
    """Export foto menjadi `.png`/`.jpg`/`.txt` atau animasi `.gif`/`.mp4` (untuk efek bergerak)."""
    t0 = time.perf_counter()
    photo = load_image_bgr(source_image_path)
    if photo is None:
        return ExportResult(False, options.output_path, error="Tidak dapat membaca file foto sumber.")

    cfg = replace(config)
    seg, seg_err = _prepare_segmenter(cfg)
    if seg_err:
        return ExportResult(False, options.output_path, error=seg_err)

    conv = AsciiConverter(font_size=14)
    ext = os.path.splitext(options.output_path)[1].lower()
    pipe: Optional[_FFmpegPipe] = None
    try:
        if ext in (".txt", ".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            os.makedirs(os.path.dirname(os.path.abspath(options.output_path)), exist_ok=True)
            rgb, grid = conv.render_composed_frame(photo, cfg, segmenter=seg, t_sec=0.0)
            if ext == ".txt":
                with open(options.output_path, "w", encoding="utf-8") as f:
                    f.write(conv.frame_to_text(grid, cfg))
            else:
                if options.split_view:
                    rgb = _compose_split(photo, rgb, grid.shape)
                Image.fromarray(rgb).save(options.output_path)
            if progress_callback:
                progress_callback(1, 1, 0.0)
            size = os.path.getsize(options.output_path) if os.path.exists(options.output_path) else 0
            return ExportResult(True, options.output_path, 1, time.perf_counter() - t0, size)

        is_gif = ext == ".gif"
        eff_fps = min(options.gif_fps, fps) if is_gif else fps
        total = max(10, int(round(duration_sec * eff_fps)))
        first_rgb, _ = _render_output_frame(conv, photo, cfg, seg, 0.0, options.split_view)
        pipe = _FFmpegPipe(
            options.output_path, first_rgb.shape[1], first_rgb.shape[0], eff_fps,
            is_gif=is_gif, crf=options.crf, gif_max_width=options.gif_max_width,
        )
        for i in range(total):
            if cancel_event and cancel_event.is_set():
                raise _ExportCancelled()
            rgb = first_rgb if i == 0 else _render_output_frame(conv, photo, cfg, seg, i / eff_fps, options.split_view)[0]
            pipe.write(rgb)
            if progress_callback and (pipe.frames_written % 2 == 0 or pipe.frames_written == total):
                rate = pipe.frames_written / max(0.01, time.perf_counter() - t0)
                progress_callback(pipe.frames_written, total, max(0.0, (total - pipe.frames_written) / max(0.1, rate)))
        return pipe.finish(t0)
    except _ExportCancelled:
        if pipe:
            pipe.abort(remove_file=True)
        return ExportResult(False, options.output_path, pipe.frames_written if pipe else 0, cancelled=True)
    except Exception as exc:
        if pipe:
            pipe.abort(remove_file=False)
        return ExportResult(False, options.output_path, pipe.frames_written if pipe else 0, error=str(exc))
    finally:
        if seg:
            seg.close()
        gc.collect()


class LiveWebcamRecorder:
    """Perekam real-time untuk menyimpan hasil Live Webcam ASCII langsung ke .mp4 H.264."""

    def __init__(self) -> None:
        self._pipe: Optional[_FFmpegPipe] = None
        self._t0: float = 0.0
        self.output_path: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        return self._pipe is not None

    @property
    def frames_written(self) -> int:
        return self._pipe.frames_written if self._pipe else 0

    def start(self, output_path: str, sample_rgb: np.ndarray, fps: float = 24.0) -> None:
        if self.is_recording:
            self.stop()
        even = _ensure_even(sample_rgb)
        self.output_path = output_path
        self._t0 = time.perf_counter()
        self._pipe = _FFmpegPipe(output_path, even.shape[1], even.shape[0], fps, crf=20, preset="ultrafast")

    def write_frame(self, rgb_frame: np.ndarray) -> None:
        if not self._pipe:
            return
        try:
            self._pipe.write(rgb_frame)
        except BrokenPipeError:
            self.stop()

    def stop(self) -> ExportResult:
        pipe, self._pipe = self._pipe, None
        if not pipe:
            return ExportResult(False, self.output_path or "", error="Tidak ada rekaman aktif.")
        try:
            return pipe.finish(self._t0)
        except Exception as exc:
            pipe.abort(remove_file=False)
            return ExportResult(False, pipe.output_path, pipe.frames_written, error=str(exc))


class VirtualCamOutput:
    """Kirim frame ASCII secara real-time sebagai Virtual Camera (Zoom / Google Meet / Discord / OBS)."""

    def __init__(self, width: int = 1280, height: int = 720, fps: int = 30) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._cam = None
        self._canvas: Optional[np.ndarray] = None
        self.device_name: str = ""
        self.last_error: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self._cam is not None

    def start(self) -> bool:
        if self._cam is not None:
            return True
        try:
            import pyvirtualcam
        except ImportError:
            self.last_error = "Pustaka 'pyvirtualcam' belum terpasang.\nJalankan: pip install pyvirtualcam"
            return False

        try:
            self._cam = pyvirtualcam.Camera(
                width=self.width,
                height=self.height,
                fps=self.fps,
                fmt=pyvirtualcam.PixelFormat.RGB,
            )
            self._canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
            self.device_name = getattr(self._cam, "device", "Virtual Camera") or "Virtual Camera"
            self.last_error = None
            return True
        except Exception as exc:
            self._cam = None
            self._canvas = None
            if os.name == "nt":
                hint = (
                    "\n\nPastikan OBS Studio (OBS Virtual Camera) atau UnityCapture sudah terpasang "
                    "dan Virtual Camera tidak sedang dipakai aplikasi lain."
                )
            elif sys.platform == "darwin":
                hint = (
                    "\n\nDi macOS: pastikan OBS Studio sudah terpasang dan jalankan OBS Virtual Camera "
                    "minimal sekali agar ekstensi kamera terdaftar di macOS."
                )
            else:
                hint = "\n\nDi Linux: pastikan modul kernel v4l2loopback sudah aktif."
            self.last_error = f"Gagal membuka Virtual Camera:\n{exc}{hint}"
            return False

    def send_frame(self, rgb_frame: np.ndarray) -> bool:
        if self._cam is None or self._canvas is None:
            return False
        try:
            ih, iw = rgb_frame.shape[:2]
            if ih <= 0 or iw <= 0:
                return False
            self._canvas[:] = (11, 13, 18)
            scale = min(self.width / float(iw), self.height / float(ih))
            nw = max(1, min(self.width, int(round(iw * scale))))
            nh = max(1, min(self.height, int(round(ih * scale))))
            resized = cv2.resize(
                rgb_frame, (nw, nh),
                interpolation=(cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR),
            )
            ox = (self.width - nw) // 2
            oy = (self.height - nh) // 2
            self._canvas[oy : oy + nh, ox : ox + nw] = resized
            self._cam.send(self._canvas)
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.stop()
            return False

    def stop(self) -> None:
        cam, self._cam = self._cam, None
        self._canvas = None
        self.device_name = ""
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass

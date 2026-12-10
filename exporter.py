"""
Modul ekspor Video (.mp4 H.264 + Audio Asli) & Animasi GIF (.gif) berkualitas tinggi
menggunakan pipeline raw-RGB langsung ke FFmpeg (zero temp file, kompatibel universal).
"""

from __future__ import annotations

import gc
import math
import os
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image

from ascii_engine import AsciiConfig, AsciiConverter, SubjectSegmenter, load_image_bgr


CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


@dataclass
class ExportOptions:
    output_path: str
    include_audio: bool = True
    split_view: bool = False
    crf: int = 18  # Kualitas H.264 ekstra tajam untuk detail tinggi / Braille / Kalimat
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


def _ensure_even_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Pastikan lebar & tinggi kelipatan 2 (syarat wajib yuv420p H.264)."""
    h, w = img_rgb.shape[:2]
    pad_b = h % 2
    pad_r = w % 2
    if pad_b or pad_r:
        return cv2.copyMakeBorder(img_rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)
    return img_rgb


def _compose_split_export(orig_bgr: np.ndarray, ascii_rgb: np.ndarray, grid_shape: tuple[int, int]) -> np.ndarray:
    """Gabungkan Video Asli (kiri) dan Hasil ASCII (kanan) untuk ekspor Split View."""
    ah, aw = ascii_rgb.shape[:2]
    orig_rgb = cv2.cvtColor(
        cv2.resize(orig_bgr, (aw, ah), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    )
    left = orig_rgb.copy()
    right = ascii_rgb.copy()

    def draw_tag(im: np.ndarray, text: str) -> None:
        tw = len(text) * 9 + 18
        cv2.rectangle(im, (10, 10), (10 + tw, 36), (16, 20, 28), -1)
        cv2.rectangle(im, (10, 10), (10 + tw, 36), (62, 74, 96), 1)
        cv2.putText(im, text, (18, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (232, 238, 246), 1, cv2.LINE_AA)

    draw_tag(left, "VIDEO ASLI")
    draw_tag(right, f"ASCII ({grid_shape[1]}x{grid_shape[0]})")

    sep = np.full((ah, 8, 3), (15, 17, 23), dtype=np.uint8)
    return np.hstack([left, sep, right])


def _drain_stderr(pipe, buffer_lines: list[str]) -> None:
    """Kuras stderr FFmpeg di background thread agar buffer pipe tidak pernah deadlock."""
    try:
        for raw in iter(pipe.readline, b""):
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                buffer_lines.append(line)
                if len(buffer_lines) > 40:
                    buffer_lines.pop(0)
    except Exception:
        pass


def export_video_ascii(
    source_video_path: str,
    config: AsciiConfig,
    options: ExportOptions,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ExportResult:
    """
    Konversi seluruh video sumber menjadi file `.mp4` (H.264 + audio asli opsional)
    atau `.gif` (adaptive palettegen/paletteuse) dalam satu kali jalan.
    """
    t0 = time.perf_counter()
    if not os.path.exists(source_video_path):
        return ExportResult(False, options.output_path, error="File video sumber tidak ditemukan.")

    cap = cv2.VideoCapture(source_video_path)
    if not cap.isOpened():
        return ExportResult(False, options.output_path, error="Tidak dapat membuka file video sumber.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or math.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    is_gif = options.output_path.lower().endswith(".gif")
    export_cfg = replace(config)
    converter = AsciiConverter(font_size=14)
    segmenter: Optional[SubjectSegmenter] = None

    if export_cfg.bg_mode in ("subject_only", "hybrid_bg"):
        segmenter = SubjectSegmenter()
        if not segmenter.load():
            cap.release()
            return ExportResult(
                False,
                options.output_path,
                error=f"Gagal memuat model AI segmentasi: {segmenter.load_error}",
            )

    proc: Optional[subprocess.Popen] = None
    stderr_lines: list[str] = []
    stderr_thread: Optional[threading.Thread] = None
    frames_written = 0

    try:
        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            return ExportResult(False, options.output_path, error="Video kosong atau tidak dapat dibaca.")

        first_composed, first_grid = converter.render_composed_frame(
            first_frame, export_cfg, segmenter=segmenter, t_sec=0.0
        )
        if options.split_view:
            first_composed = _compose_split_export(first_frame, first_composed, first_grid.shape)
        first_composed = _ensure_even_rgb(first_composed)
        out_h, out_w = first_composed.shape[:2]

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(options.output_path)), exist_ok=True)

        # Untuk GIF, cukup kirim di frame-rate efektif agar proses jauh lebih cepat
        step = 1
        pipe_fps = fps
        if is_gif and fps > options.gif_fps:
            step = max(1, int(round(fps / options.gif_fps)))
            pipe_fps = fps / step

        if is_gif:
            vf = (
                f"scale='min({options.gif_max_width},iw)':-1:flags=lanczos,"
                f"split[s0][s1];"
                f"[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
            )
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{out_w}x{out_h}",
                "-r", f"{pipe_fps:.6f}",
                "-i", "pipe:0",
                "-vf", vf,
                "-loop", "0",
                options.output_path,
            ]
        else:
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{out_w}x{out_h}",
                "-r", f"{fps:.6f}",
                "-i", "pipe:0",
            ]
            if options.include_audio:
                cmd += [
                    "-i", source_video_path,
                    "-map", "0:v:0",
                    "-map", "1:a:0?",
                    "-c:a", "aac",
                    "-b:a", "192k",
                    "-shortest",
                ]
            cmd += [
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-crf", str(options.crf),
                "-preset", "fast",
                "-movflags", "+faststart",
                options.output_path,
            ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr, stderr_lines), daemon=True)
        stderr_thread.start()

        assert proc.stdin is not None
        proc.stdin.write(first_composed.tobytes())
        frames_written = 1
        src_idx = 1

        if progress_callback:
            progress_callback(src_idx, max(src_idx, total_frames), 0.0)

        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise _ExportCancelled()

            if step > 1:
                for _ in range(step - 1):
                    if not cap.grab():
                        break
                    src_idx += 1

            ret, frame = cap.read()
            if not ret or frame is None:
                break
            src_idx += 1

            composed, grid = converter.render_composed_frame(
                frame, export_cfg, segmenter=segmenter, t_sec=src_idx / max(1.0, fps)
            )
            if options.split_view:
                composed = _compose_split_export(frame, composed, grid.shape)
            composed = _ensure_even_rgb(composed)

            if composed.shape[1] != out_w or composed.shape[0] != out_h:
                composed = cv2.resize(composed, (out_w, out_h), interpolation=cv2.INTER_AREA)

            proc.stdin.write(composed.tobytes())
            frames_written += 1

            if progress_callback and (frames_written % 3 == 0 or src_idx >= total_frames):
                elapsed = max(0.01, time.perf_counter() - t0)
                est_total = max(src_idx, total_frames)
                rate = src_idx / elapsed
                eta = max(0.0, (est_total - src_idx) / max(0.1, rate))
                progress_callback(src_idx, est_total, eta)

        proc.stdin.close()
        ret_code = proc.wait()
        if stderr_thread:
            stderr_thread.join(timeout=2.0)

        if ret_code != 0:
            err_tail = "\n".join(stderr_lines[-5:]) if stderr_lines else f"FFmpeg exit code {ret_code}"
            return ExportResult(False, options.output_path, frames_written=frames_written, error=err_tail)

        elapsed = time.perf_counter() - t0
        size_b = os.path.getsize(options.output_path) if os.path.exists(options.output_path) else 0
        if progress_callback:
            progress_callback(max(src_idx, total_frames), max(src_idx, total_frames), 0.0)
        return ExportResult(
            success=True,
            output_path=options.output_path,
            frames_written=frames_written,
            elapsed_sec=elapsed,
            file_size_bytes=size_b,
        )

    except _ExportCancelled:
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                pass
        if os.path.exists(options.output_path):
            try:
                os.remove(options.output_path)
            except OSError:
                pass
        return ExportResult(False, options.output_path, frames_written=frames_written, cancelled=True)

    except Exception as exc:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        return ExportResult(False, options.output_path, frames_written=frames_written, error=str(exc))

    finally:
        cap.release()
        if segmenter is not None:
            segmenter.close()
        gc.collect()


class _ExportCancelled(Exception):
    pass


def export_image_ascii(
    source_image_path: str,
    config: AsciiConfig,
    options: ExportOptions,
    duration_sec: float = 4.0,
    fps: float = 20.0,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ExportResult:
    """
    Export file foto menjadi:
    - Gambar resolusi tinggi (.png / .jpg / .webp)
    - Teks ASCII/Braille/Kalimat murni (.txt)
    - Animasi 4 detik (.gif / .mp4 H.264) untuk foto dengan Kalimat bergerak atau Efek Distorsi!
    """
    t0 = time.perf_counter()
    photo_bgr = load_image_bgr(source_image_path)
    if photo_bgr is None:
        return ExportResult(False, options.output_path, error="Tidak dapat membaca file foto sumber.")

    export_cfg = replace(config)
    converter = AsciiConverter(font_size=14)
    segmenter: Optional[SubjectSegmenter] = None

    if export_cfg.bg_mode in ("subject_only", "hybrid_bg"):
        segmenter = SubjectSegmenter()
        if not segmenter.load():
            return ExportResult(
                False,
                options.output_path,
                error=f"Gagal memuat model AI segmentasi: {segmenter.load_error}",
            )

    ext = os.path.splitext(options.output_path)[1].lower()
    os.makedirs(os.path.dirname(os.path.abspath(options.output_path)), exist_ok=True)

    proc: Optional[subprocess.Popen] = None
    stderr_lines: list[str] = []
    stderr_thread: Optional[threading.Thread] = None
    frames_written = 0

    try:
        # 1. Export Statis (.txt / .png / .jpg / .webp)
        if ext in (".txt", ".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            composed, grid = converter.render_composed_frame(photo_bgr, export_cfg, segmenter=segmenter, t_sec=0.0)
            if ext == ".txt":
                txt = converter.frame_to_text(grid, export_cfg)
                with open(options.output_path, "w", encoding="utf-8") as f:
                    f.write(txt)
            else:
                if options.split_view:
                    composed = _compose_split_export(photo_bgr, composed, grid.shape)
                Image.fromarray(composed).save(options.output_path)

            if progress_callback:
                progress_callback(1, 1, 0.0)
            size_b = os.path.getsize(options.output_path) if os.path.exists(options.output_path) else 0
            return ExportResult(
                success=True,
                output_path=options.output_path,
                frames_written=1,
                elapsed_sec=time.perf_counter() - t0,
                file_size_bytes=size_b,
            )

        # 2. Export Foto Animasi (.gif / .mp4) — untuk efek Kalimat bergerak / Distorsi pada foto!
        is_gif = ext == ".gif"
        eff_fps = min(options.gif_fps, fps) if is_gif else fps
        total_frames = max(10, int(round(duration_sec * eff_fps)))

        first_composed, first_grid = converter.render_composed_frame(
            photo_bgr, export_cfg, segmenter=segmenter, t_sec=0.0
        )
        if options.split_view:
            first_composed = _compose_split_export(photo_bgr, first_composed, first_grid.shape)
        first_composed = _ensure_even_rgb(first_composed)
        out_h, out_w = first_composed.shape[:2]

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        if is_gif:
            vf = (
                f"scale='min({options.gif_max_width},iw)':-1:flags=lanczos,"
                f"split[s0][s1];"
                f"[s0]palettegen=max_colors=128:stats_mode=diff[p];"
                f"[s1][p]paletteuse=dither=bayer:bayer_scale=3"
            )
            cmd = [
                ffmpeg_exe, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{eff_fps:.4f}",
                "-i", "pipe:0",
                "-vf", vf, "-loop", "0",
                options.output_path,
            ]
        else:
            cmd = [
                ffmpeg_exe, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", f"{eff_fps:.4f}",
                "-i", "pipe:0",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", str(options.crf), "-preset", "fast",
                "-movflags", "+faststart",
                options.output_path,
            ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        stderr_thread = threading.Thread(target=_drain_stderr, args=(proc.stderr, stderr_lines), daemon=True)
        stderr_thread.start()

        assert proc.stdin is not None
        for i in range(total_frames):
            if cancel_event is not None and cancel_event.is_set():
                raise _ExportCancelled()

            if i == 0:
                frame_rgb = first_composed
            else:
                composed, grid = converter.render_composed_frame(
                    photo_bgr, export_cfg, segmenter=segmenter, t_sec=i / eff_fps
                )
                if options.split_view:
                    composed = _compose_split_export(photo_bgr, composed, grid.shape)
                frame_rgb = _ensure_even_rgb(composed)
                if frame_rgb.shape[1] != out_w or frame_rgb.shape[0] != out_h:
                    frame_rgb = cv2.resize(frame_rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)

            proc.stdin.write(frame_rgb.tobytes())
            frames_written += 1

            if progress_callback and (frames_written % 2 == 0 or frames_written == total_frames):
                elapsed = max(0.01, time.perf_counter() - t0)
                eta = max(0.0, (total_frames - frames_written) / max(0.1, frames_written / elapsed))
                progress_callback(frames_written, total_frames, eta)

        proc.stdin.close()
        rc = proc.wait()
        if stderr_thread:
            stderr_thread.join(timeout=2.0)

        if rc != 0:
            err_tail = "\n".join(stderr_lines[-5:]) if stderr_lines else f"FFmpeg exit code {rc}"
            return ExportResult(False, options.output_path, frames_written=frames_written, error=err_tail)

        size_b = os.path.getsize(options.output_path) if os.path.exists(options.output_path) else 0
        return ExportResult(
            success=True,
            output_path=options.output_path,
            frames_written=frames_written,
            elapsed_sec=time.perf_counter() - t0,
            file_size_bytes=size_b,
        )

    except _ExportCancelled:
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                pass
        if os.path.exists(options.output_path):
            try:
                os.remove(options.output_path)
            except OSError:
                pass
        return ExportResult(False, options.output_path, frames_written=frames_written, cancelled=True)

    except Exception as exc:
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        return ExportResult(False, options.output_path, frames_written=frames_written, error=str(exc))

    finally:
        if segmenter is not None:
            segmenter.close()
        gc.collect()


class LiveWebcamRecorder:
    """Perekam real-time untuk menyimpan hasil Live Webcam ASCII langsung ke .mp4 H.264."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_lines: list[str] = []
        self._stderr_thread: Optional[threading.Thread] = None
        self._width: int = 0
        self._height: int = 0
        self.output_path: Optional[str] = None
        self.frames_written: int = 0
        self.started_at: float = 0.0

    @property
    def is_recording(self) -> bool:
        return self._proc is not None

    def start(self, output_path: str, sample_rgb: np.ndarray, fps: float = 24.0) -> None:
        if self.is_recording:
            self.stop()

        even = _ensure_even_rgb(sample_rgb)
        self._height, self._width = even.shape[:2]
        self.output_path = output_path
        self.frames_written = 0
        self.started_at = time.perf_counter()
        self._stderr_lines = []

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self._width}x{self._height}",
            "-r", f"{fps:.2f}",
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-preset", "ultrafast",
            "-movflags", "+faststart",
            output_path,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        self._stderr_thread = threading.Thread(
            target=_drain_stderr, args=(self._proc.stderr, self._stderr_lines), daemon=True
        )
        self._stderr_thread.start()

    def write_frame(self, rgb_frame: np.ndarray) -> None:
        if not self.is_recording or self._proc is None or self._proc.stdin is None:
            return
        frame = _ensure_even_rgb(rgb_frame)
        if frame.shape[1] != self._width or frame.shape[0] != self._height:
            frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_AREA)
        try:
            self._proc.stdin.write(frame.tobytes())
            self.frames_written += 1
        except BrokenPipeError:
            self.stop()

    def stop(self) -> ExportResult:
        path = self.output_path or ""
        elapsed = max(0.0, time.perf_counter() - self.started_at) if self.started_at else 0.0
        if self._proc is None:
            return ExportResult(False, path, error="Tidak ada rekaman aktif.")

        proc = self._proc
        self._proc = None
        try:
            if proc.stdin:
                proc.stdin.close()
            rc = proc.wait(timeout=10.0)
            if self._stderr_thread:
                self._stderr_thread.join(timeout=2.0)
            if rc != 0:
                err = "\n".join(self._stderr_lines[-4:]) or f"FFmpeg exit code {rc}"
                return ExportResult(False, path, frames_written=self.frames_written, error=err)
            size_b = os.path.getsize(path) if os.path.exists(path) else 0
            return ExportResult(
                success=True,
                output_path=path,
                frames_written=self.frames_written,
                elapsed_sec=elapsed,
                file_size_bytes=size_b,
            )
        except Exception as exc:
            try:
                proc.terminate()
            except Exception:
                pass
            return ExportResult(False, path, frames_written=self.frames_written, error=str(exc))

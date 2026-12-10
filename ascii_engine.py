"""
Core engine untuk konversi Video/Webcam ke ASCII Art berkualitas tinggi.
Mendukung:
- Kalibrasi kepadatan karakter (Perceptual Density LUT) berbasis font monospace
- Auto-Enhance (CLAHE + Edge Sharpening + Area Downsampling)
- Segmentasi Subjek/Latar AI (MediaPipe Selfie Segmenter) dengan temporal smoothing
  untuk mode Fokus Subjek (Hapus BG) & Hybrid (BG ASCII)
- Fast Glyph Atlas + OpenCV SIMD Renderer untuk live preview 60 FPS
- ANSI TrueColor Terminal Player dengan sinkronisasi FPS real-time & kontrol keyboard
"""

from __future__ import annotations

import ctypes
import math
import os
import queue
import shutil
import sys
import threading
import time
from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CHARSET_PRESETS: Dict[str, Tuple[str, str]] = {
    "detail": (
        "Halus (Detail Tinggi)",
        "".join(chr(c) for c in range(32, 127)),
    ),
    "braille": (
        "Ultra-HD Braille (2x4)",
        "",
    ),
    "kalimat": (
        "Kalimat Kustom (Teks)",
        "",
    ),
    "blok": (
        "Blok Modern (░▒▓█)",
        " ░▒▓█",
    ),
    "standar": (
        "Standar Klasik",
        " .,:;irsXA253hMHGS#9B&@",
    ),
    "minimal": (
        "Minimalis",
        " .:-=+*#%@",
    ),
}

DEFAULT_CUSTOM_TEXT = "ASCII STUDIO - PYTHON VIDEO - "

# 4x4 Bayer ordered dithering matrix (normalisasi 0..255) untuk gradasi Ultra-HD Braille halus
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + 0.5
) * (255.0 / 16.0)

COLOR_MODES: Dict[str, Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = {
    # key: (Label, Foreground RGB, Background RGB)
    "mono": ("Putih Klasik", (236, 240, 245), (13, 15, 20)),
    "rgb": ("Warna Asli (RGB)", (255, 255, 255), (11, 13, 18)),
    "matrix": ("Matrix Hijau", (60, 255, 120), (8, 15, 10)),
    "amber": ("Retro Amber", (255, 184, 52), (16, 12, 8)),
}

BG_MODES: Dict[str, str] = {
    "normal": "Normal (Penuh)",
    "subject_only": "Fokus Subjek (Hapus BG)",
    "hybrid_bg": "Hybrid (BG ASCII)",
}

DISTORTION_MODES: Dict[str, str] = {
    "none": "Normal (Tanpa Distorsi)",
    "glitch": "Glitch Cyberpunk",
    "wave": "Gelombang (Wave)",
    "crt": "CRT / VHS Retro",
    "fisheye": "Fisheye (Cembung)",
    "swirl": "Pusaran (Spiral)",
}

TEXT_MOTION_MODES: Dict[str, str] = {
    "scroll_left": "Jalan Kiri (←)",
    "scroll_right": "Jalan Kanan (→)",
    "rain_down": "Hujan Matrix (↓)",
    "diagonal": "Diagonal (↘)",
    "static": "Diam (Statis)",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def load_image_bgr(path: str, max_dim: int = 1920) -> Optional[np.ndarray]:
    """Baca foto aman-Unicode & batasi dimensi ekstrem (misal 24MP -> 1920px) agar RAM tetap ringan."""
    if not os.path.exists(path):
        return None
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        if raw.size == 0:
            return None
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            return None
        h, w = img.shape[:2]
        longest = max(h, w)
        if max_dim > 0 and longest > max_dim:
            scale = max_dim / float(longest)
            img = cv2.resize(
                img,
                (max(2, int(round(w * scale))), max(2, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        return img
    except Exception:
        return None


@dataclass
class AsciiConfig:
    width: int = 180
    contrast: float = 1.15
    brightness: int = 0
    charset_key: str = "detail"
    color_mode: str = "rgb"
    bg_mode: str = "normal"
    distortion_mode: str = "none"
    distortion_strength: float = 0.55
    custom_text: str = DEFAULT_CUSTOM_TEXT
    text_motion: str = "scroll_left"
    enhance: bool = True
    invert: bool = False
    speed: float = 1.0


def _load_monospace_font(font_size: int = 14, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\consolab.ttf",
            r"C:\Windows\Fonts\courbd.ttf",
            r"C:\Windows\Fonts\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\consola.ttf",
            r"C:\Windows\Fonts\lucon.ttf",
            r"C:\Windows\Fonts\cour.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, font_size)
            except OSError:
                continue
    return ImageFont.load_default()


def _enable_windows_ansi() -> None:
    """Aktifkan Virtual Terminal Processing & UTF-8 di Windows agar ANSI TrueColor dan Unicode lancar."""
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_ulong()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
        except Exception:
            os.system("")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class SubjectSegmenter:
    """
    Wrapper lazy-load untuk MediaPipe Selfie Segmenter (`selfie_segmenter.tflite`).
    Menghasilkan soft alpha mask subjek [0.0..1.0] dengan temporal smoothing agar tidak berkedip.
    """

    def __init__(self, model_path: Optional[str] = None, smoothing: float = 0.65):
        if model_path is None:
            model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "selfie_segmenter.tflite")
        self.model_path = model_path
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self._segmenter = None
        self._mp = None
        self._lock = threading.Lock()
        self._prev_mask: Optional[np.ndarray] = None
        self._load_error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._segmenter is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def load(self) -> bool:
        """Muat model TFLite secara thread-safe (dapat dipanggil di background thread)."""
        with self._lock:
            if self._segmenter is not None:
                return True
            if not os.path.exists(self.model_path):
                self._load_error = f"Model tidak ditemukan: {os.path.basename(self.model_path)}"
                return False
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_python
                from mediapipe.tasks.python import vision

                opts = vision.ImageSegmenterOptions(
                    base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
                    output_confidence_masks=True,
                )
                self._segmenter = vision.ImageSegmenter.create_from_options(opts)
                self._mp = mp
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                return False

    def reset(self) -> None:
        """Reset riwayat smoothing saat ganti video, seek, atau mulai export."""
        with self._lock:
            self._prev_mask = None

    def get_mask(self, frame_bgr: np.ndarray, out_size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
        """
        Kembalikan float32 foreground mask (H, W) dalam rentang [0.0, 1.0].
        `out_size` adalah (width, height) opsional; jika None mengikuti ukuran frame_bgr.
        """
        if not self.is_ready and not self.load():
            return None

        with self._lock:
            if self._segmenter is None or self._mp is None:
                return None

            # Inferensi di 256x256 (ukuran native model) untuk kecepatan maksimal (~5ms CPU)
            small_rgb = cv2.cvtColor(
                cv2.resize(frame_bgr, (256, 256), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small_rgb)
            res = self._segmenter.segment(mp_img)
            if not res.confidence_masks:
                return None

            mask = res.confidence_masks[0].numpy_view().squeeze().astype(np.float32)

            # Temporal smoothing (EMA) untuk mengurangi jitter di tepi subjek
            if self._prev_mask is not None and self._prev_mask.shape == mask.shape and self.smoothing > 0:
                mask = self.smoothing * mask + (1.0 - self.smoothing) * self._prev_mask
            self._prev_mask = mask.copy()

        # Haluskan tepi alpha & rapikan kontras mask
        mask = cv2.GaussianBlur(mask, (7, 7), 0)
        mask = np.clip((mask - 0.18) / 0.64, 0.0, 1.0).astype(np.float32)

        if out_size is not None:
            tw, th = out_size
            if mask.shape[1] != tw or mask.shape[0] != th:
                mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_LINEAR)
        else:
            fh, fw = frame_bgr.shape[:2]
            if mask.shape[1] != fw or mask.shape[0] != fh:
                mask = cv2.resize(mask, (fw, fh), interpolation=cv2.INTER_LINEAR)

        return mask

    def close(self) -> None:
        with self._lock:
            if self._segmenter is not None:
                try:
                    self._segmenter.close()
                except Exception:
                    pass
                self._segmenter = None
                self._prev_mask = None


class GlyphPack:
    """Menyimpan atlas bitmap karakter & Look-Up Table (LUT) 256-level berbasis kepadatan piksel nyata."""

    def __init__(
        self,
        raw_chars: str,
        font: ImageFont.ImageFont,
        gw: int,
        gh: int,
        mode: str = "ascii",
    ):
        self.gw = gw
        self.gh = gh
        self.mode = mode
        self.char_to_idx: Dict[str, int] = {}

        if mode == "blok":
            self.chars = " ░▒▓█"
            self.atlas = self._build_block_atlas(gw, gh)
            self.lut = np.clip((np.arange(256, dtype=np.int32) * 5) // 256, 0, 4).astype(np.uint8)
        elif mode == "braille":
            self.chars = "".join(chr(0x2800 + i) for i in range(256))
            self.atlas = self._build_braille_atlas(gw, gh)
            self.lut = np.arange(256, dtype=np.uint8)
        elif mode == "kalimat":
            # Seluruh ASCII printable (32..126) agar kalimat kustom apa pun dapat dirender cepat
            printable = [chr(c) for c in range(32, 127)]
            glyphs = []
            for ch in printable:
                im = Image.new("L", (gw, gh), 0)
                if ch != " ":
                    draw = ImageDraw.Draw(im)
                    draw.text((0, 0), ch, 255, font=font)
                glyphs.append(np.asarray(im, dtype=np.uint8))
            self.chars = "".join(printable)
            self.atlas = np.stack(glyphs, axis=0)
            self.lut = np.arange(256, dtype=np.uint8)
            self.char_to_idx = {ch: i for i, ch in enumerate(printable)}
        else:
            chars_unique = list(dict.fromkeys(" " + raw_chars))
            raw_glyphs = []
            for ch in chars_unique:
                im = Image.new("L", (gw, gh), 0)
                if ch != " ":
                    draw = ImageDraw.Draw(im)
                    draw.text((0, 0), ch, 255, font=font)
                arr = np.asarray(im, dtype=np.uint8)
                raw_glyphs.append((arr.mean(), ch, arr))

            raw_glyphs.sort(key=lambda item: item[0])
            self.chars = "".join(item[1] for item in raw_glyphs)
            self.atlas = np.stack([item[2] for item in raw_glyphs], axis=0)

            dens = np.array([item[0] for item in raw_glyphs], dtype=np.float32)
            max_d = float(dens[-1]) if dens[-1] > 0 else 1.0
            norm_dens = (dens / max_d) * 255.0

            levels = np.arange(256, dtype=np.float32)[:, None]
            diffs = np.abs(levels - norm_dens[None, :])
            self.lut = np.argmin(diffs, axis=1).astype(np.uint8)

        self.char_array = np.array(list(self.chars), dtype="<U1")

    @staticmethod
    def _build_block_atlas(gw: int, gh: int) -> np.ndarray:
        """Buat glyph blok ( ░▒▓█) tanpa celah antar-sel agar preview blok sangat rapi."""
        atlas = np.zeros((5, gh, gw), dtype=np.uint8)
        yy, xx = np.ogrid[:gh, :gw]
        mask_25 = (yy % 2 == 0) & (xx % 2 == 0)
        atlas[1][mask_25] = 210
        atlas[1][~mask_25] = 35
        mask_50 = (yy + xx) % 2 == 0
        atlas[2][mask_50] = 235
        atlas[2][~mask_50] = 55
        mask_75 = ~((yy % 2 == 1) & (xx % 2 == 1))
        atlas[3][mask_75] = 245
        atlas[3][~mask_75] = 95
        atlas[4][:, :] = 255
        return atlas

    @staticmethod
    def _build_braille_atlas(gw: int, gh: int) -> np.ndarray:
        """Buat 256 pola titik Braille 2x4 anti-aliased (supersampled 4x) agar Ultra-HD sangat tajam."""
        ss = 4
        sw, sh = gw * ss, gh * ss
        dot_coords = [
            (int(round(sw * 0.28)), int(round(sh * 0.14))),  # bit 0 (r=0, c=0)
            (int(round(sw * 0.28)), int(round(sh * 0.38))),  # bit 1 (r=1, c=0)
            (int(round(sw * 0.28)), int(round(sh * 0.62))),  # bit 2 (r=2, c=0)
            (int(round(sw * 0.72)), int(round(sh * 0.14))),  # bit 3 (r=0, c=1)
            (int(round(sw * 0.72)), int(round(sh * 0.38))),  # bit 4 (r=1, c=1)
            (int(round(sw * 0.72)), int(round(sh * 0.62))),  # bit 5 (r=2, c=1)
            (int(round(sw * 0.28)), int(round(sh * 0.86))),  # bit 6 (r=3, c=0)
            (int(round(sw * 0.72)), int(round(sh * 0.86))),  # bit 7 (r=3, c=1)
        ]
        radius = max(2, int(round(min(sw / 4.2, sh / 8.2))))

        # Pre-render 8 layer titik tunggal lalu komposisikan 256 pola secara vektorisasi (tanpa 256 loop)
        single_dots = np.empty((8, gh, gw), dtype=np.uint8)
        for bit, (cx, cy) in enumerate(dot_coords):
            canvas = np.zeros((sh, sw), dtype=np.uint8)
            cv2.circle(canvas, (cx, cy), radius, 255, -1, cv2.LINE_AA)
            single_dots[bit] = cv2.resize(canvas, (gw, gh), interpolation=cv2.INTER_AREA)

        masks = np.arange(256, dtype=np.uint16)[:, None]
        bit_flags = ((masks >> np.arange(8, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)  # (256, 8)
        # (256, 8, 1, 1) * (1, 8, gh, gw) -> max sepanjang axis 1
        atlas = (bit_flags[:, :, None, None] * single_dots[None, :, :, :]).max(axis=1)
        return atlas


class _FontTier:
    """Satu tingkat ukuran font dengan lazy-loading GlyphPack agar startup instan & hemat RAM."""

    def __init__(self, font_size: int):
        self.font_size = font_size
        self.font = _load_monospace_font(font_size, bold=False)
        self._font_bold: Optional[ImageFont.FreeTypeFont | ImageFont.ImageFont] = None
        if hasattr(self.font, "getmetrics"):
            ascent, descent = self.font.getmetrics()
            gh = max(9, ascent + descent)
            gw = max(5, int(round(self.font.getlength("M"))))
        else:
            gw, gh = (8, 15) if font_size >= 13 else (6, 11)

        self.gw = gw
        self.gh = gh
        self.char_aspect = gw / float(gh)
        self.packs: Dict[str, GlyphPack] = {}

    def get_pack(self, key: str) -> GlyphPack:
        if key not in CHARSET_PRESETS:
            key = "detail"
        pack = self.packs.get(key)
        if pack is None:
            _label, chars = CHARSET_PRESETS[key]
            mode = key if key in ("blok", "braille", "kalimat") else "ascii"
            if mode == "kalimat":
                if self._font_bold is None:
                    self._font_bold = _load_monospace_font(self.font_size, bold=True)
                use_font = self._font_bold
            else:
                use_font = self.font
            pack = GlyphPack(raw_chars=chars, font=use_font, gw=self.gw, gh=self.gh, mode=mode)
            self.packs[key] = pack
        return pack


class DistortionEngine:
    """
    Mesin efek distorsi real-time ultra-cepat (<2ms) dengan buffer reusable,
    wave 1D separabel, polar basis swirl precomputed, dan in-place RGB split.
    """

    def __init__(self) -> None:
        self._static_key: Optional[Tuple[int, int, str, int]] = None
        self._static_mx: Optional[np.ndarray] = None
        self._static_my: Optional[np.ndarray] = None

        self._wave_shape: Optional[Tuple[int, int]] = None
        self._wave_x_base: Optional[np.ndarray] = None
        self._wave_y_base: Optional[np.ndarray] = None
        self._wave_x_norm: Optional[np.ndarray] = None
        self._wave_y_norm: Optional[np.ndarray] = None
        self._wave_mx: Optional[np.ndarray] = None
        self._wave_my: Optional[np.ndarray] = None

        self._swirl_shape: Optional[Tuple[int, int]] = None
        self._swirl_nx: Optional[np.ndarray] = None
        self._swirl_ny: Optional[np.ndarray] = None
        self._swirl_decay: Optional[np.ndarray] = None
        self._swirl_mx: Optional[np.ndarray] = None
        self._swirl_my: Optional[np.ndarray] = None

    @staticmethod
    def _rgb_split_inplace(src: np.ndarray, out: np.ndarray, shift: int) -> None:
        """Geser kanal R kanan & B kiri langsung tanpa alokasi cv2.split/cv2.merge."""
        if shift <= 0 or shift >= src.shape[1]:
            np.copyto(out, src)
            return
        # Kanal G tetap
        out[:, :, 1] = src[:, :, 1]
        # Kanal R (index 2) geser kanan +shift
        out[:, shift:, 2] = src[:, :-shift, 2]
        out[:, :shift, 2] = src[:, -shift:, 2]
        # Kanal B (index 0) geser kiri -shift
        out[:, :-shift, 0] = src[:, shift:, 0]
        out[:, -shift:, 0] = src[:, :shift, 0]

    def _get_static_maps(self, h: int, w: int, mode: str, strength: float) -> Tuple[np.ndarray, np.ndarray]:
        q_str = int(round(strength * 20))
        key = (h, w, mode, q_str)
        if self._static_key == key and self._static_mx is not None and self._static_my is not None:
            return self._static_mx, self._static_my

        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        nx = (x - cx) / max(1.0, cx)
        ny = (y - cy) / max(1.0, cy)
        r2 = nx * nx + ny * ny
        s = float(np.clip(strength, 0.05, 1.0))

        if mode == "crt":
            factor = 1.0 + (0.28 * s) * r2
            map_x = cx + nx * factor * cx
            map_y = cy + ny * factor * cy
        else:  # fisheye
            r = np.sqrt(r2)
            power = 1.0 + 1.05 * s
            safe_r = np.maximum(r, 1e-6)
            scale = np.where(r > 1e-6, np.power(safe_r, power) / safe_r, 1.0)
            map_x = cx + nx * scale * cx
            map_y = cy + ny * scale * cy

        self._static_key = key
        self._static_mx = map_x.astype(np.float32)
        self._static_my = map_y.astype(np.float32)
        return self._static_mx, self._static_my

    def apply(
        self,
        frame_bgr: np.ndarray,
        mode: str,
        strength: float,
        t_sec: float = 0.0,
        max_work_w: int = 640,
    ) -> np.ndarray:
        if mode == "none" or strength <= 0.01:
            return frame_bgr

        s = float(np.clip(strength, 0.05, 1.0))
        orig_h, orig_w = frame_bgr.shape[:2]

        # Downscale adaptif sesuai kebutuhan grid agar remap jauh lebih cepat & hemat RAM
        work = frame_bgr
        cap_w = max(320, min(640, int(max_work_w)))
        if orig_w > cap_w:
            scale = cap_w / float(orig_w)
            work = cv2.resize(frame_bgr, (cap_w, max(2, int(round(orig_h * scale)))), interpolation=cv2.INTER_AREA)

        h, w = work.shape[:2]

        if mode == "glitch":
            tmp = work.copy()
            rng = np.random.default_rng(int(t_sec * 14.0) + 1337)
            n_slices = int(4 + 12 * s)
            max_shift = max(4, int(w * 0.14 * s))
            for _ in range(n_slices):
                y0 = int(rng.integers(0, max(1, h - 8)))
                bh = int(rng.integers(2, max(4, int(h * 0.075))))
                y1 = min(h, y0 + bh)
                shift = int(rng.integers(-max_shift, max_shift + 1))
                if shift > 0:
                    tmp[y0:y1, shift:] = work[y0:y1, :-shift]
                    tmp[y0:y1, :shift] = work[y0:y1, -shift:]
                elif shift < 0:
                    sh = -shift
                    tmp[y0:y1, :-sh] = work[y0:y1, sh:]
                    tmp[y0:y1, -sh:] = work[y0:y1, :sh]

            rgb_shift = max(2, int(w * 0.018 * s))
            out = np.empty_like(tmp)
            self._rgb_split_inplace(tmp, out, rgb_shift)

            if rng.random() < 0.55 + 0.35 * s:
                gy = int(rng.integers(0, h))
                y1 = min(h, gy + 2)
                cv2.add(out[gy:y1], (110.0 * s, 110.0 * s, 110.0 * s, 0.0), dst=out[gy:y1])
            return out

        if mode == "wave":
            if self._wave_shape != (h, w):
                self._wave_shape = (h, w)
                self._wave_x_base = np.arange(w, dtype=np.float32)[None, :]
                self._wave_y_base = np.arange(h, dtype=np.float32)[:, None]
                self._wave_x_norm = (self._wave_x_base / max(1.0, float(w))) * 12.0
                self._wave_y_norm = (self._wave_y_base / max(1.0, float(h))) * 18.0
                self._wave_mx = np.empty((h, w), dtype=np.float32)
                self._wave_my = np.empty((h, w), dtype=np.float32)

            assert self._wave_x_base is not None and self._wave_y_base is not None
            assert self._wave_x_norm is not None and self._wave_y_norm is not None
            assert self._wave_mx is not None and self._wave_my is not None

            # Hitung sin/cos hanya pada vektor 1D (h + w elemen, ratusan kali lebih ringan dari 2D!)
            dx_1d = (w * 0.045 * s) * np.sin(self._wave_y_norm + t_sec * 5.0)
            dy_1d = (h * 0.025 * s) * np.cos(self._wave_x_norm - t_sec * 3.6)
            np.add(self._wave_x_base, dx_1d, out=self._wave_mx)
            np.add(self._wave_y_base, dy_1d, out=self._wave_my)
            return cv2.remap(work, self._wave_mx, self._wave_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if mode == "crt":
            map_x, map_y = self._get_static_maps(h, w, "crt", s)
            warped = cv2.remap(work, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            shift = max(1, int(w * 0.008 * s))
            out = np.empty_like(warped)
            self._rgb_split_inplace(warped, out, shift)

            scan_dim = 1.0 - 0.32 * s
            cv2.multiply(out[::3], (scan_dim, scan_dim, scan_dim, 0.0), dst=out[::3])

            bar_y = int((t_sec * h * 0.35) % h)
            bar_h = max(3, int(h * 0.03))
            y1 = min(h, bar_y + bar_h)
            sh = max(1, int(6 * s))
            bar_copy = out[bar_y:y1].copy()
            out[bar_y:y1, sh:] = bar_copy[:, :-sh]
            out[bar_y:y1, :sh] = bar_copy[:, -sh:]
            cv2.add(out[bar_y:y1], (32.0 * s, 32.0 * s, 32.0 * s, 0.0), dst=out[bar_y:y1])
            return out

        if mode == "fisheye":
            map_x, map_y = self._get_static_maps(h, w, "fisheye", s)
            return cv2.remap(work, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

        if mode == "swirl":
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            if self._swirl_shape != (h, w):
                self._swirl_shape = (h, w)
                y, x = np.mgrid[0:h, 0:w].astype(np.float32)
                self._swirl_nx = (x - cx) / max(1.0, cx)
                self._swirl_ny = (y - cy) / max(1.0, cy)
                r2 = self._swirl_nx * self._swirl_nx + self._swirl_ny * self._swirl_ny
                self._swirl_decay = np.exp(-r2 / 0.42).astype(np.float32)
                self._swirl_mx = np.empty((h, w), dtype=np.float32)
                self._swirl_my = np.empty((h, w), dtype=np.float32)

            assert self._swirl_nx is not None and self._swirl_ny is not None
            assert self._swirl_decay is not None and self._swirl_mx is not None and self._swirl_my is not None

            animated_s = float(np.clip(s * (0.9 + 0.12 * math.sin(t_sec * 2.2)), 0.05, 1.0))
            angle = self._swirl_decay * (animated_s * 3.2)
            cos_a = np.cos(angle)
            sin_a = np.sin(angle)
            np.multiply(self._swirl_nx, cos_a, out=self._swirl_mx)
            self._swirl_mx -= self._swirl_ny * sin_a
            self._swirl_mx *= cx
            self._swirl_mx += cx
            np.multiply(self._swirl_nx, sin_a, out=self._swirl_my)
            self._swirl_my += self._swirl_ny * cos_a
            self._swirl_my *= cy
            self._swirl_my += cy
            return cv2.remap(work, self._swirl_mx, self._swirl_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        return work


class AsciiConverter:
    """Engine konversi frame video ke matriks ASCII/Braille/Kalimat dengan zero-alloc reusable buffers."""

    def __init__(self, font_size: int = 14):
        self.font_size = font_size
        self._tier_std = _FontTier(font_size)
        self._tier_hd: Optional[_FontTier] = None
        self.gw = self._tier_std.gw
        self.gh = self._tier_std.gh
        self.char_aspect = self._tier_std.char_aspect
        self.packs = self._tier_std.packs
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.distortion = DistortionEngine()

        # Scratch buffers minimal untuk render_preview_image (in-place, hemat RAM & zero HD churn)
        self._render_key: Optional[Tuple[int, int, int, int]] = None
        self._buf_glyphs: Optional[np.ndarray] = None
        self._buf_mask2d: Optional[np.ndarray] = None
        self._buf_fg: Optional[np.ndarray] = None
        self._buf_out: Optional[np.ndarray] = None

    def _get_tier(self, cols: int) -> _FontTier:
        if cols > 210:
            if self._tier_hd is None:
                self._tier_hd = _FontTier(max(10, self.font_size - 4))
            return self._tier_hd
        return self._tier_std

    def _ensure_render_buffers(self, rows: int, cols: int, gh: int, gw: int, need_fg: bool) -> None:
        key = (rows, cols, gh, gw)
        out_h, out_w = rows * gh, cols * gw
        if self._render_key != key:
            self._buf_glyphs = np.empty((rows, cols, gh, gw), dtype=np.uint8)
            self._buf_mask2d = np.empty((out_h, out_w), dtype=np.uint8)
            self._buf_out = np.empty((out_h, out_w, 3), dtype=np.uint8)
            self._buf_fg = np.empty((out_h, out_w, 3), dtype=np.uint8) if need_fg else None
            self._render_key = key
        elif need_fg and self._buf_fg is None:
            self._buf_fg = np.empty((out_h, out_w, 3), dtype=np.uint8)
        elif not need_fg and self._buf_fg is not None:
            self._buf_fg = None

    def compute_grid_size(
        self,
        frame_w: int,
        frame_h: int,
        target_cols: int,
        max_rows: Optional[int] = None,
    ) -> Tuple[int, int]:
        """Hitung ukuran grid (cols, rows) dengan mempertahankan rasio asli video."""
        cols = max(16, int(target_cols))
        tier = self._get_tier(cols)
        video_aspect = frame_h / max(1.0, float(frame_w))
        rows = max(8, int(round(cols * video_aspect * tier.char_aspect)))
        if max_rows is not None and rows > max_rows:
            rows = max(4, int(max_rows))
            cols = max(16, int(round(rows / max(0.05, video_aspect * tier.char_aspect))))
        return cols, rows

    def _apply_tone(self, gray: np.ndarray, config: AsciiConfig) -> np.ndarray:
        if config.contrast != 1.0 or config.brightness != 0:
            gray_f = (gray.astype(np.float32) - 128.0) * float(config.contrast) + 128.0 + float(config.brightness)
            gray = np.clip(gray_f, 0, 255).astype(np.uint8)
        if config.invert:
            gray = 255 - gray
        return gray

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        config: AsciiConfig,
        max_rows: Optional[int] = None,
        fg_mask: Optional[np.ndarray] = None,
        t_sec: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Konversi frame BGR OpenCV menjadi:
        - idx_grid: uint8 array (rows, cols) berisi index karakter / pola Braille
        - rgb_small: uint8 array (rows, cols, 3) berisi warna RGB tiap sel
        """
        if config.distortion_mode != "none":
            target_dist_w = config.width * 2 if config.charset_key == "braille" else config.width * 2
            frame_bgr = self.distortion.apply(
                frame_bgr,
                config.distortion_mode,
                config.distortion_strength,
                t_sec=t_sec,
                max_work_w=target_dist_w,
            )

        h, w = frame_bgr.shape[:2]
        cols, rows = self.compute_grid_size(w, h, config.width, max_rows=max_rows)
        tier = self._get_tier(cols)
        pack = tier.get_pack(config.charset_key)

        # === MODE 1: ULTRA-HD BRAILLE (2x4 sub-pixel per karakter = 8x lebih detail!) ===
        if config.charset_key == "braille":
            sub_w, sub_h = cols * 2, rows * 4
            sub_bgr = cv2.resize(frame_bgr, (sub_w, sub_h), interpolation=cv2.INTER_AREA)
            sub_gray = cv2.cvtColor(sub_bgr, cv2.COLOR_BGR2GRAY)
            if config.enhance:
                sub_gray = self._clahe.apply(sub_gray)
                blurred = cv2.GaussianBlur(sub_gray, (0, 0), 0.9)
                sub_gray = cv2.addWeighted(sub_gray, 1.4, blurred, -0.4, 0)

            sub_gray = self._apply_tone(sub_gray, config)

            # Bayer 4x4 Ordered Dithering agar gradasi bayangan Braille super halus
            bayer_tile = np.tile(_BAYER_4X4, ((sub_h + 3) // 4, (sub_w + 3) // 4))[:sub_h, :sub_w]
            on_bits = (sub_gray.astype(np.float32) > bayer_tile).astype(np.uint8)

            if config.bg_mode == "subject_only" and fg_mask is not None:
                sub_mask = cv2.resize(fg_mask, (sub_w, sub_h), interpolation=cv2.INTER_LINEAR)
                on_bits = np.where(sub_mask >= 0.35, on_bits, 0).astype(np.uint8)

            bits = on_bits.reshape(rows, 4, cols, 2)
            idx_grid = (
                (bits[:, 0, :, 0] << 0)
                | (bits[:, 1, :, 0] << 1)
                | (bits[:, 2, :, 0] << 2)
                | (bits[:, 0, :, 1] << 3)
                | (bits[:, 1, :, 1] << 4)
                | (bits[:, 2, :, 1] << 5)
                | (bits[:, 3, :, 0] << 6)
                | (bits[:, 3, :, 1] << 7)
            ).astype(np.uint8)

            small_bgr = cv2.resize(sub_bgr, (cols, rows), interpolation=cv2.INTER_AREA)
            rgb_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            if config.color_mode == "rgb":
                max_ch = np.maximum(rgb_small.max(axis=-1, keepdims=True).astype(np.float32), 48.0)
                vivid = np.clip(rgb_small.astype(np.float32) * (248.0 / max_ch), 0, 255)
                rgb_small = np.clip(vivid * 0.78 + rgb_small.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)
            return idx_grid, rgb_small

        # === PIPELINE UMUM (ASCII STANDAR / DETAIL / BLOK / KALIMAT KUSTOM) ===
        if config.enhance:
            mid_w = min(w, max(cols, cols * 2))
            mid_h = min(h, max(rows, rows * 2))
            mid_bgr = cv2.resize(frame_bgr, (mid_w, mid_h), interpolation=cv2.INTER_AREA)
            mid_gray = cv2.cvtColor(mid_bgr, cv2.COLOR_BGR2GRAY)

            mid_gray = self._clahe.apply(mid_gray)
            blurred = cv2.GaussianBlur(mid_gray, (0, 0), 1.0)
            mid_gray = cv2.addWeighted(mid_gray, 1.35, blurred, -0.35, 0)

            gray = cv2.resize(mid_gray, (cols, rows), interpolation=cv2.INTER_AREA)
            small_bgr = cv2.resize(mid_bgr, (cols, rows), interpolation=cv2.INTER_AREA)
        else:
            small_bgr = cv2.resize(frame_bgr, (cols, rows), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        gray = self._apply_tone(gray, config)
        rgb_small = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        # === MODE 2: KALIMAT KUSTOM (TEKS BERULANG BERGRADASI CAHAYA) ===
        if config.charset_key == "kalimat":
            raw_phrase = (config.custom_text or DEFAULT_CUSTOM_TEXT).replace("\n", " ").replace("\r", " ")
            if not raw_phrase.strip():
                raw_phrase = DEFAULT_CUSTOM_TEXT
            if not raw_phrase.endswith(" "):
                raw_phrase += " "

            # Petakan tiap huruf kalimat ke index GlyphPack ASCII printable
            seq_indices = np.array(
                [pack.char_to_idx.get(ch, pack.char_to_idx.get(" ", 0)) for ch in raw_phrase],
                dtype=np.uint8,
            )
            n_seq = max(1, len(seq_indices))
            rr, cc = np.ogrid[:rows, :cols]
            motion = config.text_motion
            step = int(round(t_sec * 12.0))  # ~12 karakter/detik agar nyaman dibaca & mulus

            if motion == "scroll_left":
                pos = (rr * cols + cc + step) % n_seq
            elif motion == "scroll_right":
                pos = (rr * cols + cc - step) % n_seq
            elif motion == "rain_down":
                # Tiap kolom jatuh ke bawah dengan fase organik & kecepatan bervariasi ala hujan Matrix
                col_idx = np.arange(cols, dtype=np.int32)
                col_phase = (col_idx * 13 + (col_idx * col_idx) * 3) % n_seq
                col_step = step * (1 + (col_idx % 2))
                pos = (rr - col_phase[None, :] - col_step[None, :]) % n_seq
            elif motion == "diagonal":
                pos = (rr * 2 + cc - step) % n_seq
            else:  # static
                pos = (rr * cols + cc) % n_seq

            tiled = seq_indices[pos]

            # Area sangat gelap atau background terhapus dibuat spasi kosong agar siluet super tajam
            visible_mask = gray >= 16
            if config.bg_mode == "subject_only" and fg_mask is not None:
                mask_grid = cv2.resize(fg_mask, (cols, rows), interpolation=cv2.INTER_AREA)
                visible_mask &= mask_grid >= 0.35

            idx_grid = np.where(visible_mask, tiled, 0).astype(np.uint8)

            # Modulasi kecerahan tiap huruf kalimat agar detail 256-level video tetap tajam & cerah
            lum = np.power(gray.astype(np.float32) / 255.0, 0.55)[:, :, None]
            if config.color_mode == "rgb":
                max_ch = np.maximum(rgb_small.max(axis=-1, keepdims=True).astype(np.float32), 42.0)
                vivid = np.clip(rgb_small.astype(np.float32) * (255.0 / max_ch), 0, 255)
                rgb_small = np.clip(vivid * lum, 0, 255).astype(np.uint8)
            else:
                _, (fr, fg, fb), _ = COLOR_MODES.get(config.color_mode, COLOR_MODES["mono"])
                base_col = np.array([[[fr, fg, fb]]], dtype=np.float32)
                rgb_small = np.clip(base_col * lum, 0, 255).astype(np.uint8)
            return idx_grid, rgb_small

        # === MODE 3: ASCII STANDAR / HALUS / BLOK / MINIMALIS ===
        idx_grid = pack.lut[gray]

        if config.bg_mode == "subject_only" and fg_mask is not None:
            mask_grid = cv2.resize(fg_mask, (cols, rows), interpolation=cv2.INTER_AREA)
            idx_grid = np.where(mask_grid >= 0.35, idx_grid, 0).astype(np.uint8)

        # Tambahan korupsi karakter ASCII tipis khusus mode Glitch Cyberpunk
        if config.distortion_mode == "glitch" and len(pack.chars) > 4:
            rng = np.random.default_rng(int(t_sec * 18.0) + 99)
            glitch_prob = 0.012 * float(np.clip(config.distortion_strength, 0.1, 1.0))
            corrupt_mask = (idx_grid > 0) & (rng.random(idx_grid.shape) < glitch_prob)
            if np.any(corrupt_mask):
                rand_idx = rng.integers(max(1, len(pack.chars) // 2), len(pack.chars), size=idx_grid.shape, dtype=np.uint8)
                idx_grid = np.where(corrupt_mask, rand_idx, idx_grid)

        if config.color_mode == "rgb":
            max_ch = np.maximum(rgb_small.max(axis=-1, keepdims=True).astype(np.float32), 48.0)
            vivid = np.clip(rgb_small.astype(np.float32) * (248.0 / max_ch), 0, 255)
            rgb_small = np.clip(vivid * 0.78 + rgb_small.astype(np.float32) * 0.22, 0, 255).astype(np.uint8)

        return idx_grid, rgb_small

    def render_preview_image(
        self,
        idx_grid: np.ndarray,
        rgb_small: np.ndarray,
        config: AsciiConfig,
    ) -> np.ndarray:
        """Render matriks ASCII/Braille/Kalimat ke gambar RGB (H, W, 3) dengan buffer reusable (zero per-frame HD alloc)."""
        rows, cols = idx_grid.shape
        tier = self._get_tier(cols)
        pack = tier.get_pack(config.charset_key)
        gh, gw = pack.gh, pack.gw
        out_w, out_h = cols * gw, rows * gh

        need_fg = config.color_mode == "rgb" or config.charset_key == "kalimat"
        self._ensure_render_buffers(rows, cols, gh, gw, need_fg=need_fg)
        assert self._buf_glyphs is not None and self._buf_mask2d is not None and self._buf_out is not None

        np.take(pack.atlas, idx_grid, axis=0, out=self._buf_glyphs)
        self._buf_mask2d.reshape(rows, gh, cols, gw)[:] = self._buf_glyphs.transpose(0, 2, 1, 3)
        cv2.cvtColor(self._buf_mask2d, cv2.COLOR_GRAY2RGB, dst=self._buf_out)
        _, (fr, fg, fb), (br, bg_g, bb) = COLOR_MODES.get(config.color_mode, COLOR_MODES["mono"])

        if config.charset_key == "kalimat":
            assert self._buf_fg is not None
            cv2.resize(rgb_small, (out_w, out_h), dst=self._buf_fg, interpolation=cv2.INTER_NEAREST)
            cv2.multiply(self._buf_out, self._buf_fg, dst=self._buf_out, scale=1.0 / 255.0)
            cv2.addWeighted(self._buf_out, 1.0, self._buf_fg, 0.16, 0.0, dst=self._buf_out)
        elif config.color_mode == "rgb":
            assert self._buf_fg is not None
            cv2.resize(rgb_small, (out_w, out_h), dst=self._buf_fg, interpolation=cv2.INTER_NEAREST)
            cv2.multiply(self._buf_out, self._buf_fg, dst=self._buf_out, scale=1.0 / 255.0)
        else:
            cv2.multiply(self._buf_out, (fr / 255.0, fg / 255.0, fb / 255.0, 0.0), dst=self._buf_out)

        cv2.add(self._buf_out, (float(br), float(bg_g), float(bb), 0.0), dst=self._buf_out)
        return self._buf_out

    def render_composed_frame(
        self,
        frame_bgr: np.ndarray,
        config: AsciiConfig,
        segmenter: Optional[SubjectSegmenter] = None,
        t_sec: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pipeline terpadu untuk UI Preview, Webcam, dan Export Video/GIF.
        Mengembalikan: (composed_rgb_image, idx_grid).
        """
        fg_mask: Optional[np.ndarray] = None
        if config.bg_mode in ("subject_only", "hybrid_bg") and segmenter is not None and segmenter.is_ready:
            fg_mask = segmenter.get_mask(frame_bgr, out_size=(256, 256))

        idx_grid, rgb_small = self.process_frame(frame_bgr, config, fg_mask=fg_mask, t_sec=t_sec)
        ascii_rgb = self.render_preview_image(idx_grid, rgb_small, config)

        if config.bg_mode == "hybrid_bg" and fg_mask is not None:
            out_h, out_w = ascii_rgb.shape[:2]
            orig_rgb = cv2.cvtColor(
                cv2.resize(frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            alpha = cv2.resize(fg_mask, (out_w, out_h), interpolation=cv2.INTER_LINEAR)[:, :, None]
            blended = orig_rgb.astype(np.float32) * alpha + ascii_rgb.astype(np.float32) * (1.0 - alpha)
            return np.clip(blended, 0, 255).astype(np.uint8), idx_grid

        return ascii_rgb, idx_grid

    def frame_to_text(self, idx_grid: np.ndarray, config: AsciiConfig) -> str:
        """Konversi matriks index karakter menjadi teks ASCII/Braille/Kalimat murni."""
        tier = self._get_tier(idx_grid.shape[1])
        pack = tier.get_pack(config.charset_key)
        char_mat = pack.char_array[idx_grid]
        return "\n".join("".join(row) for row in char_mat.tolist())

    def frame_to_ansi(self, idx_grid: np.ndarray, rgb_small: np.ndarray, config: AsciiConfig) -> str:
        """Format matriks ASCII/Braille/Kalimat ke string ANSI terminal bebas ghosting."""
        tier = self._get_tier(idx_grid.shape[1])
        pack = tier.get_pack(config.charset_key)
        char_mat = pack.char_array[idx_grid]
        rows_list = char_mat.tolist()

        if config.color_mode != "rgb" and config.charset_key != "kalimat":
            _, (fr, fg, fb), _ = COLOR_MODES.get(config.color_mode, COLOR_MODES["mono"])
            color_prefix = f"\x1b[38;2;{fr};{fg};{fb}m"
            lines = ["".join(row) for row in rows_list]
            return color_prefix + "\n".join(lines) + "\x1b[0m"

        out_lines = []
        rgb_list = rgb_small.tolist()
        for r_idx, char_row in enumerate(rows_list):
            color_row = rgb_list[r_idx]
            parts = []
            prev_r, prev_g, prev_b = -99, -99, -99
            for c_idx, ch in enumerate(char_row):
                if ch in (" ", "\u2800"):
                    parts.append(ch)
                    continue
                cr, cg, cb = color_row[c_idx]
                if abs(cr - prev_r) + abs(cg - prev_g) + abs(cb - prev_b) > 12:
                    parts.append(f"\x1b[38;2;{cr};{cg};{cb}m{ch}")
                    prev_r, prev_g, prev_b = cr, cg, cb
                else:
                    parts.append(ch)
            out_lines.append("".join(parts))

        return "\n".join(out_lines) + "\x1b[0m"


_DEMO_GRID_CACHE: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def generate_demo_frame(t: float, width: int = 640, height: int = 360) -> np.ndarray:
    """Animasi demo 3D kontras tinggi dengan cache grid koordinat agar nol alokasi meshgrid."""
    key = (width, height)
    cached = _DEMO_GRID_CACHE.get(key)
    if cached is None:
        x = np.linspace(-1.8, 1.8, width, dtype=np.float32)
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
        cached = np.meshgrid(x, y)
        _DEMO_GRID_CACHE[key] = cached
    xx, yy = cached

    angle = t * 1.4
    cx = xx * math.cos(angle * 0.4) - yy * math.sin(angle * 0.4)
    cy = xx * math.sin(angle * 0.4) + yy * math.cos(angle * 0.4)
    radius = np.sqrt(cx * cx + (cy * 1.35) ** 2)

    ring = np.exp(-((radius - (0.68 + 0.12 * math.sin(t * 2.0))) ** 2) / 0.045)
    waves = 0.5 + 0.5 * np.sin(cx * 5.0 + t * 2.5) * np.cos(cy * 5.0 - t * 1.8)
    core = np.exp(-(radius ** 2) / 0.08) * (0.6 + 0.4 * math.sin(t * 3.2))

    intensity = np.clip(ring * 0.85 + waves * 0.30 + core * 0.9, 0.0, 1.0)

    r = np.clip(intensity * (180 + 75 * np.sin(xx * 2.0 + t)), 0, 255).astype(np.uint8)
    g = np.clip(intensity * (190 + 65 * np.cos(yy * 2.5 - t * 1.3)), 0, 255).astype(np.uint8)
    b = np.clip(intensity * (230 + 25 * np.sin(radius * 4.0 - t * 2.0)), 0, 255).astype(np.uint8)

    frame_bgr = np.stack([b, g, r], axis=-1)
    cv2.putText(
        frame_bgr,
        "ASCII LIVE PREVIEW",
        (int(width * 0.20), int(height * 0.52)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (255, 255, 255),
        3,
        cv2.LINE_AA,
    )
    return frame_bgr


def _poll_terminal_key() -> Optional[str]:
    if os.name == "nt":
        import msvcrt

        if msvcrt.kbhit():
            ch = msvcrt.getch()
            if ch in (b"\x00", b"\xe0"):
                msvcrt.getch()
                return None
            if ch == b"\x1b":
                return "q"
            try:
                return ch.decode("utf-8", errors="ignore").lower()
            except Exception:
                return None
    return None


def play_video_terminal(
    video_path: str,
    config: Optional[AsciiConfig] = None,
    play_audio: bool = True,
) -> None:
    """
    Putar video atau tampilkan foto dalam mode ASCII langsung di Terminal dengan
    audio asli sinkron, auto-fit ukuran terminal, AI segmentasi, & distorsi live.
    """
    if not os.path.exists(video_path):
        print(f"Error: File tidak ditemukan -> {video_path}")
        return

    cfg = replace(config) if config is not None else AsciiConfig()
    converter = AsciiConverter(font_size=14)

    # Mode Foto di Terminal (mendukung animasi Kalimat bergerak & distorsi live)
    if is_image_file(video_path):
        photo_bgr = load_image_bgr(video_path)
        if photo_bgr is None:
            print(f"Error: Tidak dapat membaca file foto -> {video_path}")
            return

        segmenter: Optional[SubjectSegmenter] = None
        if cfg.bg_mode == "subject_only":
            print("Memuat model AI segmentasi subjek...")
            segmenter = SubjectSegmenter()
            if not segmenter.load():
                segmenter = None

        _enable_windows_ansi()
        charset_keys = list(CHARSET_PRESETS.keys())
        color_keys = list(COLOR_MODES.keys())
        dist_keys = list(DISTORTION_MODES.keys())
        fg_mask = segmenter.get_mask(photo_bgr, out_size=(256, 256)) if segmenter is not None else None

        sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
        sys.stdout.flush()
        t0 = time.perf_counter()
        try:
            while True:
                key = _poll_terminal_key()
                if key == "q":
                    break
                elif key == "d":
                    cur = dist_keys.index(cfg.distortion_mode) if cfg.distortion_mode in dist_keys else 0
                    cfg.distortion_mode = dist_keys[(cur + 1) % len(dist_keys)]
                elif key == "c":
                    cur = color_keys.index(cfg.color_mode) if cfg.color_mode in color_keys else 0
                    cfg.color_mode = color_keys[(cur + 1) % len(color_keys)]
                elif key == "s":
                    cur = charset_keys.index(cfg.charset_key) if cfg.charset_key in charset_keys else 0
                    cfg.charset_key = charset_keys[(cur + 1) % len(charset_keys)]
                elif key == "i":
                    cfg.invert = not cfg.invert
                elif key in ("+", "="):
                    cfg.contrast = min(2.5, round(cfg.contrast + 0.1, 2))
                elif key == "-":
                    cfg.contrast = max(0.5, round(cfg.contrast - 0.1, 2))

                term_size = shutil.get_terminal_size((120, 40))
                max_cols = max(20, term_size.columns - 1)
                max_rows = max(6, term_size.lines - 2)
                render_cfg = replace(cfg, width=max_cols)
                idx_grid, rgb_small = converter.process_frame(
                    photo_bgr, render_cfg, max_rows=max_rows, fg_mask=fg_mask, t_sec=time.perf_counter() - t0
                )
                ansi_art = converter.frame_to_ansi(idx_grid, rgb_small, render_cfg)
                hud = (
                    f" FOTO: {os.path.basename(video_path)} | {idx_grid.shape[1]}x{idx_grid.shape[0]}"
                    f" | {COLOR_MODES[cfg.color_mode][0]} | {CHARSET_PRESETS[cfg.charset_key][0]}"
                    f" | [D] Distorsi [C] Warna [S] Karakter [I] Invert [Q] Keluar"
                )[:max_cols].ljust(max_cols)
                sys.stdout.write(f"\x1b[H{ansi_art}\n\x1b[48;2;24;28;38m\x1b[38;2;200;210;225m{hud}\x1b[0m")
                sys.stdout.flush()
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        finally:
            if segmenter is not None:
                segmenter.close()
            sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
            sys.stdout.flush()
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Tidak dapat membuka file video -> {video_path}")
        return
    segmenter: Optional[SubjectSegmenter] = None
    if cfg.bg_mode == "subject_only":
        print("Memuat model AI segmentasi subjek...")
        segmenter = SubjectSegmenter()
        if not segmenter.load():
            print(f"Peringatan: Segmentasi tidak aktif ({segmenter.load_error})")
            segmenter = None

    audio_player = None
    if play_audio:
        try:
            from audio_player import VideoAudioPlayer

            audio_player = VideoAudioPlayer(loop=False)
            audio_player.load_sync(video_path, start_playing=False)
        except Exception:
            audio_player = None

    _enable_windows_ansi()

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or math.isnan(fps):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    frame_queue: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=8)
    stop_event = threading.Event()

    def reader_worker() -> None:
        idx = 0
        while not stop_event.is_set():
            ret, frm = cap.read()
            if not ret:
                frame_queue.put(None)
                break
            idx += 1
            while not stop_event.is_set():
                try:
                    frame_queue.put((idx, frm), timeout=0.1)
                    break
                except queue.Full:
                    continue

    worker = threading.Thread(target=reader_worker, daemon=True)
    worker.start()

    charset_keys = list(CHARSET_PRESETS.keys())
    color_keys = list(COLOR_MODES.keys())
    dist_keys = list(DISTORTION_MODES.keys())
    paused = False
    last_item: Optional[Tuple[int, np.ndarray]] = None

    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
    sys.stdout.flush()

    start_clock = time.perf_counter()
    pause_started = 0.0
    if audio_player is not None and audio_player.has_audio:
        audio_player.play()

    try:
        while not stop_event.is_set():
            key = _poll_terminal_key()
            if key == "q":
                break
            elif key == " ":
                paused = not paused
                if paused:
                    pause_started = time.perf_counter()
                    if audio_player is not None:
                        audio_player.pause()
                else:
                    start_clock += time.perf_counter() - pause_started
                    if audio_player is not None:
                        audio_player.play()
            elif key == "m":
                if audio_player is not None:
                    audio_player.set_muted(not audio_player.is_muted)
            elif key == "d":
                cur = dist_keys.index(cfg.distortion_mode) if cfg.distortion_mode in dist_keys else 0
                cfg.distortion_mode = dist_keys[(cur + 1) % len(dist_keys)]
            elif key == "c":
                cur = color_keys.index(cfg.color_mode) if cfg.color_mode in color_keys else 0
                cfg.color_mode = color_keys[(cur + 1) % len(color_keys)]
            elif key == "s":
                cur = charset_keys.index(cfg.charset_key) if cfg.charset_key in charset_keys else 0
                cfg.charset_key = charset_keys[(cur + 1) % len(charset_keys)]
            elif key == "e":
                cfg.enhance = not cfg.enhance
            elif key == "i":
                cfg.invert = not cfg.invert
            elif key in ("+", "="):
                cfg.contrast = min(2.5, round(cfg.contrast + 0.1, 2))
            elif key == "-":
                cfg.contrast = max(0.5, round(cfg.contrast - 0.1, 2))

            if paused:
                if last_item is not None:
                    f_idx, frame = last_item
                else:
                    time.sleep(0.03)
                    continue
            else:
                item = frame_queue.get()
                if item is None:
                    break
                f_idx, frame = item
                last_item = item

                effective_fps = max(1.0, fps * max(0.25, cfg.speed))
                target_time = start_clock + (f_idx / effective_fps)
                now = time.perf_counter()
                if now - target_time > (1.5 / effective_fps) and not frame_queue.empty():
                    continue

            term_size = shutil.get_terminal_size((120, 40))
            max_cols = max(20, term_size.columns - 1)
            max_rows = max(6, term_size.lines - 2)

            render_cfg = replace(cfg, width=max_cols)
            fg_mask = segmenter.get_mask(frame, out_size=(256, 256)) if segmenter is not None else None
            idx_grid, rgb_small = converter.process_frame(
                frame,
                render_cfg,
                max_rows=max_rows,
                fg_mask=fg_mask,
                t_sec=f_idx / max(1.0, fps),
            )
            ansi_art = converter.frame_to_ansi(idx_grid, rgb_small, render_cfg)

            cur_sec = int(f_idx / fps)
            tot_sec = int(total_frames / fps) if total_frames > 0 else 0
            status_icon = "⏸ PAUSED" if paused else "▶ PLAYING"
            audio_tag = ""
            if audio_player is not None and audio_player.has_audio:
                audio_tag = " | 🔇 Bisu" if audio_player.is_muted else " | 🔊 Audio"
            color_lbl = COLOR_MODES[cfg.color_mode][0]
            dist_tag = f" | {DISTORTION_MODES[cfg.distortion_mode]}" if cfg.distortion_mode != "none" else ""
            hud = (
                f" {status_icon} {cur_sec // 60:02d}:{cur_sec % 60:02d}"
                f"/{tot_sec // 60:02d}:{tot_sec % 60:02d}"
                f" | {idx_grid.shape[1]}x{idx_grid.shape[0]}"
                f" | {color_lbl}{dist_tag}{audio_tag}"
                f" | [Spasi] Jeda [M] Bisu [D] Distorsi [C] Warna [S] Karakter [Q] Keluar"
            )
            hud = hud[:max_cols].ljust(max_cols)

            sys.stdout.write(
                f"\x1b[H{ansi_art}\n\x1b[48;2;24;28;38m\x1b[38;2;200;210;225m{hud}\x1b[0m"
            )
            sys.stdout.flush()

            if paused:
                time.sleep(0.04)
            else:
                effective_fps = max(1.0, fps * max(0.25, cfg.speed))
                target_time = start_clock + (f_idx / effective_fps)
                remaining = target_time - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        cap.release()
        if audio_player is not None:
            audio_player.close()
        if segmenter is not None:
            segmenter.close()
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
        print("Pemutaran video ASCII selesai.")

"""
Core engine untuk konversi Video/Foto/Webcam ke ASCII Art, Ultra-HD Braille (2x4),
& Kalimat Kustom Bergerak - lengkap dengan AI Segmentasi, 5 Efek Distorsi, dan Terminal Player.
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
    "detail": ("Halus (Detail Tinggi)", "".join(chr(c) for c in range(32, 127))),
    "edge": ("Sketsa Tepi (Edge)", " .,:;+*#%@"),
    "braille": ("Ultra-HD Braille (2x4)", ""),
    "kalimat": ("Kalimat Kustom (Teks)", ""),
    "blok": ("Blok Modern (░▒▓█)", " ░▒▓█"),
    "standar": ("Standar Klasik", " .,:;irsXA253hMHGS#9B&@"),
    "minimal": ("Minimalis", " .:-=+*#%@"),
}

COLOR_MODES: Dict[str, Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = {
    "rgb": ("Warna Asli (RGB)", (255, 255, 255), (11, 13, 18)),
    "mono": ("Putih Klasik", (242, 246, 252), (12, 14, 19)),
    "matrix": ("Matrix Hijau", (60, 255, 120), (6, 13, 8)),
    "amber": ("Retro Amber", (255, 184, 52), (16, 11, 7)),
    "cyberpunk": ("Gradasi Cyberpunk", (255, 64, 200), (11, 8, 22)),
    "sunset": ("Gradasi Sunset", (255, 120, 72), (16, 9, 14)),
    "ocean": ("Gradasi Aurora", (45, 226, 230), (7, 13, 22)),
}

# Palet gradasi multi-stop (shadow -> midtone -> highlight) untuk 256-level LUT
_GRADIENT_STOPS: Dict[str, Tuple[Tuple[float, Tuple[int, int, int]], ...]] = {
    "mono": ((0.0, (24, 28, 36)), (0.35, (108, 118, 134)), (0.72, (198, 206, 218)), (1.0, (248, 250, 255))),
    "matrix": ((0.0, (6, 36, 16)), (0.35, (16, 140, 56)), (0.72, (52, 238, 114)), (1.0, (206, 255, 220))),
    "amber": ((0.0, (46, 18, 4)), (0.38, (168, 72, 10)), (0.74, (250, 172, 36)), (1.0, (255, 240, 168))),
    "cyberpunk": ((0.0, (32, 12, 68)), (0.34, (146, 28, 178)), (0.68, (248, 56, 168)), (0.88, (56, 224, 248)), (1.0, (226, 252, 255))),
    "sunset": ((0.0, (42, 12, 56)), (0.35, (176, 32, 82)), (0.68, (248, 116, 48)), (1.0, (255, 238, 156))),
    "ocean": ((0.0, (8, 26, 62)), (0.35, (24, 96, 208)), (0.70, (18, 204, 214)), (1.0, (204, 255, 242))),
}
_GRADIENT_LUTS: Dict[str, np.ndarray] = {}
_ASCII_GAMMA_LUT = np.clip(
    np.round((0.18 + 0.82 * np.power(np.linspace(0.0, 1.0, 256, dtype=np.float32), 0.72)) * 255.0), 0, 255
).astype(np.uint8)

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
    "up_down": "Naik-Turun (↑↓)",
    "diagonal": "Diagonal (↘)",
    "static": "Diam (Statis)",
}

DEFAULT_CUSTOM_TEXT = "ASCII STUDIO - PYTHON VIDEO - "
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

_BAYER_4X4 = (
    np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) + 0.5
) * (255.0 / 16.0)
_DEMO_GRIDS: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}


def is_image_file(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS


def load_image_bgr(path: str, max_dim: int = 1920) -> Optional[np.ndarray]:
    """Baca foto aman-Unicode & batasi dimensi ekstrem (misal 24MP -> 1920px) agar RAM ringan."""
    if not os.path.exists(path):
        return None
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if img is None:
            return None
        h, w = img.shape[:2]
        if max_dim > 0 and max(h, w) > max_dim:
            s = max_dim / float(max(h, w))
            img = cv2.resize(img, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_AREA)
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
    audio_reactive: bool = False
    speed: float = 1.0


def _load_font(size: int = 14, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    # Tuple (path, ttc_index) agar macOS Menlo.ttc index 1 (Bold) & Windows Consolas Bold sama-sama tajam
    candidates = (
        [
            (r"C:\Windows\Fonts\consolab.ttf", 0),
            (r"C:\Windows\Fonts\courbd.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 1),
            ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
            (r"C:\Windows\Fonts\consola.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 0),
        ]
        if bold
        else [
            (r"C:\Windows\Fonts\consola.ttf", 0),
            (r"C:\Windows\Fonts\lucon.ttf", 0),
            (r"C:\Windows\Fonts\cour.ttf", 0),
            ("/System/Library/Fonts/Menlo.ttc", 0),
            ("/System/Library/Fonts/Monaco.ttf", 0),
            ("/System/Library/Fonts/Supplemental/Courier New.ttf", 0),
            ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 0),
        ]
    )
    for path, idx in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx)
            except OSError:
                continue
    return ImageFont.load_default()


def _enable_windows_ansi() -> None:
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)
            mode = ctypes.c_ulong()
            if k32.GetConsoleMode(h, ctypes.byref(mode)):
                k32.SetConsoleMode(h, mode.value | 0x0004)
        except Exception:
            os.system("")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def _get_gradient_lut(mode: str) -> np.ndarray:
    """Bangun & cache 256-level RGB gradient LUT (768 byte/mode) dari stop warna."""
    if mode not in _GRADIENT_LUTS:
        stops = _GRADIENT_STOPS.get(mode, _GRADIENT_STOPS["mono"])
        xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        xp = np.array([s[0] for s in stops], dtype=np.float32)
        cols = np.array([s[1] for s in stops], dtype=np.float32)
        lut = np.stack([np.interp(xs, xp, cols[:, c]) for c in range(3)], axis=-1)
        _GRADIENT_LUTS[mode] = np.clip(np.round(lut), 0, 255).astype(np.uint8)
    return _GRADIENT_LUTS[mode]


def _colorize_grid(rgb: np.ndarray, gray: np.ndarray, color_mode: str, is_kalimat: bool = False) -> np.ndarray:
    """Gradasi warna halus 256-level untuk mode RGB maupun palet gradasi multi-stop."""
    if color_mode == "rgb":
        rf = rgb.astype(np.float32)
        chroma = rf / np.maximum(rf.max(axis=-1, keepdims=True), 24.0)
        c_mean = chroma.mean(axis=-1, keepdims=True)
        chroma = np.clip(c_mean + (chroma - c_mean) * 1.16, 0.0, 1.0)
        l = gray.astype(np.float32) * (1.0 / 255.0)
        if is_kalimat:
            fade = np.clip((gray.astype(np.float32) - 6.0) * (1.0 / 18.0), 0.0, 1.0)
            tone = (np.power(l, 0.58) * fade)[:, :, None]
        else:
            tone = (0.20 + 0.80 * np.power(l, 0.68))[:, :, None]
        hl = np.clip((l - 0.72) * (1.0 / 0.28), 0.0, 1.0)[:, :, None] * 0.28
        return np.clip((chroma * (1.0 - hl) + hl) * (tone * 255.0), 0, 255).astype(np.uint8)

    lut = _get_gradient_lut(color_mode)
    if is_kalimat:
        fade = np.clip((gray.astype(np.float32) - 6.0) * (1.0 / 18.0), 0.0, 1.0)
        lum = (np.power(gray.astype(np.float32) * (1.0 / 255.0), 0.45) * fade)[:, :, None]
        return np.clip(lut[gray].astype(np.float32) * lum, 0, 255).astype(np.uint8)
    return lut[_ASCII_GAMMA_LUT[gray]]


class SubjectSegmenter:
    """Lazy-load MediaPipe Selfie Segmenter (`selfie_segmenter.tflite`) dengan EMA smoothing."""

    def __init__(self, model_path: Optional[str] = None, smoothing: float = 0.65):
        self.model_path = model_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "selfie_segmenter.tflite")
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self._seg = None
        self._mp = None
        self._prev: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self.load_error: Optional[str] = None

    @property
    def is_ready(self) -> bool:
        return self._seg is not None

    def load(self) -> bool:
        with self._lock:
            if self._seg is not None:
                return True
            if not os.path.exists(self.model_path):
                self.load_error = f"Model tidak ditemukan: {os.path.basename(self.model_path)}"
                return False
            try:
                import mediapipe as mp
                from mediapipe.tasks import python as mp_py
                from mediapipe.tasks.python import vision

                opts = vision.ImageSegmenterOptions(
                    base_options=mp_py.BaseOptions(model_asset_path=self.model_path),
                    output_confidence_masks=True,
                )
                self._seg = vision.ImageSegmenter.create_from_options(opts)
                self._mp = mp
                self.load_error = None
                return True
            except Exception as exc:
                self.load_error = str(exc)
                return False

    def reset(self) -> None:
        with self._lock:
            self._prev = None

    def get_mask(self, frame_bgr: np.ndarray, out_size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
        if not self.is_ready and not self.load():
            return None
        with self._lock:
            if not self._seg or not self._mp:
                return None
            small = cv2.cvtColor(cv2.resize(frame_bgr, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            res = self._seg.segment(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=small))
            if not res.confidence_masks:
                return None
            mask = res.confidence_masks[0].numpy_view().squeeze().astype(np.float32)
            if self._prev is not None and self._prev.shape == mask.shape and self.smoothing > 0:
                mask = self.smoothing * mask + (1.0 - self.smoothing) * self._prev
            self._prev = mask.copy()

        mask = np.clip((cv2.GaussianBlur(mask, (7, 7), 0) - 0.18) / 0.64, 0.0, 1.0).astype(np.float32)
        tw, th = out_size if out_size else (frame_bgr.shape[1], frame_bgr.shape[0])
        return cv2.resize(mask, (tw, th), interpolation=cv2.INTER_LINEAR) if mask.shape[:2] != (th, tw) else mask

    def close(self) -> None:
        with self._lock:
            if self._seg:
                try:
                    self._seg.close()
                except Exception:
                    pass
                self._seg = self._prev = None


class GlyphPack:
    """Atlas bitmap karakter + 256-level Perceptual Density LUT."""

    def __init__(self, raw_chars: str, font: ImageFont.ImageFont, gw: int, gh: int, mode: str = "ascii"):
        self.gw, self.gh = gw, gh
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
            chars = [chr(c) for c in range(32, 127)]
            self.chars = "".join(chars)
            self.atlas = np.stack([self._render_glyph(ch, font, gw, gh) for ch in chars], axis=0)
            self.lut = np.arange(256, dtype=np.uint8)
            self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        else:
            items = [(arr.mean(), ch, arr) for ch in dict.fromkeys(" " + raw_chars) for arr in (self._render_glyph(ch, font, gw, gh),)]
            items.sort(key=lambda x: x[0])
            chars_list = [x[1] for x in items]
            atlas_list = [x[2] for x in items]
            dens = np.array([x[0] for x in items], dtype=np.float32)
            norm = (dens / max(1.0, float(dens[-1]))) * 255.0
            self.lut = np.argmin(np.abs(np.arange(256, dtype=np.float32)[:, None] - norm[None, :]), axis=1).astype(np.uint8)
            if mode == "edge":
                for ech in ("|", "/", "-", "\\"):
                    if ech not in chars_list:
                        chars_list.append(ech)
                        atlas_list.append(self._render_glyph(ech, font, gw, gh))
            self.chars = "".join(chars_list)
            self.atlas = np.stack(atlas_list, axis=0)
            self.char_to_idx = {ch: i for i, ch in enumerate(chars_list)}

        self.char_array = np.array(list(self.chars), dtype="<U1")

    @staticmethod
    def _render_glyph(ch: str, font: ImageFont.ImageFont, gw: int, gh: int) -> np.ndarray:
        im = Image.new("L", (gw, gh), 0)
        if ch != " ":
            ImageDraw.Draw(im).text((0, 0), ch, 255, font=font)
        return np.asarray(im, dtype=np.uint8)

    @staticmethod
    def _build_block_atlas(gw: int, gh: int) -> np.ndarray:
        atlas = np.zeros((5, gh, gw), dtype=np.uint8)
        yy, xx = np.ogrid[:gh, :gw]
        atlas[1] = np.where((yy % 2 == 0) & (xx % 2 == 0), 210, 35)
        atlas[2] = np.where((yy + xx) % 2 == 0, 235, 55)
        atlas[3] = np.where(~((yy % 2 == 1) & (xx % 2 == 1)), 245, 95)
        atlas[4] = 255
        return atlas

    @staticmethod
    def _build_braille_atlas(gw: int, gh: int) -> np.ndarray:
        ss = 4
        sw, sh = gw * ss, gh * ss
        coords = [
            (sw * 0.28, sh * 0.14), (sw * 0.28, sh * 0.38), (sw * 0.28, sh * 0.62),
            (sw * 0.72, sh * 0.14), (sw * 0.72, sh * 0.38), (sw * 0.72, sh * 0.62),
            (sw * 0.28, sh * 0.86), (sw * 0.72, sh * 0.86),
        ]
        rad = max(2, int(round(min(sw / 4.2, sh / 8.2))))
        dots = np.empty((8, gh, gw), dtype=np.uint8)
        for bit, (cx, cy) in enumerate(coords):
            c = np.zeros((sh, sw), dtype=np.uint8)
            cv2.circle(c, (int(round(cx)), int(round(cy))), rad, 255, -1, cv2.LINE_AA)
            dots[bit] = cv2.resize(c, (gw, gh), interpolation=cv2.INTER_AREA)
        flags = ((np.arange(256, dtype=np.uint16)[:, None] >> np.arange(8, dtype=np.uint16)[None, :]) & 1).astype(np.uint8)
        return (flags[:, :, None, None] * dots[None, :, :, :]).max(axis=1)


class _FontTier:
    """Lazy-loading font tier (14pt standar & 10pt ultra-padat >210 kol)."""

    def __init__(self, size: int):
        self.size = size
        self.font = _load_font(size, bold=False)
        self._font_bold = None
        if hasattr(self.font, "getmetrics"):
            asc, desc = self.font.getmetrics()
            self.gh = max(9, asc + desc)
            self.gw = max(5, int(round(self.font.getlength("M"))))
        else:
            self.gw, self.gh = (8, 15) if size >= 13 else (6, 11)
        self.char_aspect = self.gw / float(self.gh)
        self.packs: Dict[str, GlyphPack] = {}

    def get_pack(self, key: str) -> GlyphPack:
        key = key if key in CHARSET_PRESETS else "detail"
        if key not in self.packs:
            mode = key if key in ("blok", "braille", "kalimat", "edge") else "ascii"
            if mode == "kalimat" and self._font_bold is None:
                self._font_bold = _load_font(self.size, bold=True)
            font = self._font_bold if mode == "kalimat" else self.font
            self.packs[key] = GlyphPack(CHARSET_PRESETS[key][1], font, self.gw, self.gh, mode)
        return self.packs[key]


class DistortionEngine:
    """Mesin 5 efek distorsi real-time cepat (<2ms) dengan cache kompak & in-place RGB split."""

    def __init__(self) -> None:
        self._cache: Dict[str, tuple] = {}

    @staticmethod
    def _rgb_split(src: np.ndarray, shift: int) -> np.ndarray:
        if shift <= 0 or shift >= src.shape[1]:
            return src.copy()
        out = np.empty_like(src)
        out[:, :, 1] = src[:, :, 1]
        out[:, shift:, 2], out[:, :shift, 2] = src[:, :-shift, 2], src[:, -shift:, 2]
        out[:, :-shift, 0], out[:, -shift:, 0] = src[:, shift:, 0], src[:, :shift, 0]
        return out

    def _static_maps(self, h: int, w: int, mode: str, s: float) -> Tuple[np.ndarray, np.ndarray]:
        key = (h, w, mode, int(round(s * 20)))
        if self._cache.get("static_key") == key:
            return self._cache["static_maps"]
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
        nx, ny = (x - cx) / max(1.0, cx), (y - cy) / max(1.0, cy)
        r2 = nx * nx + ny * ny
        if mode == "crt":
            fac = 1.0 + (0.28 * s) * r2
        else:
            r = np.sqrt(r2)
            sr = np.maximum(r, 1e-6)
            fac = np.where(r > 1e-6, np.power(sr, 1.0 + 1.05 * s) / sr, 1.0)
        maps = ((cx + nx * fac * cx).astype(np.float32), (cy + ny * fac * cy).astype(np.float32))
        self._cache["static_key"], self._cache["static_maps"] = key, maps
        return maps

    def apply(self, frame_bgr: np.ndarray, mode: str, strength: float, t_sec: float = 0.0, max_work_w: int = 640) -> np.ndarray:
        if mode == "none" or strength <= 0.01:
            return frame_bgr
        s = float(np.clip(strength, 0.05, 1.0))
        oh, ow = frame_bgr.shape[:2]
        cap_w = max(320, min(640, int(max_work_w)))
        work = cv2.resize(frame_bgr, (cap_w, max(2, int(round(oh * cap_w / ow)))), interpolation=cv2.INTER_AREA) if ow > cap_w else frame_bgr
        h, w = work.shape[:2]

        if mode == "glitch":
            tmp = work.copy()
            rng = np.random.default_rng(int(t_sec * 14.0) + 1337)
            max_sh = max(4, int(w * 0.14 * s))
            for _ in range(int(4 + 12 * s)):
                y0 = int(rng.integers(0, max(1, h - 8)))
                y1 = min(h, y0 + int(rng.integers(2, max(4, int(h * 0.075)))))
                sh = int(rng.integers(-max_sh, max_sh + 1))
                if sh > 0:
                    tmp[y0:y1, sh:], tmp[y0:y1, :sh] = work[y0:y1, :-sh], work[y0:y1, -sh:]
                elif sh < 0:
                    sh = -sh
                    tmp[y0:y1, :-sh], tmp[y0:y1, -sh:] = work[y0:y1, sh:], work[y0:y1, :sh]
            out = self._rgb_split(tmp, max(2, int(w * 0.018 * s)))
            if rng.random() < 0.55 + 0.35 * s:
                gy = int(rng.integers(0, h))
                cv2.add(out[gy : min(h, gy + 2)], (110.0 * s,) * 3 + (0.0,), dst=out[gy : min(h, gy + 2)])
            return out

        if mode == "wave":
            if self._cache.get("wave_shape") != (h, w):
                xb, yb = np.arange(w, dtype=np.float32)[None, :], np.arange(h, dtype=np.float32)[:, None]
                self._cache["wave_shape"] = (h, w)
                self._cache["wave_data"] = (xb, yb, xb * (12.0 / max(1, w)), yb * (18.0 / max(1, h)), np.empty((h, w), np.float32), np.empty((h, w), np.float32))
            xb, yb, xn, yn, mx, my = self._cache["wave_data"]
            np.add(xb, (w * 0.045 * s) * np.sin(yn + t_sec * 5.0), out=mx)
            np.add(yb, (h * 0.025 * s) * np.cos(xn - t_sec * 3.6), out=my)
            return cv2.remap(work, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if mode == "crt":
            mx, my = self._static_maps(h, w, "crt", s)
            out = self._rgb_split(cv2.remap(work, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT), max(1, int(w * 0.008 * s)))
            cv2.multiply(out[::3], (1.0 - 0.32 * s,) * 3 + (0.0,), dst=out[::3])
            by = int((t_sec * h * 0.35) % h)
            y1, sh = min(h, by + max(3, int(h * 0.03))), max(1, int(6 * s))
            bc = out[by:y1].copy()
            out[by:y1, sh:], out[by:y1, :sh] = bc[:, :-sh], bc[:, -sh:]
            cv2.add(out[by:y1], (32.0 * s,) * 3 + (0.0,), dst=out[by:y1])
            return out

        if mode == "fisheye":
            mx, my = self._static_maps(h, w, "fisheye", s)
            return cv2.remap(work, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

        if mode == "swirl":
            cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
            if self._cache.get("swirl_shape") != (h, w):
                y, x = np.mgrid[0:h, 0:w].astype(np.float32)
                nx, ny = (x - cx) / max(1.0, cx), (y - cy) / max(1.0, cy)
                dec = np.exp(-(nx * nx + ny * ny) / 0.42).astype(np.float32)
                self._cache["swirl_shape"] = (h, w)
                self._cache["swirl_data"] = (nx, ny, dec, np.empty((h, w), np.float32), np.empty((h, w), np.float32))
            nx, ny, dec, mx, my = self._cache["swirl_data"]
            ang = dec * (float(np.clip(s * (0.9 + 0.12 * math.sin(t_sec * 2.2)), 0.05, 1.0)) * 3.2)
            ca, sa = np.cos(ang), np.sin(ang)
            np.multiply(nx, ca, out=mx); mx -= ny * sa; mx *= cx; mx += cx
            np.multiply(nx, sa, out=my); my += ny * ca; my *= cy; my += cy
            return cv2.remap(work, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        return work


class AsciiConverter:
    """Engine konversi Video/Foto ke ASCII/Braille/Kalimat dengan reusable zero-alloc buffers."""

    def __init__(self, font_size: int = 14):
        self.font_size = font_size
        self._tier_std = _FontTier(font_size)
        self._tier_hd: Optional[_FontTier] = None
        self.gw, self.gh, self.char_aspect = self._tier_std.gw, self._tier_std.gh, self._tier_std.char_aspect
        self.packs = self._tier_std.packs
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.distortion = DistortionEngine()
        self._buf_key: Optional[Tuple[int, int, int, int]] = None
        self._buf_glyphs = self._buf_mask2d = self._buf_fg = self._buf_out = None

    def _tier(self, cols: int) -> _FontTier:
        if cols > 210:
            if self._tier_hd is None:
                self._tier_hd = _FontTier(max(10, self.font_size - 4))
            return self._tier_hd
        return self._tier_std

    def _ensure_buffers(self, rows: int, cols: int, gh: int, gw: int) -> None:
        key = (rows, cols, gh, gw)
        oh, ow = rows * gh, cols * gw
        if self._buf_key != key:
            self._buf_glyphs = np.empty((rows, cols, gh, gw), dtype=np.uint8)
            self._buf_mask2d = np.empty((oh, ow), dtype=np.uint8)
            self._buf_out = np.empty((oh, ow, 3), dtype=np.uint8)
            self._buf_fg = np.empty((oh, ow, 3), dtype=np.uint8)
            self._buf_key = key

    def compute_grid_size(self, frame_w: int, frame_h: int, target_cols: int, max_rows: Optional[int] = None) -> Tuple[int, int]:
        cols = max(16, int(target_cols))
        aspect = (frame_h / max(1.0, float(frame_w))) * self._tier(cols).char_aspect
        rows = max(8, int(round(cols * aspect)))
        if max_rows is not None and rows > max_rows:
            rows = max(4, int(max_rows))
            cols = max(16, int(round(rows / max(0.05, aspect))))
        return cols, rows

    def _tone(self, gray: np.ndarray, cfg: AsciiConfig, audio_level: float = 0.0) -> np.ndarray:
        contrast = cfg.contrast
        brightness = cfg.brightness
        if cfg.audio_reactive and audio_level > 0.005:
            contrast = min(2.6, contrast * (1.0 + 0.30 * audio_level))
            brightness = brightness + int(round(28.0 * audio_level))
        if contrast != 1.0 or brightness != 0:
            gray = np.clip((gray.astype(np.float32) - 128.0) * contrast + 128.0 + brightness, 0, 255).astype(np.uint8)
        return (255 - gray) if cfg.invert else gray

    def process_frame(
        self, frame_bgr: np.ndarray, config: AsciiConfig,
        max_rows: Optional[int] = None, fg_mask: Optional[np.ndarray] = None, t_sec: float = 0.0,
        audio_level: float = 0.0, text_phase: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        a_lvl = float(np.clip(audio_level, 0.0, 1.0)) if config.audio_reactive else 0.0
        eff_dist_s = float(np.clip(config.distortion_strength * (0.40 + 0.95 * a_lvl), 0.05, 1.0)) if config.audio_reactive else config.distortion_strength
        if config.distortion_mode != "none":
            frame_bgr = self.distortion.apply(frame_bgr, config.distortion_mode, eff_dist_s, t_sec, config.width * 2)

        h, w = frame_bgr.shape[:2]
        cols, rows = self.compute_grid_size(w, h, config.width, max_rows)
        pack = self._tier(cols).get_pack(config.charset_key)

        if config.charset_key == "braille":
            sw, sh = cols * 2, rows * 4
            sub = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            sg = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            if config.enhance:
                sg = self._clahe.apply(sg)
                sg = cv2.addWeighted(sg, 1.4, cv2.GaussianBlur(sg, (0, 0), 0.9), -0.4, 0)
            sg = self._tone(sg, config, a_lvl)
            bayer = np.tile(_BAYER_4X4, ((sh + 3) // 4, (sw + 3) // 4))[:sh, :sw]
            on = (sg.astype(np.float32) > bayer).astype(np.uint8)
            if config.bg_mode == "subject_only" and fg_mask is not None:
                on = np.where(cv2.resize(fg_mask, (sw, sh), interpolation=cv2.INTER_LINEAR) >= 0.35, on, 0).astype(np.uint8)
            b = on.reshape(rows, 4, cols, 2)
            idx = (
                (b[:, 0, :, 0] << 0) | (b[:, 1, :, 0] << 1) | (b[:, 2, :, 0] << 2) | (b[:, 0, :, 1] << 3)
                | (b[:, 1, :, 1] << 4) | (b[:, 2, :, 1] << 5) | (b[:, 3, :, 0] << 6) | (b[:, 3, :, 1] << 7)
            ).astype(np.uint8)
            rgb = cv2.cvtColor(cv2.resize(sub, (cols, rows), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            cell_gray = cv2.resize(sg, (cols, rows), interpolation=cv2.INTER_AREA)
            return idx, _colorize_grid(rgb, cell_gray, config.color_mode)

        if config.enhance:
            mid = cv2.resize(frame_bgr, (min(w, cols * 2), min(h, rows * 2)), interpolation=cv2.INTER_AREA)
            mg = self._clahe.apply(cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY))
            mg = cv2.addWeighted(mg, 1.35, cv2.GaussianBlur(mg, (0, 0), 1.0), -0.35, 0)
            gray = cv2.resize(mg, (cols, rows), interpolation=cv2.INTER_AREA)
            small_bgr = cv2.resize(mid, (cols, rows), interpolation=cv2.INTER_AREA)
        else:
            small_bgr = cv2.resize(frame_bgr, (cols, rows), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        gray = self._tone(gray, config, a_lvl)
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)

        if config.charset_key == "kalimat":
            phrase = (config.custom_text or DEFAULT_CUSTOM_TEXT).replace("\n", " ").replace("\r", " ")
            phrase = (phrase if phrase.strip() else DEFAULT_CUSTOM_TEXT)
            phrase += "" if phrase.endswith(" ") else " "
            seq = np.array([pack.char_to_idx.get(c, 0) for c in phrase], dtype=np.uint8)
            n = max(1, len(seq))
            rr, cc = np.ogrid[:rows, :cols]
            text_t = text_phase if (config.audio_reactive and text_phase is not None and text_phase >= 0.0) else t_sec
            step = int(round(text_t * 12.0))
            m = config.text_motion
            if m == "scroll_left":
                pos = (rr * cols + cc + step) % n
            elif m == "scroll_right":
                pos = (rr * cols + cc - step) % n
            elif m == "rain_down":
                ci = np.arange(cols, dtype=np.int32)
                pos = (rr - ((ci * 13 + ci * ci * 3) % n)[None, :] - (step * (1 + (ci % 2)))[None, :]) % n
            elif m == "up_down":
                ci = np.arange(cols, dtype=np.int32)
                phase = (ci * 13 + ci * ci * 3) % n
                direction = np.where((ci & 1) == 0, -1, 1)  # Kolom genap turun (↓), kolom ganjil naik (↑)
                spd = 1 + ((ci >> 1) & 1)
                pos = (rr - phase[None, :] + (direction * step * spd)[None, :]) % n
            elif m == "diagonal":
                pos = (rr * 2 + cc - step) % n
            else:
                pos = (rr * cols + cc) % n

            vis = gray >= 8
            if config.bg_mode == "subject_only" and fg_mask is not None:
                vis &= cv2.resize(fg_mask, (cols, rows), interpolation=cv2.INTER_AREA) >= 0.35
            idx = np.where(vis, seq[pos], 0).astype(np.uint8)
            graded = _colorize_grid(rgb, gray, config.color_mode, is_kalimat=True)
            return idx, np.where(vis[:, :, None], graded, 0).astype(np.uint8)

        idx = pack.lut[gray]
        if config.charset_key == "edge":
            # Deteksi arah kontur Sobel (terkoreksi rasio aspek sel) -> |, /, -, \
            blur = cv2.GaussianBlur(gray, (3, 3), 0)
            gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3) * float(self._tier(cols).char_aspect)
            mag = np.hypot(gx, gy)
            thr = max(48.0, float(np.percentile(mag, 82)))
            is_edge = mag >= thr
            if np.any(is_edge):
                ang = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
                ebin = ((ang + 22.5) // 45.0).astype(np.int32) & 3  # 0:|, 1:/, 2:-, 3:\
                edge_lut = np.array([pack.char_to_idx[c] for c in ("|", "/", "-", "\\")], dtype=np.uint8)
                idx = np.where(is_edge, edge_lut[ebin], idx).astype(np.uint8)
                gray = np.where(is_edge, np.maximum(gray, 168), gray)
        if config.bg_mode == "subject_only" and fg_mask is not None:
            idx = np.where(cv2.resize(fg_mask, (cols, rows), interpolation=cv2.INTER_AREA) >= 0.35, idx, 0).astype(np.uint8)
        if config.distortion_mode == "glitch" and len(pack.chars) > 4:
            rng = np.random.default_rng(int(t_sec * 18.0) + 99)
            cm = (idx > 0) & (rng.random(idx.shape) < 0.012 * np.clip(eff_dist_s, 0.1, 1.0))
            if np.any(cm):
                idx = np.where(cm, rng.integers(len(pack.chars) // 2, len(pack.chars), size=idx.shape, dtype=np.uint8), idx)

        return idx, _colorize_grid(rgb, gray, config.color_mode)

    def render_preview_image(self, idx_grid: np.ndarray, rgb_small: np.ndarray, config: AsciiConfig) -> np.ndarray:
        rows, cols = idx_grid.shape
        pack = self._tier(cols).get_pack(config.charset_key)
        gh, gw = pack.gh, pack.gw
        ow, oh = cols * gw, rows * gh

        self._ensure_buffers(rows, cols, gh, gw)
        assert self._buf_glyphs is not None and self._buf_mask2d is not None and self._buf_out is not None and self._buf_fg is not None
        np.take(pack.atlas, idx_grid, axis=0, out=self._buf_glyphs)
        self._buf_mask2d.reshape(rows, gh, cols, gw)[:] = self._buf_glyphs.transpose(0, 2, 1, 3)
        cv2.cvtColor(self._buf_mask2d, cv2.COLOR_GRAY2RGB, dst=self._buf_out)
        _, _, (br, bg_g, bb) = COLOR_MODES.get(config.color_mode, COLOR_MODES["mono"])

        # Interpolasi bilinear agar gradasi warna mengalir halus melintasi setiap sel karakter
        cv2.resize(rgb_small, (ow, oh), dst=self._buf_fg, interpolation=cv2.INTER_LINEAR)
        cv2.multiply(self._buf_out, self._buf_fg, dst=self._buf_out, scale=1.0 / 255.0)
        if config.charset_key == "kalimat":
            cv2.addWeighted(self._buf_out, 1.0, self._buf_fg, 0.16, 0.0, dst=self._buf_out)

        cv2.add(self._buf_out, (float(br), float(bg_g), float(bb), 0.0), dst=self._buf_out)
        return self._buf_out

    def render_composed_frame(
        self, frame_bgr: np.ndarray, config: AsciiConfig,
        segmenter: Optional[SubjectSegmenter] = None, t_sec: float = 0.0,
        audio_level: float = 0.0, text_phase: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        fg_mask = segmenter.get_mask(frame_bgr, (256, 256)) if (config.bg_mode in ("subject_only", "hybrid_bg") and segmenter and segmenter.is_ready) else None
        idx, rgb = self.process_frame(frame_bgr, config, fg_mask=fg_mask, t_sec=t_sec, audio_level=audio_level, text_phase=text_phase)
        ascii_rgb = self.render_preview_image(idx, rgb, config)
        if config.bg_mode == "hybrid_bg" and fg_mask is not None:
            oh, ow = ascii_rgb.shape[:2]
            orig = cv2.cvtColor(cv2.resize(frame_bgr, (ow, oh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            a = cv2.resize(fg_mask, (ow, oh), interpolation=cv2.INTER_LINEAR)[:, :, None]
            return np.clip(orig.astype(np.float32) * a + ascii_rgb.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8), idx
        return ascii_rgb, idx

    def frame_to_text(self, idx_grid: np.ndarray, config: AsciiConfig) -> str:
        pack = self._tier(idx_grid.shape[1]).get_pack(config.charset_key)
        return "\n".join("".join(r) for r in pack.char_array[idx_grid].tolist())

    def frame_to_ansi(self, idx_grid: np.ndarray, rgb_small: np.ndarray, config: AsciiConfig) -> str:
        pack = self._tier(idx_grid.shape[1]).get_pack(config.charset_key)
        rows_list = pack.char_array[idx_grid].tolist()
        out_lines = []
        for ch_row, col_row in zip(rows_list, rgb_small.tolist()):
            parts, pr, pg, pb = [], -99, -99, -99
            for ch, (cr, cg, cb) in zip(ch_row, col_row):
                if ch in (" ", "\u2800"):
                    parts.append(ch)
                elif abs(cr - pr) + abs(cg - pg) + abs(cb - pb) > 8:
                    parts.append(f"\x1b[38;2;{cr};{cg};{cb}m{ch}")
                    pr, pg, pb = cr, cg, cb
                else:
                    parts.append(ch)
            out_lines.append("".join(parts))
        return "\n".join(out_lines) + "\x1b[0m"


def generate_demo_frame(t: float, width: int = 640, height: int = 360) -> np.ndarray:
    """Animasi demo 3D kontras tinggi dengan cache grid koordinat."""
    key = (width, height)
    if key not in _DEMO_GRIDS:
        _DEMO_GRIDS[key] = np.meshgrid(np.linspace(-1.8, 1.8, width, dtype=np.float32), np.linspace(-1.0, 1.0, height, dtype=np.float32))
    xx, yy = _DEMO_GRIDS[key]
    a = t * 1.4
    cx, cy = xx * math.cos(a * 0.4) - yy * math.sin(a * 0.4), xx * math.sin(a * 0.4) + yy * math.cos(a * 0.4)
    rad = np.sqrt(cx * cx + (cy * 1.35) ** 2)
    inten = np.clip(
        np.exp(-((rad - (0.68 + 0.12 * math.sin(t * 2.0))) ** 2) / 0.045) * 0.85
        + (0.5 + 0.5 * np.sin(cx * 5.0 + t * 2.5) * np.cos(cy * 5.0 - t * 1.8)) * 0.30
        + np.exp(-(rad ** 2) / 0.08) * (0.6 + 0.4 * math.sin(t * 3.2)) * 0.9,
        0.0, 1.0,
    )
    frame = np.stack([
        np.clip(inten * (230 + 25 * np.sin(rad * 4.0 - t * 2.0)), 0, 255).astype(np.uint8),
        np.clip(inten * (190 + 65 * np.cos(yy * 2.5 - t * 1.3)), 0, 255).astype(np.uint8),
        np.clip(inten * (180 + 75 * np.sin(xx * 2.0 + t)), 0, 255).astype(np.uint8),
    ], axis=-1)
    cv2.putText(frame, "ASCII LIVE PREVIEW", (int(width * 0.20), int(height * 0.52)), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3, cv2.LINE_AA)
    return frame


class _TerminalKeyReader:
    """Pembaca tombol non-blocking lintas platform: msvcrt (Windows) & termios+select (macOS/Linux)."""

    def __init__(self) -> None:
        self._fd: Optional[int] = None
        self._old_attrs = None

    def __enter__(self) -> "_TerminalKeyReader":
        if os.name != "nt" and sys.stdin.isatty():
            try:
                import termios
                import tty

                self._fd = sys.stdin.fileno()
                self._old_attrs = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
            except Exception:
                self._fd = self._old_attrs = None
        return self

    def __exit__(self, *_exc) -> None:
        if self._fd is not None and self._old_attrs is not None:
            try:
                import termios

                termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_attrs)
            except Exception:
                pass

    def poll(self) -> Optional[str]:
        if os.name == "nt":
            import msvcrt

            if msvcrt.kbhit():
                ch = msvcrt.getch()
                if ch in (b"\x00", b"\xe0"):
                    msvcrt.getch()
                    return None
                return "q" if ch == b"\x1b" else ch.decode("utf-8", errors="ignore").lower()
            return None

        if self._fd is None:
            return None
        try:
            import select

            if select.select([self._fd], [], [], 0)[0]:
                ch = os.read(self._fd, 1)
                if ch == b"\x1b":
                    # Abaikan sisa escape sequence tombol panah jika ada, atau anggap Esc = keluar
                    if select.select([self._fd], [], [], 0.005)[0]:
                        os.read(self._fd, 2)
                        return None
                    return "q"
                return ch.decode("utf-8", errors="ignore").lower()
        except Exception:
            return None
        return None


def play_video_terminal(media_path: str, config: Optional[AsciiConfig] = None, play_audio: bool = True) -> None:
    """Putar video atau tampilkan foto dalam mode ASCII di Terminal secara terpadu (audio + hotkeys)."""
    if not os.path.exists(media_path):
        print(f"Error: File tidak ditemukan -> {media_path}")
        return

    is_img = is_image_file(media_path)
    photo_bgr = load_image_bgr(media_path) if is_img else None
    cap = None if is_img else cv2.VideoCapture(media_path)
    if (is_img and photo_bgr is None) or (not is_img and (cap is None or not cap.isOpened())):
        print(f"Error: Tidak dapat membuka file -> {media_path}")
        return

    cfg = replace(config) if config else AsciiConfig()
    conv = AsciiConverter(font_size=14)
    seg = SubjectSegmenter() if cfg.bg_mode == "subject_only" else None
    if seg and not seg.load():
        seg = None

    audio = None
    audio_env = None
    if not is_img:
        try:
            from audio_player import AudioEnvelope, VideoAudioPlayer
            if play_audio:
                audio = VideoAudioPlayer(loop=False)
                audio.load_sync(media_path, start_playing=False)
            audio_env = AudioEnvelope()
            if cfg.audio_reactive:
                threading.Thread(target=audio_env.load, args=(media_path,), daemon=True).start()
        except Exception:
            audio = None
    env_started = cfg.audio_reactive

    _enable_windows_ansi()
    fps = (cap.get(cv2.CAP_PROP_FPS) if cap else 20.0) or 30.0
    fps = fps if (fps > 1 and not math.isnan(fps)) else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap else 0

    q_frames: "queue.Queue[Optional[Tuple[int, np.ndarray]]]" = queue.Queue(maxsize=8)
    stop_ev = threading.Event()
    if cap:
        def _reader() -> None:
            i = 0
            while not stop_ev.is_set():
                ret, frm = cap.read()
                if not ret:
                    q_frames.put(None)
                    break
                i += 1
                while not stop_ev.is_set():
                    try:
                        q_frames.put((i, frm), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        threading.Thread(target=_reader, daemon=True).start()

    c_keys, s_keys, d_keys = list(COLOR_MODES), list(CHARSET_PRESETS), list(DISTORTION_MODES)
    paused, last_item = False, None
    static_mask = seg.get_mask(photo_bgr, (256, 256)) if (is_img and seg and photo_bgr is not None) else None

    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
    sys.stdout.flush()
    t0 = start_clock = time.perf_counter()
    pause_ts = 0.0
    if audio and audio.has_audio:
        audio.play()

    try:
        with _TerminalKeyReader() as keys:
            while not stop_ev.is_set():
                key = keys.poll()
                if key == "q":
                    break
                elif key == " " and not is_img:
                    paused = not paused
                    if paused:
                        pause_ts = time.perf_counter()
                        if audio:
                            audio.pause()
                    else:
                        start_clock += time.perf_counter() - pause_ts
                        if audio:
                            audio.play()
                elif key == "m" and audio:
                    audio.set_muted(not audio.is_muted)
                elif key == "d":
                    cfg.distortion_mode = d_keys[(d_keys.index(cfg.distortion_mode) + 1) % len(d_keys)]
                elif key == "c":
                    cfg.color_mode = c_keys[(c_keys.index(cfg.color_mode) + 1) % len(c_keys)]
                elif key == "s":
                    cfg.charset_key = s_keys[(s_keys.index(cfg.charset_key) + 1) % len(s_keys)]
                elif key == "e":
                    cfg.enhance = not cfg.enhance
                elif key == "i":
                    cfg.invert = not cfg.invert
                elif key == "r":
                    cfg.audio_reactive = not cfg.audio_reactive
                    if cfg.audio_reactive and audio_env and not env_started:
                        env_started = True
                        threading.Thread(target=audio_env.load, args=(media_path,), daemon=True).start()
                elif key in ("+", "="):
                    cfg.contrast = min(2.5, round(cfg.contrast + 0.1, 2))
                elif key == "-":
                    cfg.contrast = max(0.5, round(cfg.contrast - 0.1, 2))

                if is_img:
                    assert photo_bgr is not None
                    f_idx, frame, t_sec = 0, photo_bgr, time.perf_counter() - t0
                elif paused:
                    if not last_item:
                        time.sleep(0.03)
                        continue
                    f_idx, frame = last_item
                    t_sec = f_idx / fps
                else:
                    item = q_frames.get()
                    if item is None:
                        break
                    f_idx, frame = last_item = item
                    t_sec = f_idx / fps
                    eff_fps = max(1.0, fps * max(0.25, cfg.speed))
                    if time.perf_counter() - (start_clock + f_idx / eff_fps) > (1.5 / eff_fps) and not q_frames.empty():
                        continue

                ts = shutil.get_terminal_size((120, 40))
                cols_max, rows_max = max(20, ts.columns - 1), max(6, ts.lines - 2)
                rcfg = replace(cfg, width=cols_max)
                mask = static_mask if is_img else (seg.get_mask(frame, (256, 256)) if seg else None)
                a_lvl, a_phase = audio_env.sample(t_sec) if (cfg.audio_reactive and audio_env) else (0.0, -1.0)
                idx, rgb = conv.process_frame(frame, rcfg, rows_max, mask, t_sec, audio_level=a_lvl, text_phase=(a_phase if a_phase >= 0.0 else None))
                art = conv.frame_to_ansi(idx, rgb, rcfg)

                if is_img:
                    prefix = f" FOTO: {os.path.basename(media_path)}"
                else:
                    cs, tot_s = int(f_idx / fps), int(total_frames / fps)
                    a_tag = (" | 🔇" if audio.is_muted else " | 🔊") if (audio and audio.has_audio) else ""
                    prefix = f" {'⏸' if paused else '▶'} {cs//60:02d}:{cs%60:02d}/{tot_s//60:02d}:{tot_s%60:02d}{a_tag}"
                r_tag = " | 🎵" if cfg.audio_reactive else ""
                d_tag = f" | {DISTORTION_MODES[cfg.distortion_mode]}" if cfg.distortion_mode != "none" else ""
                hud = f"{prefix}{r_tag} | {idx.shape[1]}x{idx.shape[0]} | {COLOR_MODES[cfg.color_mode][0]}{d_tag} | [Spasi] Jeda [M] Bisu [R] Reaktif [D] Distorsi [C] Warna [S] Gaya [Q] Keluar"
                sys.stdout.write(f"\x1b[H{art}\n\x1b[48;2;24;28;38m\x1b[38;2;200;210;225m{hud[:cols_max].ljust(cols_max)}\x1b[0m")
                sys.stdout.flush()

                if is_img or paused:
                    time.sleep(0.05)
                else:
                    rem = (start_clock + f_idx / max(1.0, fps * max(0.25, cfg.speed))) - time.perf_counter()
                    if rem > 0:
                        time.sleep(rem)
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        if cap:
            cap.release()
        if audio_env:
            audio_env.cancel()
        if audio:
            audio.close()
        if seg:
            seg.close()
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()

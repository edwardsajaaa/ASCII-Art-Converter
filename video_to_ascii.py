"""
Video & Photo to ASCII - Professional Studio (UI Minimalis, Webcam AI, Audio, Distorsi & CLI).

Contoh penggunaan:
  python video_to_ascii.py                                       # Buka UI Studio
  python video_to_ascii.py media.mp4                             # Buka video/foto di UI
  python video_to_ascii.py media.mp4 --terminal --color rgb      # Putar langsung di Terminal
  python video_to_ascii.py media.mp4 --export hasil.mp4 --split  # Export headless via CLI
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import math
import os
import shlex
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from ascii_engine import (
    BG_MODES,
    CHARSET_PRESETS,
    COLOR_MODES,
    DEFAULT_CUSTOM_TEXT,
    DISTORTION_MODES,
    TEXT_MOTION_MODES,
    AsciiConfig,
    AsciiConverter,
    SubjectSegmenter,
    generate_demo_frame,
    is_image_file,
    load_image_bgr,
    play_video_terminal,
)
from audio_player import AudioEnvelope, MicReactor, VideoAudioPlayer
from exporter import ExportOptions, ExportResult, LiveWebcamRecorder, VirtualCamOutput, export_image_ascii, export_video_ascii

IS_MAC = sys.platform == "darwin"
UI_FONT = "Helvetica Neue" if IS_MAC else ("Segoe UI" if os.name == "nt" else "DejaVu Sans")
MONO_FONT = "Menlo" if IS_MAC else ("Consolas" if os.name == "nt" else "DejaVu Sans Mono")

PALETTE = {
    "bg": "#0f1117",
    "card": "#171b24",
    "canvas": "#0b0d12",
    "fg": "#f1f5f9",
    "muted": "#8b95a5",
    "accent": "#3b82f6",
    "accent_h": "#2563eb",
    "danger": "#dc2626",
    "danger_h": "#b91c1c",
    "sec": "#232938",
    "sec_h": "#2f374a",
}


def _enable_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _fmt_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    return f"{n / 1024:.1f} KB" if n < 1024 * 1024 else f"{n / (1024 * 1024):.2f} MB"


class ExportDialog(tk.Toplevel):
    """Dialog ekspor ringkas dengan progress bar, ETA, dan dukungan batal aman."""

    def __init__(self, parent: tk.Tk, source_path: str, config: AsciiConfig, default_split: bool, is_image: bool = False):
        super().__init__(parent)
        self.source_path = source_path
        self.config = replace(config)
        self.is_image = is_image
        self.cancel_ev = threading.Event()
        self.running = False
        self.last_out: Optional[str] = None

        self.title("Export Foto ASCII" if is_image else "Export Video ASCII")
        self.resizable(False, False)
        self.configure(bg="#131720")
        self.transient(parent)
        self.grab_set()
        self._build(default_split)

        self.update_idletasks()
        w, h = max(560, self.winfo_reqwidth() + 12), max(360, self.winfo_reqheight() + 12)
        px = max(20, parent.winfo_rootx() + (parent.winfo_width() - w) // 2)
        py = max(20, parent.winfo_rooty() + (parent.winfo_height() - h) // 2)
        self.geometry(f"{w}x{h}+{px}+{py}")
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self, default_split: bool) -> None:
        wrap = ttk.Frame(self, style="Card.TFrame", padding=18)
        wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        ttk.Label(wrap, text="Export Foto ke PNG / TXT / Animasi" if self.is_image else "Export Hasil ke Video / GIF", style="Title.TLabel").pack(anchor="w")
        d_txt = f" • {DISTORTION_MODES[self.config.distortion_mode]}" if self.config.distortion_mode != "none" else ""
        r_txt = " • Reaktif Audio" if self.config.audio_reactive else ""
        summary = (
            f"Sumber: {os.path.basename(self.source_path)}\n"
            f"Preset: {self.config.width} kol • {COLOR_MODES[self.config.color_mode][0]} • "
            f"{CHARSET_PRESETS[self.config.charset_key][0]} • {BG_MODES[self.config.bg_mode]}{d_txt}{r_txt}"
        )
        ttk.Label(wrap, text=summary, style="File.TLabel", justify=tk.LEFT, wraplength=500).pack(anchor="w", pady=(4, 14))

        fmts = (
            ["Gambar PNG Resolusi Tinggi (.png)", "Teks ASCII Murni (.txt)", "Animasi GIF 4 Detik (.gif)", "Video MP4 4 Detik (.mp4)"]
            if self.is_image
            else ["MP4 Video (H.264 + Audio)", "GIF Animasi (15 FPS Web-Ready)"]
        )
        row = ttk.Frame(wrap, style="Card.TFrame")
        row.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(row, text="Format Output:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        self.var_fmt = tk.StringVar(value=fmts[0])
        self.cb_fmt = ttk.Combobox(row, textvariable=self.var_fmt, values=fmts, state="readonly", style="Dark.TCombobox")
        self.cb_fmt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cb_fmt.bind("<<ComboboxSelected>>", self._on_fmt)

        self.var_audio = tk.BooleanVar(value=not self.is_image)
        self.chk_audio = ttk.Checkbutton(wrap, text="Sertakan audio asli dari video sumber (khusus MP4)", variable=self.var_audio, style="Dark.TCheckbutton")
        if not self.is_image:
            self.chk_audio.pack(anchor="w", pady=(0, 4))

        self.var_split = tk.BooleanVar(value=default_split)
        self.chk_split = ttk.Checkbutton(wrap, text="Export tampilan Split View (Asli vs ASCII)", variable=self.var_split, style="Dark.TCheckbutton")
        self.chk_split.pack(anchor="w", pady=(0, 12))

        self.progress = ttk.Progressbar(wrap, mode="determinate", maximum=100.0, style="Dark.Horizontal.TProgressbar")
        self.progress.pack(fill=tk.X, pady=(4, 8))
        self.lbl_prog = ttk.Label(wrap, text="Siap mengekspor.", style="File.TLabel")
        self.lbl_prog.pack(anchor="w", pady=(0, 14))

        btns = ttk.Frame(wrap, style="Card.TFrame")
        btns.pack(fill=tk.X, side=tk.BOTTOM)
        self.btn_open = ttk.Button(btns, text="Buka Folder", style="Secondary.TButton", command=self._open_dir)
        self.btn_cancel = ttk.Button(btns, text="Tutup", style="Secondary.TButton", command=self._on_close)
        self.btn_cancel.pack(side=tk.RIGHT)
        self.btn_start = ttk.Button(btns, text="Pilih Lokasi & Export...", style="Accent.TButton", command=self._start)
        self.btn_start.pack(side=tk.RIGHT, padx=(0, 8))

    def _on_fmt(self, _e=None) -> None:
        fmt = self.var_fmt.get()
        if self.is_image:
            is_txt = ".txt" in fmt
            if is_txt:
                self.var_split.set(False)
            self.chk_split.configure(state=tk.DISABLED if is_txt else tk.NORMAL)
        else:
            is_gif = "GIF" in fmt
            self.var_audio.set(not is_gif)
            self.chk_audio.configure(state=tk.DISABLED if is_gif else tk.NORMAL)

    def _start(self) -> None:
        if self.running:
            return
        fmt = self.var_fmt.get()
        ext_map = [(".png", "Gambar PNG"), (".txt", "Teks ASCII"), ("GIF", "Animasi GIF")]
        ext, desc = next((((".gif" if k == "GIF" else k), d) for k, d in ext_map if k in fmt), (".mp4", "Video MP4 H.264"))
        base = os.path.splitext(os.path.basename(self.source_path))[0]
        out = filedialog.asksaveasfilename(parent=self, title="Simpan Hasil Export", defaultextension=ext, initialfile=f"{base}_ascii{ext}", filetypes=[(f"{desc} (*{ext})", f"*{ext}")])
        if not out:
            return

        self.last_out, self.running = out, True
        self.cancel_ev.clear()
        self.progress["value"] = 0.0
        self.lbl_prog.configure(text="Memulai proses rendering...")
        for w in (self.btn_start, self.cb_fmt, self.chk_split):
            w.configure(state=tk.DISABLED)
        if not self.is_image:
            self.chk_audio.configure(state=tk.DISABLED)
        self.btn_open.pack_forget()
        self.btn_cancel.configure(text="Batalkan")

        opts = ExportOptions(out, include_audio=(not self.is_image and self.var_audio.get() and ext == ".mp4"), split_view=bool(self.var_split.get()))
        fn = export_image_ascii if self.is_image else export_video_ascii

        def _worker() -> None:
            res = fn(
                self.source_path, self.config, opts,
                progress_callback=lambda c, t, e: self._safe_after(self._on_prog, c, t, e),
                cancel_event=self.cancel_ev,
            )
            self._safe_after(self._on_done, res)

        threading.Thread(target=_worker, daemon=True).start()

    def _safe_after(self, fn: Callable, *args) -> None:
        try:
            self.after(0, fn, *args)
        except (tk.TclError, RuntimeError):
            pass

    def _on_prog(self, cur: int, tot: int, eta: float) -> None:
        if not self.winfo_exists():
            return
        pct = min(100.0, cur * 100.0 / max(1, tot))
        self.progress["value"] = pct
        eta_s = f" • Sisa ~{int(round(eta))} dtk" if eta > 0.5 else ""
        self.lbl_prog.configure(text=f"Merender... {pct:.0f}% ({cur}/{tot} frame){eta_s}")

    def _on_done(self, res: ExportResult) -> None:
        if not self.winfo_exists():
            return
        self.running = False
        self.btn_start.configure(state=tk.NORMAL)
        self.cb_fmt.configure(state="readonly")
        self.chk_split.configure(state=tk.NORMAL)
        self._on_fmt()
        self.btn_cancel.configure(text="Tutup")

        if res.cancelled:
            self.progress["value"] = 0.0
            self.lbl_prog.configure(text="Export dibatalkan.")
        elif res.success:
            self.progress["value"] = 100.0
            self.lbl_prog.configure(text=f"Selesai! {res.frames_written} frame • {_fmt_size(res.file_size_bytes)} ({res.elapsed_sec:.1f} dtk)")
            self.btn_open.pack(side=tk.LEFT)
        else:
            self.lbl_prog.configure(text="Export gagal.")
            messagebox.showerror("Export Gagal", res.error or "Terjadi kesalahan saat ekspor.", parent=self)

    def _open_dir(self) -> None:
        if not self.last_out or not os.path.exists(self.last_out):
            return
        abs_path = os.path.abspath(self.last_out)
        folder = os.path.dirname(abs_path)
        try:
            if os.name == "nt":
                os.startfile(folder)
            elif IS_MAC:
                subprocess.Popen(["open", "-R", abs_path])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception:
            pass

    def _on_close(self) -> None:
        if self.running:
            self.cancel_ev.set()
            self.lbl_prog.configure(text="Membatalkan proses export...")
        else:
            self.destroy()


class VideoToAsciiApp:
    """Antarmuka profesional & ringkas untuk Video, Foto, Webcam AI, Audio, dan Distorsi."""

    def __init__(self, root: tk.Tk, initial_media: Optional[str] = None, initial_config: Optional[AsciiConfig] = None):
        self.root = root
        self.root.title("Video to ASCII - Professional Studio")
        self.root.geometry("1180x760")
        self.root.minsize(960, 600)
        self.root.configure(bg=PALETTE["bg"])

        self.converter = AsciiConverter(font_size=14)
        self.config = initial_config or AsciiConfig()
        self.segmenter = SubjectSegmenter()
        self._seg_loading = False
        self.audio_player = VideoAudioPlayer(loop=True)
        self._audio_env: Optional[AudioEnvelope] = None
        self._mic = MicReactor()

        self.video_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_webcam = False
        self.is_image = False
        self.webcam_recorder = LiveWebcamRecorder()
        self.virtual_cam = VirtualCamOutput(width=1280, height=720, fps=30)

        self.fps = 30.0
        self.total_frames = 0
        self.current_frame_idx = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.last_idx_grid: Optional[np.ndarray] = None
        self.last_ascii_img_rgb: Optional[np.ndarray] = None

        self.is_playing = True
        self.is_seeking = False
        self.demo_t0 = self.next_due = time.perf_counter()
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self._maps = {
            "color": {k: v[0] for k, v in COLOR_MODES.items()},
            "style": {k: v[0] for k, v in CHARSET_PRESETS.items()},
            "bg": dict(BG_MODES),
            "dist": dict(DISTORTION_MODES),
            "motion": dict(TEXT_MOTION_MODES),
        }
        self._rev = {name: {v: k for k, v in d.items()} for name, d in self._maps.items()}

        self._setup_styles()
        self._build_ui()

        if self.config.bg_mode in ("subject_only", "hybrid_bg"):
            self._ensure_segmenter_async()
        if initial_media and os.path.exists(initial_media):
            self.load_media(initial_media)
        elif self.config.audio_reactive:
            self._sync_audio_reactor()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _setup_styles(self) -> None:
        st = ttk.Style(self.root)
        try:
            st.theme_use("clam")
        except tk.TclError:
            pass

        c = PALETTE
        st.configure("Card.TFrame", background=c["card"])
        for name, fg, font in [
            ("Title.TLabel", c["fg"], (UI_FONT, 12 if IS_MAC else 11, "bold")),
            ("File.TLabel", c["muted"], (UI_FONT, 10 if IS_MAC else 9)),
            ("Ctrl.TLabel", c["fg"], (UI_FONT, 10 if IS_MAC else 9)),
            ("Value.TLabel", "#60a5fa", (MONO_FONT, 10 if IS_MAC else 9, "bold")),
            ("StatusOK.TLabel", "#34d399", (UI_FONT, 10 if IS_MAC else 9)),
            ("StatusWarn.TLabel", "#fbbf24", (UI_FONT, 10 if IS_MAC else 9)),
        ]:
            st.configure(name, background=c["card"], foreground=fg, font=font)

        for name, bg, hov, fg, pad, font in [
            ("Accent.TButton", c["accent"], c["accent_h"], "#ffffff", (12, 7), (UI_FONT, 10 if IS_MAC else 9, "bold")),
            ("Danger.TButton", c["danger"], c["danger_h"], "#ffffff", (12, 7), (UI_FONT, 10 if IS_MAC else 9, "bold")),
            ("Secondary.TButton", c["sec"], c["sec_h"], c["fg"], (11, 7), (UI_FONT, 10 if IS_MAC else 9)),
        ]:
            st.configure(name, background=bg, foreground=fg, borderwidth=0, focusthickness=0, padding=pad, font=font)
            st.map(name, background=[("active", hov), ("pressed", hov)])

        st.configure("Dark.TCheckbutton", background=c["card"], foreground=c["fg"], font=(UI_FONT, 10 if IS_MAC else 9))
        st.map("Dark.TCheckbutton", background=[("active", c["card"])], foreground=[("active", "#ffffff")])
        st.configure("Dark.Horizontal.TScale", background=c["card"], troughcolor="#252b3b", borderwidth=0, sliderthickness=14)
        st.configure("Dark.Horizontal.TProgressbar", background=c["accent"], troughcolor="#252b3b", borderwidth=0, lightcolor=c["accent"], darkcolor=c["accent"], thickness=10)
        st.configure("Dark.TCombobox", fieldbackground=c["sec"], background=c["sec"], foreground=c["fg"], arrowcolor=c["fg"], borderwidth=0, padding=4)
        st.map("Dark.TCombobox", fieldbackground=[("readonly", c["sec"])], selectbackground=[("readonly", c["sec"])], selectforeground=[("readonly", c["fg"])])

    def _add_slider_col(self, parent: ttk.Frame, col: int, title: str, lo: float, hi: float, val: float, val_txt: str, cb: Callable) -> ttk.Label:
        box = ttk.Frame(parent, style="Card.TFrame")
        box.grid(row=0, column=col, sticky="ew", padx=(0, 12))
        hdr = ttk.Frame(box, style="Card.TFrame")
        hdr.pack(fill=tk.X)
        ttk.Label(hdr, text=title, style="Ctrl.TLabel").pack(side=tk.LEFT)
        lbl = ttk.Label(hdr, text=val_txt, style="Value.TLabel")
        lbl.pack(side=tk.RIGHT)
        sc = ttk.Scale(box, from_=lo, to=hi, orient=tk.HORIZONTAL, style="Dark.Horizontal.TScale", command=cb)
        sc.set(val)
        sc.pack(fill=tk.X, pady=(4, 0))
        return lbl

    def _add_combo_col(self, parent: ttk.Frame, col: int, title: str, map_name: str, cur_key: str, pad_r: int = 12) -> tk.StringVar:
        box = ttk.Frame(parent, style="Card.TFrame")
        box.grid(row=0, column=col, sticky="ew", padx=(0, pad_r))
        ttk.Label(box, text=title, style="Ctrl.TLabel").pack(anchor="w")
        var = tk.StringVar(value=self._maps[map_name][cur_key])
        cb = ttk.Combobox(box, textvariable=var, values=list(self._maps[map_name].values()), state="readonly", style="Dark.TCombobox")
        cb.pack(fill=tk.X, pady=(4, 0))
        cb.bind("<<ComboboxSelected>>", self._on_dropdown_change)
        return var

    def _build_ui(self) -> None:
        # 1. HEADER
        hdr = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 10))
        hdr.pack(fill=tk.X, padx=12, pady=(12, 6))
        ttk.Label(hdr, text="ASCII Studio", style="Title.TLabel").pack(side=tk.LEFT)
        self.lbl_source = ttk.Label(hdr, text="  •  Mode Demo Live (Pilih Video/Foto atau aktifkan Webcam)", style="File.TLabel")
        self.lbl_source.pack(side=tk.LEFT, padx=(4, 0))

        btns = ttk.Frame(hdr, style="Card.TFrame")
        btns.pack(side=tk.RIGHT)
        ttk.Button(btns, text="Pilih Video/Foto", style="Accent.TButton", command=self.choose_video).pack(side=tk.LEFT, padx=(0, 6))
        self.btn_webcam = ttk.Button(btns, text="Webcam", style="Secondary.TButton", command=self.toggle_webcam)
        self.btn_webcam.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_vcam = ttk.Button(btns, text="Virtual Cam", style="Secondary.TButton", command=self.toggle_virtual_cam)
        self.btn_vcam.pack(side=tk.LEFT, padx=(0, 6))
        self.btn_export = ttk.Button(btns, text="Export", style="Secondary.TButton", command=self.handle_export_click)
        self.btn_export.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="Terminal", style="Secondary.TButton", command=self.open_in_terminal).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btns, text="Simpan", style="Secondary.TButton", command=self.save_snapshot).pack(side=tk.LEFT)

        # 2. PREVIEW CANVAS
        pwrap = tk.Frame(self.root, bg="#222836", padx=1, pady=1)
        pwrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)
        self.canvas = tk.Canvas(pwrap, bg=PALETTE["canvas"], highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render_current_frame())

        # 3. PLAYBACK & AUDIO BAR
        pbar = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 8))
        pbar.pack(fill=tk.X, padx=12, pady=(4, 6))
        self.btn_play = ttk.Button(pbar, text="⏸ Jeda", style="Secondary.TButton", width=10, command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_mute = ttk.Button(pbar, text="🔊 Audio", style="Secondary.TButton", width=11, command=self.toggle_mute)
        self.btn_mute.pack(side=tk.LEFT, padx=(0, 6))
        self.scale_vol = ttk.Scale(pbar, from_=0.0, to=1.0, orient=tk.HORIZONTAL, style="Dark.Horizontal.TScale", length=78, command=self._on_volume_change)
        self.scale_vol.set(0.85)
        self.scale_vol.pack(side=tk.LEFT, padx=(0, 12))

        self.var_seek = tk.DoubleVar(value=0.0)
        self.scale_seek = ttk.Scale(pbar, from_=0.0, to=100.0, orient=tk.HORIZONTAL, variable=self.var_seek, style="Dark.Horizontal.TScale", command=self._on_seek_drag)
        self.scale_seek.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        self.scale_seek.bind("<ButtonPress-1>", self._on_seek_press)
        self.scale_seek.bind("<ButtonRelease-1>", self._on_seek_release)
        self.lbl_stats = ttk.Label(pbar, text=f"LIVE DEMO  •  {self.config.width} kol", style="File.TLabel")
        self.lbl_stats.pack(side=tk.RIGHT)

        # 4. CONTROLS CARD (6 KOLOM + BAR KONDISIONAL + TOGGLES)
        card = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 12))
        card.pack(fill=tk.X, padx=12, pady=(0, 12))
        for i in range(6):
            card.columnconfigure(i, weight=1)

        self.lbl_width_val = self._add_slider_col(card, 0, "Detail / Lebar", 60, 360, self.config.width, f"{self.config.width} kol", self._on_width_change)
        self.lbl_contrast_val = self._add_slider_col(card, 1, "Kontras", 0.5, 2.4, self.config.contrast, f"{self.config.contrast:.2f}x", self._on_contrast_change)
        self.var_color = self._add_combo_col(card, 2, "Mode Warna", "color", self.config.color_mode)
        self.var_style = self._add_combo_col(card, 3, "Gaya Karakter", "style", self.config.charset_key)
        self.var_bg = self._add_combo_col(card, 4, "Efek Latar (AI)", "bg", self.config.bg_mode)
        self.var_dist = self._add_combo_col(card, 5, "Efek Distorsi", "dist", self.config.distortion_mode, pad_r=0)

        # Bar kondisional: Isi Kalimat + Gerakan
        self.kalimat_bar = ttk.Frame(card, style="Card.TFrame")
        self.kalimat_bar.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(10, 0))
        ttk.Label(self.kalimat_bar, text="Isi Kalimat:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.var_custom_text = tk.StringVar(value=self.config.custom_text)
        self.var_custom_text.trace_add("write", self._on_custom_text_change)
        ew = tk.Frame(self.kalimat_bar, bg="#2f374a", padx=1, pady=1)
        ew.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Entry(ew, textvariable=self.var_custom_text, bg=PALETTE["sec"], fg=PALETTE["fg"], insertbackground="#60a5fa", relief=tk.FLAT, font=(MONO_FONT, 11 if IS_MAC else 10)).pack(fill=tk.X, ipady=4, padx=6)
        ttk.Label(self.kalimat_bar, text="Gerakan:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(12, 6))
        self.var_motion = tk.StringVar(value=self._maps["motion"][self.config.text_motion])
        cb_m = ttk.Combobox(self.kalimat_bar, textvariable=self.var_motion, values=list(self._maps["motion"].values()), state="readonly", style="Dark.TCombobox", width=18)
        cb_m.pack(side=tk.LEFT)
        cb_m.bind("<<ComboboxSelected>>", self._on_dropdown_change)
        if self.config.charset_key != "kalimat":
            self.kalimat_bar.grid_remove()

        # Bar kondisional: Intensitas Distorsi
        self.dist_bar = ttk.Frame(card, style="Card.TFrame")
        self.dist_bar.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(10, 0))
        ttk.Label(self.dist_bar, text="Intensitas Distorsi:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        sc_d = ttk.Scale(self.dist_bar, from_=0.10, to=1.00, orient=tk.HORIZONTAL, style="Dark.Horizontal.TScale", command=self._on_dist_strength_change)
        sc_d.set(self.config.distortion_strength)
        sc_d.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.lbl_dist_val = ttk.Label(self.dist_bar, text=f"{int(round(self.config.distortion_strength * 100))}%", style="Value.TLabel", width=5)
        self.lbl_dist_val.pack(side=tk.RIGHT)
        if self.config.distortion_mode == "none":
            self.dist_bar.grid_remove()

        # Bar toggle bawah
        brow = ttk.Frame(card, style="Card.TFrame")
        brow.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(10, 0))
        self.var_enhance = tk.BooleanVar(value=self.config.enhance)
        self.var_split = tk.BooleanVar(value=True)
        self.var_invert = tk.BooleanVar(value=self.config.invert)
        self.var_reactive = tk.BooleanVar(value=self.config.audio_reactive)
        for text, var in [
            ("Auto-HD (Tajamkan Detail)", self.var_enhance),
            ("Split Preview (Asli vs ASCII)", self.var_split),
            ("Invert Terang/Gelap", self.var_invert),
            ("Reaktif Audio (Beat)", self.var_reactive),
        ]:
            ttk.Checkbutton(brow, text=text, variable=var, style="Dark.TCheckbutton", command=self._on_toggle_change).pack(side=tk.LEFT, padx=(0, 14))
        self.lbl_ai = ttk.Label(brow, text="", style="File.TLabel")
        self.lbl_ai.pack(side=tk.RIGHT)

    # --- AI SEGMENTER ---

    def _ensure_segmenter_async(self) -> None:
        if self.segmenter.is_ready:
            self.lbl_ai.configure(text="● AI Segmentasi Aktif", style="StatusOK.TLabel")
            return
        if self._seg_loading:
            return
        self._seg_loading = True
        self.lbl_ai.configure(text="⏳ Memuat model AI...", style="StatusWarn.TLabel")
        threading.Thread(target=lambda: self._safe_after(self._on_seg_done, self.segmenter.load()), daemon=True).start()

    def _safe_after(self, fn: Callable, *args) -> None:
        try:
            self.root.after(0, fn, *args)
        except (tk.TclError, RuntimeError):
            pass

    def _on_seg_done(self, ok: bool) -> None:
        self._seg_loading = False
        if not self.root.winfo_exists():
            return
        if ok:
            self.lbl_ai.configure(text="● AI Segmentasi Aktif", style="StatusOK.TLabel")
            self._render_current_frame()
        else:
            self.lbl_ai.configure(text="AI tidak tersedia", style="File.TLabel")
            self.config.bg_mode = "normal"
            self.var_bg.set(self._maps["bg"]["normal"])
            messagebox.showwarning("AI Segmentasi Gagal", self.segmenter.load_error or "Model tidak tersedia.")

    # --- SUMBER MEDIA (VIDEO / FOTO / WEBCAM) ---

    def _sync_audio_reactor(self) -> None:
        """Aktifkan analisis energi video (AudioEnvelope) atau mikrofon live (MicReactor) sesuai sumber aktif."""
        if self._audio_env:
            self._audio_env.cancel()
            self._audio_env = None
        if not self.config.audio_reactive:
            self._mic.stop()
            return
        if self.cap and not self.is_webcam and self.video_path:
            self._mic.stop()
            env = AudioEnvelope()
            self._audio_env = env
            threading.Thread(target=env.load, args=(self.video_path,), daemon=True).start()
        else:
            if not self._mic.start():
                self.config.audio_reactive = False
                self.var_reactive.set(False)
                messagebox.showwarning("Mikrofon Tidak Tersedia", self._mic.error or "Tidak dapat membuka mikrofon.")

    def _release_capture(self) -> None:
        self.audio_player.unload()
        if self._audio_env:
            self._audio_env.cancel()
            self._audio_env = None
        if self.webcam_recorder.is_recording:
            self._stop_webcam_rec(silent=True)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.is_webcam = self.is_image = False
        self.btn_webcam.configure(text="Webcam", style="Secondary.TButton")
        self.btn_export.configure(text="Export", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.NORMAL)
        gc.collect()

    def choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Pilih File Video atau Foto",
            filetypes=[
                ("Video & Foto", "*.mp4 *.mkv *.avi *.mov *.webm *.wmv *.m4v *.jpg *.jpeg *.png *.webp *.bmp"),
                ("File Foto", "*.jpg *.jpeg *.png *.webp *.bmp *.tiff"),
                ("File Video", "*.mp4 *.mkv *.avi *.mov *.webm *.wmv *.m4v"),
                ("Semua File", "*.*"),
            ],
        )
        if path:
            self.load_media(path)

    def load_media(self, path: str) -> None:
        (self.load_image if is_image_file(path) else self.load_video)(path)

    def load_image(self, path: str) -> None:
        img = load_image_bgr(path)
        if img is None:
            messagebox.showerror("Gagal Membuka Foto", f"Tidak bisa membaca file gambar:\n{path}")
            return
        self._release_capture()
        self.segmenter.reset()
        self.video_path, self.is_image, self.fps, self.total_frames, self.current_frame_idx = path, True, 24.0, 0, 0
        self.current_frame_bgr = img
        self.demo_t0 = self.next_due = time.perf_counter()

        h, w = img.shape[:2]
        self.lbl_source.configure(text=f"  •  {os.path.basename(path)} ({w}x{h} • FOTO)")
        self.btn_export.configure(text="Export Foto", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.DISABLED)
        self.var_seek.set(0.0)
        self.btn_mute.configure(text="🔇 Mode Foto", state=tk.DISABLED)
        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self._sync_audio_reactor()
        self._render_current_frame()

    def load_video(self, path: str) -> None:
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Gagal Membuka Video", f"Tidak bisa membaca file:\n{path}")
            return
        self._release_capture()
        self.segmenter.reset()
        self.cap, self.video_path, self.current_frame_idx = cap, path, 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if (fps and fps > 1 and not math.isnan(fps)) else 30.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.lbl_source.configure(text=f"  •  {os.path.basename(path)} ({w}x{h} • {self.fps:.0f} FPS)")
        self.scale_seek.configure(state=tk.NORMAL, to=max(1.0, float(self.total_frames - 1)))
        self.var_seek.set(0.0)

        ret, frame = cap.read()
        if ret:
            self.current_frame_bgr = frame
            self._render_current_frame()

        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self.next_due = time.perf_counter()
        self.audio_player.load_async(
            path,
            initial_time_getter=lambda: 0.0,
            is_playing_getter=lambda: self.is_playing,
            on_ready=lambda ok: self._safe_after(self._on_audio_ready, ok),
        )
        self._sync_audio_reactor()

    def _on_audio_ready(self, ok: bool) -> None:
        if not self.root.winfo_exists():
            return
        if ok:
            self.btn_mute.configure(text="🔇 Bisu" if self.audio_player.is_muted else "🔊 Audio", state=tk.NORMAL)
        else:
            self.btn_mute.configure(text="🔇 Tanpa Audio", state=tk.DISABLED)

    def toggle_mute(self) -> None:
        muted = not self.audio_player.is_muted
        self.audio_player.set_muted(muted)
        self.btn_mute.configure(text="🔇 Bisu" if muted else "🔊 Audio")

    def _on_volume_change(self, val: str) -> None:
        v = float(val)
        self.audio_player.set_volume(v)
        if hasattr(self, "btn_mute"):
            if v <= 0.01 and not self.audio_player.is_muted:
                self.audio_player.set_muted(True)
                self.btn_mute.configure(text="🔇 Bisu")
            elif v > 0.01 and self.audio_player.is_muted:
                self.audio_player.set_muted(False)
                self.btn_mute.configure(text="🔊 Audio")

    def toggle_webcam(self) -> None:
        if self.is_webcam:
            self._release_capture()
            self.video_path, self.total_frames = None, 0
            self.lbl_source.configure(text="  •  Mode Demo Live (Pilih Video/Foto atau aktifkan Webcam)")
            self.is_playing = True
            self.btn_play.configure(text="⏸ Jeda")
            self._sync_audio_reactor()
            return

        if os.name == "nt":
            cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        elif IS_MAC:
            cam = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        else:
            cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            hint = (
                "\n\nDi macOS: buka System Settings → Privacy & Security → Camera dan izinkan Terminal/Python."
                if IS_MAC
                else ""
            )
            messagebox.showerror("Webcam Tidak Ditemukan", f"Tidak dapat mengakses kamera.{hint}")
            return
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._release_capture()
        self.segmenter.reset()
        self.cap, self.video_path, self.is_webcam, self.fps, self.total_frames = cam, None, True, 30.0, 0
        w, h = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH) or 640), int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        self.lbl_source.configure(text=f"  •  ● LIVE WEBCAM ({w}x{h})")
        self.btn_webcam.configure(text="■ Stop Cam", style="Danger.TButton")
        self.btn_export.configure(text="● Rekam MP4", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.DISABLED)
        self.btn_mute.configure(text="🔇 Webcam", state=tk.DISABLED)
        self.var_seek.set(0.0)
        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self.next_due = time.perf_counter()
        self._sync_audio_reactor()

    def toggle_virtual_cam(self) -> None:
        if self.virtual_cam.is_active:
            self.virtual_cam.stop()
            self.btn_vcam.configure(text="Virtual Cam", style="Secondary.TButton")
            self._render_current_frame()
            return
        if self.virtual_cam.start():
            self.btn_vcam.configure(text="● Stop VCam", style="Danger.TButton")
            messagebox.showinfo(
                "Virtual Camera Aktif",
                f"Kamera virtual aktif pada perangkat:\n{self.virtual_cam.device_name} (1280x720)\n\n"
                "Pilih perangkat ini di Zoom, Google Meet, Discord, atau OBS Studio.",
            )
            self._render_current_frame()
        else:
            messagebox.showerror("Virtual Camera Gagal", self.virtual_cam.last_error or "Tidak dapat membuka Virtual Camera.")

    # --- EXPORT, TERMINAL, SNAPSHOT ---

    def handle_export_click(self) -> None:
        if self.is_webcam:
            (self._stop_webcam_rec if self.webcam_recorder.is_recording else self._start_webcam_rec)()
            return
        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showinfo("Pilih Media Dulu", "Silakan pilih file video/foto (atau aktifkan Webcam Live).")
            return
        if self.is_playing:
            self.toggle_play()
        dlg = ExportDialog(self.root, self.video_path, self.config, bool(self.var_split.get()), self.is_image)
        self.root.wait_window(dlg)

    def _start_webcam_rec(self) -> None:
        if self.last_ascii_img_rgb is None:
            return
        out = filedialog.asksaveasfilename(title="Simpan Rekaman Webcam", defaultextension=".mp4", initialfile="webcam_ascii.mp4", filetypes=[("Video MP4 (*.mp4)", "*.mp4")])
        if out:
            try:
                self.webcam_recorder.start(out, self.last_ascii_img_rgb, fps=24.0)
                self.btn_export.configure(text="■ Stop Rekam", style="Danger.TButton")
            except Exception as exc:
                messagebox.showerror("Gagal Merekam", str(exc))

    def _stop_webcam_rec(self, silent: bool = False) -> None:
        res = self.webcam_recorder.stop()
        self.btn_export.configure(text="● Rekam MP4" if self.is_webcam else "Export", style="Secondary.TButton")
        if not silent:
            if res.success:
                messagebox.showinfo("Rekaman Tersimpan", f"Tersimpan ({res.frames_written} frame • {_fmt_size(res.file_size_bytes)}):\n{res.output_path}")
            elif res.error:
                messagebox.showerror("Gagal Menyimpan", res.error)

    def open_in_terminal(self) -> None:
        if self.is_webcam:
            messagebox.showinfo("Mode Terminal", "Mode Terminal mendukung file video & foto.")
            return
        if not self.video_path or not os.path.exists(self.video_path):
            self.choose_video()
            if not self.video_path:
                return
        if self.is_playing:
            self.toggle_play()
        cmd = [
            sys.executable, os.path.abspath(__file__), self.video_path, "--terminal",
            "--color", self.config.color_mode, "--style", self.config.charset_key,
            "--contrast", str(self.config.contrast),
            "--bg", "subject_only" if self.config.bg_mode == "subject_only" else "normal",
            "--distortion", self.config.distortion_mode, "--dist-strength", str(self.config.distortion_strength),
            "--text", self.config.custom_text or DEFAULT_CUSTOM_TEXT, "--text-motion", self.config.text_motion,
        ]
        if not self.config.enhance:
            cmd.append("--no-enhance")
        if self.config.invert:
            cmd.append("--invert")
        if self.config.audio_reactive:
            cmd.append("--audio-reactive")
        try:
            if os.name == "nt":
                subprocess.Popen(cmd, creationflags=subprocess.CREATE_NEW_CONSOLE)
            elif IS_MAC:
                # Buka jendela Terminal.app asli di macOS dengan argumen shell ter-escape aman
                shell_cmd = shlex.join(cmd)
                apple_script = (
                    'tell application "Terminal"\n'
                    "  activate\n"
                    f'  do script "{shell_cmd.replace(chr(92), chr(92) * 2).replace(chr(34), chr(92) + chr(34))}"\n'
                    "end tell"
                )
                subprocess.Popen(["osascript", "-e", apple_script])
            else:
                subprocess.Popen(cmd)
        except Exception as exc:
            messagebox.showerror("Gagal Membuka Terminal", str(exc))

    def save_snapshot(self) -> None:
        if self.last_idx_grid is None or self.last_ascii_img_rgb is None:
            return
        if self.is_playing and not self.is_webcam:
            self.toggle_play()
        out = filedialog.asksaveasfilename(title="Simpan Frame ASCII", defaultextension=".png", initialfile="ascii_snapshot.png", filetypes=[("Gambar PNG (.png)", "*.png"), ("Teks ASCII (.txt)", "*.txt")])
        if out:
            try:
                if out.lower().endswith(".txt"):
                    with open(out, "w", encoding="utf-8") as f:
                        f.write(self.converter.frame_to_text(self.last_idx_grid, self.config))
                else:
                    Image.fromarray(self.last_ascii_img_rgb).save(out)
                messagebox.showinfo("Tersimpan", f"Berhasil disimpan ke:\n{out}")
            except Exception as exc:
                messagebox.showerror("Gagal Menyimpan", str(exc))

    # --- EVENT KONTROL ---

    def toggle_play(self) -> None:
        self.is_playing = not self.is_playing
        self.btn_play.configure(text="⏸ Jeda" if self.is_playing else "▶ Putar")
        (self.audio_player.play if self.is_playing else self.audio_player.pause)()
        self.next_due = time.perf_counter()

    def _seek_to(self, target: int) -> None:
        if not self.cap or self.is_webcam:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        self.segmenter.reset()
        ret, frm = self.cap.read()
        if ret:
            self.current_frame_idx, self.current_frame_bgr = target, frm
            self._render_current_frame()

    def _on_seek_press(self, _e) -> None:
        if not self.is_webcam and not self.is_image:
            self.is_seeking = True
            self.audio_player.pause()

    def _on_seek_drag(self, val: str) -> None:
        if self.is_seeking:
            self._seek_to(int(float(val)))

    def _on_seek_release(self, _e) -> None:
        if self.cap and not self.is_webcam:
            target = int(self.var_seek.get())
            self._seek_to(target)
            self.audio_player.seek(target / max(1.0, self.fps))
            if self.is_playing:
                self.audio_player.play()
        self.is_seeking = False
        self.next_due = time.perf_counter()

    def _on_width_change(self, val: str) -> None:
        self.config.width = int(round(float(val)))
        if hasattr(self, "lbl_width_val"):
            self.lbl_width_val.configure(text=f"{self.config.width} kol")
            self._render_current_frame()

    def _on_contrast_change(self, val: str) -> None:
        self.config.contrast = round(float(val), 2)
        if hasattr(self, "lbl_contrast_val"):
            self.lbl_contrast_val.configure(text=f"{self.config.contrast:.2f}x")
            self._render_current_frame()

    def _on_dist_strength_change(self, val: str) -> None:
        self.config.distortion_strength = round(float(val), 2)
        if hasattr(self, "lbl_dist_val"):
            self.lbl_dist_val.configure(text=f"{int(round(self.config.distortion_strength * 100))}%")
            self._render_current_frame()

    def _on_dropdown_change(self, _e=None) -> None:
        self.config.color_mode = self._rev["color"].get(self.var_color.get(), "rgb")
        self.config.charset_key = self._rev["style"].get(self.var_style.get(), "detail")
        self.config.bg_mode = self._rev["bg"].get(self.var_bg.get(), "normal")
        self.config.distortion_mode = self._rev["dist"].get(self.var_dist.get(), "none")
        self.config.text_motion = self._rev["motion"].get(self.var_motion.get(), "scroll_left")

        (self.kalimat_bar.grid if self.config.charset_key == "kalimat" else self.kalimat_bar.grid_remove)()
        (self.dist_bar.grid if self.config.distortion_mode != "none" else self.dist_bar.grid_remove)()

        if self.config.bg_mode in ("subject_only", "hybrid_bg"):
            self._ensure_segmenter_async()
        else:
            if self.segmenter.is_ready:
                self.segmenter.close()
                gc.collect()
            self.lbl_ai.configure(text="", style="File.TLabel")
        self._render_current_frame()

    def _on_custom_text_change(self, *_a) -> None:
        self.config.custom_text = self.var_custom_text.get()
        if self.config.charset_key == "kalimat":
            self._render_current_frame()

    def _on_toggle_change(self) -> None:
        self.config.enhance, self.config.invert = bool(self.var_enhance.get()), bool(self.var_invert.get())
        new_react = bool(self.var_reactive.get())
        if new_react != self.config.audio_reactive:
            self.config.audio_reactive = new_react
            self._sync_audio_reactor()
        self._render_current_frame()

    # --- RENDERING & LOOP ---

    @staticmethod
    def _fit(img: np.ndarray, bw: int, bh: int) -> np.ndarray:
        ih, iw = img.shape[:2]
        if iw <= 0 or ih <= 0 or bw <= 4 or bh <= 4:
            return img
        s = min(bw / float(iw), bh / float(ih))
        return cv2.resize(img, (max(1, int(round(iw * s))), max(1, int(round(ih * s)))), interpolation=(cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR))

    @staticmethod
    def _badge(img: np.ndarray, txt: str) -> None:
        tw = len(txt) * 9 + 16
        cv2.rectangle(img, (10, 10), (10 + tw, 34), (18, 22, 31), -1)
        cv2.rectangle(img, (10, 10), (10 + tw, 34), (58, 68, 88), 1)
        cv2.putText(img, txt, (18, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (226, 232, 240), 1, cv2.LINE_AA)

    def _render_current_frame(self) -> None:
        if self.current_frame_bgr is None:
            return
        cw, ch = max(64, self.canvas.winfo_width()), max(64, self.canvas.winfo_height())
        seg = self.segmenter if self.segmenter.is_ready else None
        t_sec = self.current_frame_idx / max(1.0, self.fps) if (self.cap and not self.is_webcam) else (time.perf_counter() - self.demo_t0)
        if self.config.audio_reactive:
            if self.cap and not self.is_webcam and self._audio_env:
                a_lvl, a_phase = self._audio_env.sample(t_sec)
            elif self._mic.is_active:
                a_lvl, a_phase = self._mic.sample()
            else:
                a_lvl, a_phase = 0.0, -1.0
        else:
            a_lvl, a_phase = 0.0, -1.0
        rgb, grid = self.converter.render_composed_frame(
            self.current_frame_bgr, self.config, segmenter=seg, t_sec=t_sec,
            audio_level=a_lvl, text_phase=(a_phase if a_phase >= 0.0 else None),
        )
        self.last_idx_grid, self.last_ascii_img_rgb = grid, rgb

        if self.is_webcam and self.webcam_recorder.is_recording:
            self.webcam_recorder.write_frame(rgb)
        if self.virtual_cam.is_active:
            if not self.virtual_cam.send_frame(rgb):
                self.btn_vcam.configure(text="Virtual Cam", style="Secondary.TButton")

        pad = 12
        rows, cols = grid.shape
        if self.var_split.get():
            hw, ah = max(32, (cw - pad * 3) // 2), max(32, ch - pad * 2)
            left = cv2.cvtColor(self._fit(self.current_frame_bgr, hw, ah), cv2.COLOR_BGR2RGB)
            right = self._fit(rgb, hw, ah).copy()
            self._badge(left, "WEBCAM ASLI" if self.is_webcam else ("FOTO ASLI" if self.is_image else "VIDEO ASLI"))
            r_tag = (
                f"HYBRID BG ({cols}x{rows})" if self.config.bg_mode == "hybrid_bg"
                else (f"BRAILLE HD ({cols*2}x{rows*4} px)" if self.config.charset_key == "braille"
                else (f"SKETSA TEPI ({cols}x{rows})" if self.config.charset_key == "edge"
                else (f"KALIMAT ({cols}x{rows})" if self.config.charset_key == "kalimat" else f"ASCII ({cols}x{rows})")))
            )
            self._badge(right, r_tag)
            ch_c = max(left.shape[0], right.shape[0])
            disp = np.full((ch_c, left.shape[1] + 12 + right.shape[1], 3), (11, 13, 18), dtype=np.uint8)
            ly, ry = (ch_c - left.shape[0]) // 2, (ch_c - right.shape[0]) // 2
            disp[ly : ly + left.shape[0], : left.shape[1]] = left
            disp[ry : ry + right.shape[0], left.shape[1] + 12 :] = right
        else:
            disp = self._fit(rgb, max(32, cw - pad * 2), max(32, ch - pad * 2))

        self._photo_ref = ImageTk.PhotoImage(Image.fromarray(disp))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)

        res_info = f"{cols}x{rows} ({cols*2}x{rows*4} px)" if self.config.charset_key == "braille" else f"{cols}x{rows} char"
        vcam_tag = "  •  📡 VCAM" if self.virtual_cam.is_active else ""
        if self.is_webcam:
            rec = f"  •  ● REC {self.webcam_recorder.frames_written}f" if self.webcam_recorder.is_recording else ""
            self.lbl_stats.configure(text=f"LIVE WEBCAM  •  {res_info}{rec}{vcam_tag}")
        elif self.is_image:
            self.lbl_stats.configure(text=f"MODE FOTO  •  {res_info}{vcam_tag}")
        elif self.cap and self.total_frames > 0:
            cs, ts = int(self.current_frame_idx / self.fps), int(self.total_frames / self.fps)
            self.lbl_stats.configure(text=f"{cs//60:02d}:{cs%60:02d} / {ts//60:02d}:{ts%60:02d}  •  {res_info}{vcam_tag}")
        else:
            self.lbl_stats.configure(text=f"LIVE DEMO  •  {res_info}{vcam_tag}")

    def _tick(self) -> None:
        now = time.perf_counter()
        if self.is_playing and not self.is_seeking and now >= self.next_due:
            dt = 1.0 / max(1.0, self.fps)
            if self.is_webcam and self.cap:
                ret, frm = self.cap.read()
                if ret:
                    self.current_frame_bgr = cv2.flip(frm, 1)
                    self._render_current_frame()
            elif self.is_image and self.current_frame_bgr is not None:
                if (
                    self.config.audio_reactive
                    or (self.config.charset_key == "kalimat" and self.config.text_motion != "static")
                    or self.config.distortion_mode in ("glitch", "wave", "crt", "swirl")
                ):
                    self._render_current_frame()
            elif self.cap:
                # Audio adalah Master Clock: video yang menyesuaikan kecepatan audio (jangan pernah seek audio saat play!)
                audio_t = self.audio_player.get_time_sec()
                vid_t = self.current_frame_idx / max(1.0, self.fps)

                if audio_t is not None:
                    diff = audio_t - vid_t
                    # Jika video mendahului audio, tunggu audio menyusul agar tetap lip-sync
                    if diff < -dt * 0.75:
                        self.root.after(10, self._tick)
                        return
                    # Jika video tertinggal di belakang audio, lompati beberapa frame secara halus
                    skip = min(6, max(0, int(diff / dt) - 1)) if diff > dt * 1.5 else 0
                else:
                    skip = min(4, max(0, int((now - self.next_due) / dt)))

                for _ in range(skip):
                    if self.cap.grab():
                        self.current_frame_idx += 1

                ret, frm = self.cap.read()
                if not ret:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.segmenter.reset()
                    self.current_frame_idx = 0
                    self.audio_player.seek(0.0)
                    ret, frm = self.cap.read()
                else:
                    self.current_frame_idx += 1
                if ret:
                    self.current_frame_bgr = frm
                    self.var_seek.set(float(min(self.current_frame_idx, max(0, self.total_frames - 1))))
                    self._render_current_frame()
            else:
                self.current_frame_bgr = generate_demo_frame(now - self.demo_t0)
                self._render_current_frame()
            self.next_due = max(now + 0.004, self.next_due + dt)

        self.root.after(12, self._tick)

    def _on_close(self) -> None:
        self._release_capture()
        self.virtual_cam.stop()
        self._mic.stop()
        self.audio_player.close()
        self.segmenter.close()
        self.root.destroy()


def play_video_ascii(video_path: str) -> None:
    play_video_terminal(video_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Video & Photo to ASCII Studio - UI, Webcam AI, Audio, Distorsi & Exporter.")
    p.add_argument("video", nargs="?", default=None, help="Path file video/foto opsional.")
    p.add_argument("--terminal", "-t", action="store_true", help="Putar/tampilkan langsung di terminal.")
    p.add_argument("--export", "-o", default=None, help="Export langsung ke .mp4/.gif/.png/.txt.")
    p.add_argument("--split", action="store_true", help="Gunakan tampilan Split View saat --export.")
    p.add_argument("--no-audio", action="store_true", help="Matikan audio saat --terminal atau --export .mp4.")
    p.add_argument("--width", "-w", type=int, default=180, help="Lebar karakter (default: 180, maks 360).")
    p.add_argument("--color", choices=list(COLOR_MODES), default="rgb")
    p.add_argument("--style", choices=list(CHARSET_PRESETS), default="detail")
    p.add_argument("--text", default=DEFAULT_CUSTOM_TEXT, help="Kalimat kustom untuk --style kalimat.")
    p.add_argument("--text-motion", choices=list(TEXT_MOTION_MODES), default="scroll_left")
    p.add_argument("--bg", choices=list(BG_MODES), default="normal")
    p.add_argument("--distortion", choices=list(DISTORTION_MODES), default="none")
    p.add_argument("--dist-strength", type=float, default=0.55)
    p.add_argument("--contrast", type=float, default=1.15)
    p.add_argument("--no-enhance", action="store_true")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--audio-reactive", action="store_true", help="Aktifkan denyut visual ASCII mengikuti energi/beat audio.")
    p.add_argument("--speed", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AsciiConfig(
        width=args.width, contrast=args.contrast, charset_key=args.style, color_mode=args.color,
        bg_mode=args.bg, distortion_mode=args.distortion, distortion_strength=max(0.05, min(1.0, args.dist_strength)),
        custom_text=args.text, text_motion=args.text_motion, enhance=not args.no_enhance, invert=args.invert, audio_reactive=args.audio_reactive, speed=args.speed,
    )
    if args.export:
        if not args.video:
            print("Error: Harap sertakan path file video/foto saat menggunakan --export.")
            sys.exit(1)
        opts = ExportOptions(args.export, include_audio=not args.no_audio, split_view=args.split)
        cb = lambda c, t, e: (sys.stdout.write(f"\rMerender: {min(100.0, c*100/max(1,t)):5.1f}% ({c}/{t}) | Sisa ~{int(e)} dtk   "), sys.stdout.flush())
        res = (export_image_ascii if is_image_file(args.video) else export_video_ascii)(args.video, cfg, opts, progress_callback=cb)
        print()
        if res.success:
            print(f"Export selesai! -> {res.output_path} ({res.frames_written} frame, {_fmt_size(res.file_size_bytes)}, {res.elapsed_sec:.1f} dtk)")
        else:
            print(f"Export gagal: {res.error}")
            sys.exit(1)
    elif args.terminal:
        if not args.video:
            print("Error: Harap sertakan path file video/foto saat menggunakan --terminal.")
            sys.exit(1)
        play_video_terminal(args.video, cfg, play_audio=not args.no_audio)
    else:
        _enable_dpi_awareness()
        root = tk.Tk()
        VideoToAsciiApp(root, initial_media=args.video, initial_config=cfg)
        root.mainloop()


if __name__ == "__main__":
    main()

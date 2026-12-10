"""
Video to ASCII Studio — Professional Minimalist UI, Webcam AI & Exporter.

Cara menjalankan:
  1. Buka UI + Live Preview (Video & Webcam):
       python video_to_ascii.py
       python video_to_ascii.py path/ke/video.mp4

  2. Putar langsung di Terminal:
       python video_to_ascii.py path/ke/video.mp4 --terminal --color rgb --style detail

  3. Export langsung via CLI ke .mp4 (H.264 + Audio) atau .gif:
       python video_to_ascii.py path/ke/video.mp4 --export hasil_ascii.mp4 --color matrix --bg hybrid_bg
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk
from typing import Optional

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
from audio_player import VideoAudioPlayer
from exporter import ExportOptions, ExportResult, LiveWebcamRecorder, export_image_ascii, export_video_ascii


def _enable_dpi_awareness() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


class ExportDialog(tk.Toplevel):
    """Dialog ekspor minimalis dengan progress bar real-time, ETA, dan dukungan batal."""

    def __init__(
        self,
        parent: tk.Tk,
        source_video: str,
        config: AsciiConfig,
        default_split: bool,
        is_image: bool = False,
    ):
        super().__init__(parent)
        self.is_image = is_image
        self.title("Export Foto ASCII" if is_image else "Export Video ASCII")
        self.resizable(False, False)
        self.configure(bg="#131720")
        self.transient(parent)
        self.grab_set()

        self.source_video = source_video
        self.config = replace(config)
        self.cancel_event = threading.Event()
        self.is_running = False
        self.last_output_path: Optional[str] = None

        self._build_dialog(default_split)
        self.update_idletasks()
        w = max(560, self.winfo_reqwidth() + 12)
        h = max(360, self.winfo_reqheight() + 12)
        self.geometry(f"{w}x{h}")
        self._center_over_parent(parent)
        self.protocol("WM_DELETE_WINDOW", self._on_close_click)

    def _center_over_parent(self, parent: tk.Tk) -> None:
        self.update_idletasks()
        px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
        py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{max(20, px)}+{max(20, py)}")

    def _build_dialog(self, default_split: bool) -> None:
        wrap = ttk.Frame(self, style="Card.TFrame", padding=18)
        wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        ttk.Label(
            wrap,
            text="Export Foto ke PNG / TXT / Animasi" if self.is_image else "Export Hasil ke Video / GIF",
            style="Title.TLabel",
        ).pack(anchor="w")

        color_lbl = COLOR_MODES[self.config.color_mode][0]
        style_lbl = CHARSET_PRESETS[self.config.charset_key][0]
        bg_lbl = BG_MODES[self.config.bg_mode]
        dist_txt = (
            f" • {DISTORTION_MODES[self.config.distortion_mode]}"
            if self.config.distortion_mode != "none"
            else ""
        )
        summary = f"Sumber: {os.path.basename(self.source_video)}\nPreset: {self.config.width} kol • {color_lbl} • {style_lbl} • {bg_lbl}{dist_txt}"
        ttk.Label(wrap, text=summary, style="File.TLabel", justify=tk.LEFT, wraplength=500).pack(anchor="w", pady=(4, 14))

        # Format Pilihan
        fmt_row = ttk.Frame(wrap, style="Card.TFrame")
        fmt_row.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(fmt_row, text="Format Output:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 10))

        fmt_values = (
            [
                "Gambar PNG Resolusi Tinggi (.png)",
                "Teks ASCII Murni (.txt)",
                "Animasi GIF 4 Detik (.gif)",
                "Video MP4 4 Detik (.mp4)",
            ]
            if self.is_image
            else [
                "MP4 Video (H.264 + Audio)",
                "GIF Animasi (15 FPS Web-Ready)",
            ]
        )
        self.var_fmt = tk.StringVar(value=fmt_values[0])
        self.cb_fmt = ttk.Combobox(
            fmt_row,
            textvariable=self.var_fmt,
            values=fmt_values,
            state="readonly",
            style="Dark.TCombobox",
            width=34,
        )
        self.cb_fmt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.cb_fmt.bind("<<ComboboxSelected>>", self._on_fmt_change)

        # Opsi Checkbox
        self.var_audio = tk.BooleanVar(value=not self.is_image)
        self.chk_audio = ttk.Checkbutton(
            wrap,
            text="Sertakan audio asli dari video sumber (khusus MP4)",
            variable=self.var_audio,
            style="Dark.TCheckbutton",
        )
        if not self.is_image:
            self.chk_audio.pack(anchor="w", pady=(0, 4))

        self.var_split = tk.BooleanVar(value=default_split)
        self.chk_split = ttk.Checkbutton(
            wrap,
            text="Export tampilan Split View (Asli vs ASCII)",
            variable=self.var_split,
            style="Dark.TCheckbutton",
        )
        self.chk_split.pack(anchor="w", pady=(0, 12))

        # Progress bar & Status
        self.progress = ttk.Progressbar(
            wrap,
            mode="determinate",
            maximum=100.0,
            style="Dark.Horizontal.TProgressbar",
        )
        self.progress.pack(fill=tk.X, pady=(4, 8))

        self.lbl_progress = ttk.Label(wrap, text="Siap mengekspor.", style="File.TLabel")
        self.lbl_progress.pack(anchor="w", pady=(0, 14))

        # Tombol Aksi
        btn_row = ttk.Frame(wrap, style="Card.TFrame")
        btn_row.pack(fill=tk.X, side=tk.BOTTOM)

        self.btn_open_dir = ttk.Button(
            btn_row,
            text="Buka Folder",
            style="Secondary.TButton",
            command=self._open_output_folder,
        )

        self.btn_cancel = ttk.Button(
            btn_row,
            text="Tutup",
            style="Secondary.TButton",
            command=self._on_close_click,
        )
        self.btn_cancel.pack(side=tk.RIGHT)

        self.btn_start = ttk.Button(
            btn_row,
            text="Pilih Lokasi & Export...",
            style="Accent.TButton",
            command=self._start_export,
        )
        self.btn_start.pack(side=tk.RIGHT, padx=(0, 8))

    def _on_fmt_change(self, _event: Optional[tk.Event] = None) -> None:
        fmt = self.var_fmt.get()
        if self.is_image:
            if ".txt" in fmt:
                self.var_split.set(False)
                self.chk_split.configure(state=tk.DISABLED)
            else:
                self.chk_split.configure(state=tk.NORMAL)
            return

        is_gif = "GIF" in fmt
        if is_gif:
            self.var_audio.set(False)
            self.chk_audio.configure(state=tk.DISABLED)
        else:
            self.chk_audio.configure(state=tk.NORMAL)
            self.var_audio.set(True)

    def _start_export(self) -> None:
        if self.is_running:
            return
        fmt = self.var_fmt.get()
        base = os.path.splitext(os.path.basename(self.source_video))[0]

        if ".png" in fmt:
            ext, filetypes = ".png", [("Gambar PNG (*.png)", "*.png")]
        elif ".txt" in fmt:
            ext, filetypes = ".txt", [("Teks ASCII (*.txt)", "*.txt")]
        elif "GIF" in fmt:
            ext, filetypes = ".gif", [("Animasi GIF (*.gif)", "*.gif")]
        else:
            ext, filetypes = ".mp4", [("Video MP4 H.264 (*.mp4)", "*.mp4")]

        out_path = filedialog.asksaveasfilename(
            parent=self,
            title="Simpan Hasil Export",
            defaultextension=ext,
            initialfile=f"{base}_ascii{ext}",
            filetypes=filetypes,
        )
        if not out_path:
            return

        self.last_output_path = out_path
        self.is_running = True
        self.cancel_event.clear()
        self.progress["value"] = 0.0
        self.lbl_progress.configure(text="Memulai proses rendering...")
        self.btn_start.configure(state=tk.DISABLED)
        self.cb_fmt.configure(state=tk.DISABLED)
        if not self.is_image:
            self.chk_audio.configure(state=tk.DISABLED)
        self.chk_split.configure(state=tk.DISABLED)
        self.btn_open_dir.pack_forget()
        self.btn_cancel.configure(text="Batalkan")

        opts = ExportOptions(
            output_path=out_path,
            include_audio=(not self.is_image) and bool(self.var_audio.get()) and ext == ".mp4",
            split_view=bool(self.var_split.get()),
        )

        def worker() -> None:
            cb = lambda cur, tot, eta: self.after(0, self._update_progress, cur, tot, eta)
            if self.is_image:
                result = export_image_ascii(
                    source_image_path=self.source_video,
                    config=self.config,
                    options=opts,
                    progress_callback=cb,
                    cancel_event=self.cancel_event,
                )
            else:
                result = export_video_ascii(
                    source_video_path=self.source_video,
                    config=self.config,
                    options=opts,
                    progress_callback=cb,
                    cancel_event=self.cancel_event,
                )
            self.after(0, self._on_export_done, result)

        threading.Thread(target=worker, daemon=True).start()

    def _update_progress(self, cur: int, tot: int, eta: float) -> None:
        if not self.winfo_exists():
            return
        pct = min(100.0, (cur / max(1, tot)) * 100.0)
        self.progress["value"] = pct
        eta_txt = f" • Sisa ~{int(round(eta))} dtk" if eta > 0.5 else ""
        self.lbl_progress.configure(text=f"Merender... {pct:.0f}% ({cur}/{tot} frame){eta_txt}")

    def _on_export_done(self, result: ExportResult) -> None:
        if not self.winfo_exists():
            return
        self.is_running = False
        self.btn_start.configure(state=tk.NORMAL)
        self.cb_fmt.configure(state="readonly")
        self.chk_split.configure(state=tk.NORMAL)
        self._on_fmt_change()
        self.btn_cancel.configure(text="Tutup")

        if result.cancelled:
            self.progress["value"] = 0.0
            self.lbl_progress.configure(text="Export dibatalkan.")
        elif result.success:
            self.progress["value"] = 100.0
            size_txt = _format_size(result.file_size_bytes)
            self.lbl_progress.configure(
                text=f"Selesai! {result.frames_written} frame • {size_txt} ({result.elapsed_sec:.1f} dtk)"
            )
            self.btn_open_dir.pack(side=tk.LEFT)
        else:
            self.lbl_progress.configure(text="Export gagal.")
            messagebox.showerror("Export Gagal", result.error or "Terjadi kesalahan saat ekspor.", parent=self)

    def _open_output_folder(self) -> None:
        if self.last_output_path and os.path.exists(self.last_output_path):
            folder = os.path.dirname(os.path.abspath(self.last_output_path))
            if os.name == "nt":
                os.startfile(folder)

    def _on_close_click(self) -> None:
        if self.is_running:
            self.cancel_event.set()
            self.lbl_progress.configure(text="Membatalkan proses export...")
        else:
            self.destroy()


class VideoToAsciiApp:
    """Antarmuka profesional & minimalis dengan Live Preview Video, Webcam AI, dan Exporter."""

    BG_MAIN = "#0f1117"
    BG_CARD = "#171b24"
    BG_CANVAS = "#0b0d12"
    FG_TEXT = "#f1f5f9"
    FG_MUTED = "#8b95a5"
    ACCENT = "#3b82f6"
    ACCENT_HOVER = "#2563eb"
    DANGER = "#dc2626"
    DANGER_HOVER = "#b91c1c"
    BTN_SEC = "#232938"
    BTN_SEC_HOVER = "#2f374a"

    def __init__(
        self,
        root: tk.Tk,
        initial_video: Optional[str] = None,
        initial_config: Optional[AsciiConfig] = None,
    ):
        self.root = root
        self.root.title("Video to ASCII — Professional Studio")
        self.root.geometry("1180x760")
        self.root.minsize(960, 600)
        self.root.configure(bg=self.BG_MAIN)

        self.converter = AsciiConverter(font_size=14)
        self.config = initial_config if initial_config is not None else AsciiConfig()
        self.segmenter = SubjectSegmenter()
        self._segmenter_loading = False
        self.audio_player = VideoAudioPlayer(loop=True)

        # State Video, Foto & Webcam
        self.video_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_webcam: bool = False
        self.is_image: bool = False
        self.webcam_recorder = LiveWebcamRecorder()

        self.fps: float = 30.0
        self.total_frames: int = 0
        self.current_frame_idx: int = 0
        self.current_frame_bgr: Optional[np.ndarray] = None
        self.last_idx_grid: Optional[np.ndarray] = None
        self.last_ascii_img_rgb: Optional[np.ndarray] = None

        self.is_playing: bool = True
        self.is_seeking_slider: bool = False
        self.demo_start_time: float = time.perf_counter()
        self.next_frame_due: float = time.perf_counter()
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        # Mapping dropdown
        self.color_label_to_key = {v[0]: k for k, v in COLOR_MODES.items()}
        self.color_key_to_label = {k: v[0] for k, v in COLOR_MODES.items()}
        self.style_label_to_key = {v[0]: k for k, v in CHARSET_PRESETS.items()}
        self.style_key_to_label = {k: v[0] for k, v in CHARSET_PRESETS.items()}
        self.bg_label_to_key = {v: k for k, v in BG_MODES.items()}
        self.bg_key_to_label = dict(BG_MODES)
        self.dist_label_to_key = {v: k for k, v in DISTORTION_MODES.items()}
        self.dist_key_to_label = dict(DISTORTION_MODES)
        self.motion_label_to_key = {v: k for k, v in TEXT_MOTION_MODES.items()}
        self.motion_key_to_label = dict(TEXT_MOTION_MODES)

        self._setup_styles()
        self._build_ui()

        if self.config.bg_mode in ("subject_only", "hybrid_bg"):
            self._ensure_segmenter_async()

        if initial_video and os.path.exists(initial_video):
            self.load_media(initial_video)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _setup_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Main.TFrame", background=self.BG_MAIN)
        style.configure("Card.TFrame", background=self.BG_CARD)

        style.configure(
            "Title.TLabel",
            background=self.BG_CARD,
            foreground=self.FG_TEXT,
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "File.TLabel",
            background=self.BG_CARD,
            foreground=self.FG_MUTED,
            font=("Segoe UI", 9),
        )
        style.configure(
            "StatusOK.TLabel",
            background=self.BG_CARD,
            foreground="#34d399",
            font=("Segoe UI", 9),
        )
        style.configure(
            "StatusWarn.TLabel",
            background=self.BG_CARD,
            foreground="#fbbf24",
            font=("Segoe UI", 9),
        )
        style.configure(
            "Ctrl.TLabel",
            background=self.BG_CARD,
            foreground=self.FG_TEXT,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Value.TLabel",
            background=self.BG_CARD,
            foreground="#60a5fa",
            font=("Consolas", 9, "bold"),
        )

        style.configure(
            "Accent.TButton",
            background=self.ACCENT,
            foreground="#ffffff",
            borderwidth=0,
            focusthickness=0,
            padding=(12, 7),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", self.ACCENT_HOVER), ("pressed", self.ACCENT_HOVER)],
        )

        style.configure(
            "Danger.TButton",
            background=self.DANGER,
            foreground="#ffffff",
            borderwidth=0,
            focusthickness=0,
            padding=(12, 7),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Danger.TButton",
            background=[("active", self.DANGER_HOVER), ("pressed", self.DANGER_HOVER)],
        )

        style.configure(
            "Secondary.TButton",
            background=self.BTN_SEC,
            foreground=self.FG_TEXT,
            borderwidth=0,
            focusthickness=0,
            padding=(11, 7),
            font=("Segoe UI", 9),
        )
        style.map(
            "Secondary.TButton",
            background=[("active", self.BTN_SEC_HOVER), ("pressed", self.BTN_SEC_HOVER)],
        )

        style.configure(
            "Dark.TCheckbutton",
            background=self.BG_CARD,
            foreground=self.FG_TEXT,
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", self.BG_CARD)],
            foreground=[("active", "#ffffff")],
        )

        style.configure(
            "Dark.Horizontal.TScale",
            background=self.BG_CARD,
            troughcolor="#252b3b",
            borderwidth=0,
            sliderthickness=14,
        )

        style.configure(
            "Dark.Horizontal.TProgressbar",
            background=self.ACCENT,
            troughcolor="#252b3b",
            borderwidth=0,
            lightcolor=self.ACCENT,
            darkcolor=self.ACCENT,
            thickness=10,
        )

        style.configure(
            "Dark.TCombobox",
            fieldbackground="#232938",
            background="#232938",
            foreground=self.FG_TEXT,
            arrowcolor=self.FG_TEXT,
            borderwidth=0,
            padding=4,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", "#232938")],
            selectbackground=[("readonly", "#232938")],
            selectforeground=[("readonly", self.FG_TEXT)],
        )

    def _build_ui(self) -> None:
        # 1. HEADER BAR
        header = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 10))
        header.pack(fill=tk.X, padx=12, pady=(12, 6))

        title_box = ttk.Frame(header, style="Card.TFrame")
        title_box.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Label(title_box, text="ASCII Studio", style="Title.TLabel").pack(side=tk.LEFT)
        self.lbl_source = ttk.Label(
            title_box,
            text="  •  Mode Demo Live (Pilih Video/Foto atau aktifkan Webcam)",
            style="File.TLabel",
        )
        self.lbl_source.pack(side=tk.LEFT, padx=(4, 0))

        btn_box = ttk.Frame(header, style="Card.TFrame")
        btn_box.pack(side=tk.RIGHT)

        ttk.Button(
            btn_box,
            text="Pilih Video / Foto...",
            style="Accent.TButton",
            command=self.choose_video,
        ).pack(side=tk.LEFT, padx=(0, 6))

        self.btn_webcam = ttk.Button(
            btn_box,
            text="Webcam Live",
            style="Secondary.TButton",
            command=self.toggle_webcam,
        )
        self.btn_webcam.pack(side=tk.LEFT, padx=(0, 6))

        self.btn_export = ttk.Button(
            btn_box,
            text="Export Video",
            style="Secondary.TButton",
            command=self.handle_export_click,
        )
        self.btn_export.pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            btn_box,
            text="Terminal",
            style="Secondary.TButton",
            command=self.open_in_terminal,
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            btn_box,
            text="Simpan Frame",
            style="Secondary.TButton",
            command=self.save_snapshot,
        ).pack(side=tk.LEFT)

        # 2. PREVIEW AREA (TENGAH)
        preview_wrap = tk.Frame(self.root, bg="#222836", padx=1, pady=1)
        preview_wrap.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)

        self.canvas = tk.Canvas(
            preview_wrap,
            bg=self.BG_CANVAS,
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._render_current_frame())

        # 3. PLAYBACK BAR (TIMELINE RINGKAS)
        play_bar = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 8))
        play_bar.pack(fill=tk.X, padx=12, pady=(4, 6))

        self.btn_play = ttk.Button(
            play_bar,
            text="⏸ Jeda",
            style="Secondary.TButton",
            width=10,
            command=self.toggle_play,
        )
        self.btn_play.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_mute = ttk.Button(
            play_bar,
            text="🔊 Audio",
            style="Secondary.TButton",
            width=9,
            command=self.toggle_mute,
        )
        self.btn_mute.pack(side=tk.LEFT, padx=(0, 6))

        self.scale_vol = ttk.Scale(
            play_bar,
            from_=0.0,
            to=1.0,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            length=78,
            command=self._on_volume_change,
        )
        self.scale_vol.set(0.85)
        self.scale_vol.pack(side=tk.LEFT, padx=(0, 12))

        self.var_seek = tk.DoubleVar(value=0.0)
        self.scale_seek = ttk.Scale(
            play_bar,
            from_=0.0,
            to=100.0,
            orient=tk.HORIZONTAL,
            variable=self.var_seek,
            style="Dark.Horizontal.TScale",
            command=self._on_seek_drag,
        )
        self.scale_seek.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        self.scale_seek.bind("<ButtonPress-1>", self._on_seek_press)
        self.scale_seek.bind("<ButtonRelease-1>", self._on_seek_release)

        self.lbl_stats = ttk.Label(
            play_bar,
            text=f"LIVE DEMO  •  {self.config.width} kol",
            style="File.TLabel",
        )
        self.lbl_stats.pack(side=tk.RIGHT)

        # 4. SIMPLE CONTROLS BAR (BAWAH — 6 KOLOM RAPI + KONTROL KONDISIONAL)
        ctrl_card = ttk.Frame(self.root, style="Card.TFrame", padding=(14, 12))
        ctrl_card.pack(fill=tk.X, padx=12, pady=(0, 12))

        for i in range(6):
            ctrl_card.columnconfigure(i, weight=1)

        # Kolom 0: Detail / Lebar
        col0 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col0.grid(row=0, column=0, sticky="ew", padx=(0, 12))
        hdr0 = ttk.Frame(col0, style="Card.TFrame")
        hdr0.pack(fill=tk.X)
        ttk.Label(hdr0, text="Detail / Lebar", style="Ctrl.TLabel").pack(side=tk.LEFT)
        self.lbl_width_val = ttk.Label(hdr0, text=f"{self.config.width} kol", style="Value.TLabel")
        self.lbl_width_val.pack(side=tk.RIGHT)

        scale_w = ttk.Scale(
            col0,
            from_=60,
            to=360,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            command=self._on_width_change,
        )
        scale_w.set(self.config.width)
        scale_w.pack(fill=tk.X, pady=(4, 0))

        # Kolom 1: Kontras
        col1 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col1.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        hdr1 = ttk.Frame(col1, style="Card.TFrame")
        hdr1.pack(fill=tk.X)
        ttk.Label(hdr1, text="Kontras", style="Ctrl.TLabel").pack(side=tk.LEFT)
        self.lbl_contrast_val = ttk.Label(hdr1, text=f"{self.config.contrast:.2f}x", style="Value.TLabel")
        self.lbl_contrast_val.pack(side=tk.RIGHT)

        scale_c = ttk.Scale(
            col1,
            from_=0.5,
            to=2.4,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            command=self._on_contrast_change,
        )
        scale_c.set(self.config.contrast)
        scale_c.pack(fill=tk.X, pady=(4, 0))

        # Kolom 2: Mode Warna
        col2 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col2.grid(row=0, column=2, sticky="ew", padx=(0, 12))
        ttk.Label(col2, text="Mode Warna", style="Ctrl.TLabel").pack(anchor="w")
        self.var_color = tk.StringVar(value=self.color_key_to_label[self.config.color_mode])
        cb_color = ttk.Combobox(
            col2,
            textvariable=self.var_color,
            values=list(self.color_label_to_key.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_color.pack(fill=tk.X, pady=(4, 0))
        cb_color.bind("<<ComboboxSelected>>", self._on_dropdown_change)

        # Kolom 3: Gaya Karakter
        col3 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col3.grid(row=0, column=3, sticky="ew", padx=(0, 12))
        ttk.Label(col3, text="Gaya Karakter", style="Ctrl.TLabel").pack(anchor="w")
        self.var_style = tk.StringVar(value=self.style_key_to_label[self.config.charset_key])
        cb_style = ttk.Combobox(
            col3,
            textvariable=self.var_style,
            values=list(self.style_label_to_key.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_style.pack(fill=tk.X, pady=(4, 0))
        cb_style.bind("<<ComboboxSelected>>", self._on_dropdown_change)

        # Kolom 4: Efek Latar AI (MediaPipe Selfie Segmenter)
        col4 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col4.grid(row=0, column=4, sticky="ew", padx=(0, 12))
        ttk.Label(col4, text="Efek Latar (AI)", style="Ctrl.TLabel").pack(anchor="w")
        self.var_bg = tk.StringVar(value=self.bg_key_to_label[self.config.bg_mode])
        cb_bg = ttk.Combobox(
            col4,
            textvariable=self.var_bg,
            values=list(self.bg_label_to_key.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_bg.pack(fill=tk.X, pady=(4, 0))
        cb_bg.bind("<<ComboboxSelected>>", self._on_dropdown_change)

        # Kolom 5: Efek Distorsi
        col5 = ttk.Frame(ctrl_card, style="Card.TFrame")
        col5.grid(row=0, column=5, sticky="ew")
        ttk.Label(col5, text="Efek Distorsi", style="Ctrl.TLabel").pack(anchor="w")
        self.var_dist = tk.StringVar(value=self.dist_key_to_label[self.config.distortion_mode])
        cb_dist = ttk.Combobox(
            col5,
            textvariable=self.var_dist,
            values=list(self.dist_label_to_key.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_dist.pack(fill=tk.X, pady=(4, 0))
        cb_dist.bind("<<ComboboxSelected>>", self._on_dropdown_change)

        # Baris Input Kalimat Kustom (hanya muncul saat mode "Kalimat Kustom (Teks)" dipilih)
        self.kalimat_bar = ttk.Frame(ctrl_card, style="Card.TFrame")
        self.kalimat_bar.grid(row=1, column=0, columnspan=6, sticky="ew", pady=(10, 0))

        ttk.Label(self.kalimat_bar, text="Isi Kalimat:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        self.var_custom_text = tk.StringVar(value=self.config.custom_text)
        self.var_custom_text.trace_add("write", self._on_custom_text_change)

        entry_wrap = tk.Frame(self.kalimat_bar, bg="#2f374a", padx=1, pady=1)
        entry_wrap.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.entry_custom_text = tk.Entry(
            entry_wrap,
            textvariable=self.var_custom_text,
            bg="#232938",
            fg=self.FG_TEXT,
            insertbackground="#60a5fa",
            relief=tk.FLAT,
            font=("Consolas", 10),
        )
        self.entry_custom_text.pack(fill=tk.X, ipady=4, padx=6)

        ttk.Label(self.kalimat_bar, text="Gerakan:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(12, 6))
        self.var_text_motion = tk.StringVar(
            value=self.motion_key_to_label.get(self.config.text_motion, TEXT_MOTION_MODES["scroll_left"])
        )
        cb_motion = ttk.Combobox(
            self.kalimat_bar,
            textvariable=self.var_text_motion,
            values=list(self.motion_label_to_key.keys()),
            state="readonly",
            style="Dark.TCombobox",
            width=18,
        )
        cb_motion.pack(side=tk.LEFT)
        cb_motion.bind("<<ComboboxSelected>>", self._on_dropdown_change)

        if self.config.charset_key != "kalimat":
            self.kalimat_bar.grid_remove()

        # Baris Slider Intensitas Distorsi (hanya muncul saat efek distorsi aktif)
        self.dist_bar = ttk.Frame(ctrl_card, style="Card.TFrame")
        self.dist_bar.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(10, 0))

        ttk.Label(self.dist_bar, text="Intensitas Distorsi:", style="Ctrl.TLabel").pack(side=tk.LEFT, padx=(0, 10))
        scale_dist = ttk.Scale(
            self.dist_bar,
            from_=0.10,
            to=1.00,
            orient=tk.HORIZONTAL,
            style="Dark.Horizontal.TScale",
            command=self._on_dist_strength_change,
        )
        scale_dist.set(self.config.distortion_strength)
        scale_dist.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.lbl_dist_val = ttk.Label(
            self.dist_bar,
            text=f"{int(round(self.config.distortion_strength * 100))}%",
            style="Value.TLabel",
            width=5,
        )
        self.lbl_dist_val.pack(side=tk.RIGHT)

        if self.config.distortion_mode == "none":
            self.dist_bar.grid_remove()

        # Baris Toggle Bawah
        bottom_row = ttk.Frame(ctrl_card, style="Card.TFrame")
        bottom_row.grid(row=3, column=0, columnspan=6, sticky="ew", pady=(10, 0))

        self.var_enhance = tk.BooleanVar(value=self.config.enhance)
        ttk.Checkbutton(
            bottom_row,
            text="Auto-HD (Tajamkan Detail)",
            variable=self.var_enhance,
            style="Dark.TCheckbutton",
            command=self._on_toggle_change,
        ).pack(side=tk.LEFT, padx=(0, 18))

        self.var_split = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            bottom_row,
            text="Split Preview (Asli vs ASCII)",
            variable=self.var_split,
            style="Dark.TCheckbutton",
            command=self._on_toggle_change,
        ).pack(side=tk.LEFT, padx=(0, 18))

        self.var_invert = tk.BooleanVar(value=self.config.invert)
        ttk.Checkbutton(
            bottom_row,
            text="Invert Terang/Gelap",
            variable=self.var_invert,
            style="Dark.TCheckbutton",
            command=self._on_toggle_change,
        ).pack(side=tk.LEFT)

        self.lbl_ai_status = ttk.Label(bottom_row, text="", style="File.TLabel")
        self.lbl_ai_status.pack(side=tk.RIGHT)

    # --- AI SEGMENTER LAZY LOADER ---

    def _ensure_segmenter_async(self) -> None:
        if self.segmenter.is_ready:
            self.lbl_ai_status.configure(text="● AI Segmentasi Aktif", style="StatusOK.TLabel")
            return
        if self._segmenter_loading:
            return

        self._segmenter_loading = True
        self.lbl_ai_status.configure(text="⏳ Memuat model AI segmentasi...", style="StatusWarn.TLabel")

        def loader() -> None:
            ok = self.segmenter.load()
            self.root.after(0, self._on_segmenter_loaded, ok)

        threading.Thread(target=loader, daemon=True).start()

    def _on_segmenter_loaded(self, ok: bool) -> None:
        self._segmenter_loading = False
        if not self.root.winfo_exists():
            return
        if ok:
            self.lbl_ai_status.configure(text="● AI Segmentasi Aktif", style="StatusOK.TLabel")
            self._render_current_frame()
        else:
            err = self.segmenter.load_error or "Model tidak tersedia."
            self.lbl_ai_status.configure(text="AI tidak tersedia", style="File.TLabel")
            self.config.bg_mode = "normal"
            self.var_bg.set(self.bg_key_to_label["normal"])
            messagebox.showwarning("AI Segmentasi Gagal Dimuat", err)

    # --- SUMBER VIDEO & WEBCAM ---

    def _release_capture(self) -> None:
        self.audio_player.unload()
        if self.webcam_recorder.is_recording:
            self._stop_webcam_recording(silent=True)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_webcam = False
        self.is_image = False
        self.btn_webcam.configure(text="Webcam Live", style="Secondary.TButton")
        self.btn_export.configure(text="Export", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.NORMAL)
        gc.collect()

    def choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Pilih File Video atau Foto",
            filetypes=[
                ("Video & Foto", "*.mp4 *.mkv *.avi *.mov *.webm *.wmv *.m4v *.jpg *.jpeg *.png *.webp *.bmp"),
                ("File Foto / Gambar", "*.jpg *.jpeg *.png *.webp *.bmp *.tiff"),
                ("File Video", "*.mp4 *.mkv *.avi *.mov *.webm *.wmv *.m4v"),
                ("Semua File", "*.*"),
            ],
        )
        if path:
            self.load_media(path)

    def load_media(self, path: str) -> None:
        if is_image_file(path):
            self.load_image(path)
        else:
            self.load_video(path)

    def load_image(self, path: str) -> None:
        img_bgr = load_image_bgr(path)
        if img_bgr is None:
            messagebox.showerror("Gagal Membuka Foto", f"Tidak bisa membaca file gambar:\n{path}")
            return

        self._release_capture()
        self.segmenter.reset()

        self.video_path = path
        self.is_image = True
        self.is_webcam = False
        self.fps = 24.0
        self.total_frames = 0
        self.current_frame_idx = 0
        self.current_frame_bgr = img_bgr
        self.demo_start_time = time.perf_counter()

        h, w = img_bgr.shape[:2]
        name = os.path.basename(path)
        self.lbl_source.configure(text=f"  •  {name} ({w}x{h} • FOTO)")
        self.btn_export.configure(text="Export Foto", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.DISABLED)
        self.var_seek.set(0.0)
        self.btn_mute.configure(text="🔇 Mode Foto", state=tk.DISABLED)

        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self.next_frame_due = time.perf_counter()
        self._render_current_frame()

    def load_video(self, path: str) -> None:
        new_cap = cv2.VideoCapture(path)
        if not new_cap.isOpened():
            messagebox.showerror("Gagal Membuka Video", f"Tidak bisa membaca file:\n{path}")
            return

        self._release_capture()
        self.segmenter.reset()

        self.cap = new_cap
        self.video_path = path
        self.is_webcam = False
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if (fps and fps > 1 and not math.isnan(fps)) else 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.current_frame_idx = 0

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        name = os.path.basename(path)
        self.lbl_source.configure(text=f"  •  {name} ({w}x{h} • {self.fps:.0f} FPS)")

        self.scale_seek.configure(state=tk.NORMAL, to=max(1.0, float(self.total_frames - 1)))
        self.var_seek.set(0.0)

        ret, frame = self.cap.read()
        if ret:
            self.current_frame_bgr = frame
            self._render_current_frame()

        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self.next_frame_due = time.perf_counter()

        def _safe_audio_ready(has_a: bool) -> None:
            try:
                self.root.after(0, self._on_audio_ready, has_a)
            except (tk.TclError, RuntimeError):
                pass

        # Muat & sinkronkan audio asli video di background thread
        self.audio_player.load_async(
            path,
            initial_time_getter=lambda: self.current_frame_idx / max(1.0, self.fps),
            is_playing_getter=lambda: self.is_playing,
            on_ready=_safe_audio_ready,
        )

    def _on_audio_ready(self, has_audio: bool) -> None:
        if not self.root.winfo_exists():
            return
        if has_audio:
            self.btn_mute.configure(
                text="🔇 Bisu" if self.audio_player.is_muted else "🔊 Audio",
                state=tk.NORMAL,
            )
        else:
            self.btn_mute.configure(text="🔇 Tanpa Audio", state=tk.DISABLED)

    def toggle_mute(self) -> None:
        new_muted = not self.audio_player.is_muted
        self.audio_player.set_muted(new_muted)
        self.btn_mute.configure(text="🔇 Bisu" if new_muted else "🔊 Audio")

    def _on_volume_change(self, val_str: str) -> None:
        vol = float(val_str)
        self.audio_player.set_volume(vol)
        if vol <= 0.01 and not self.audio_player.is_muted:
            self.audio_player.set_muted(True)
            if hasattr(self, "btn_mute"):
                self.btn_mute.configure(text="🔇 Bisu")
        elif vol > 0.01 and self.audio_player.is_muted:
            self.audio_player.set_muted(False)
            if hasattr(self, "btn_mute"):
                self.btn_mute.configure(text="🔊 Audio")

    def toggle_webcam(self) -> None:
        if self.is_webcam:
            self._release_capture()
            self.video_path = None
            self.total_frames = 0
            self.lbl_source.configure(text="  •  Mode Demo Live (Pilih video atau aktifkan Webcam)")
            self.is_playing = True
            self.btn_play.configure(text="⏸ Jeda")
            return

        cam_cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not cam_cap.isOpened():
            cam_cap = cv2.VideoCapture(0)
        if not cam_cap.isOpened():
            messagebox.showerror(
                "Webcam Tidak Ditemukan",
                "Tidak dapat mengakses kamera. Pastikan webcam terpasang dan tidak sedang dipakai aplikasi lain.",
            )
            return

        cam_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        self._release_capture()
        self.segmenter.reset()
        self.cap = cam_cap
        self.video_path = None
        self.is_webcam = True
        self.fps = 30.0
        self.total_frames = 0

        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        self.lbl_source.configure(text=f"  •  ● LIVE WEBCAM ({w}x{h})")
        self.btn_webcam.configure(text="■ Stop Webcam", style="Danger.TButton")
        self.btn_export.configure(text="● Rekam MP4", style="Secondary.TButton")
        self.scale_seek.configure(state=tk.DISABLED)
        self.btn_mute.configure(text="🔇 Webcam", state=tk.DISABLED)
        self.var_seek.set(0.0)

        self.is_playing = True
        self.btn_play.configure(text="⏸ Jeda")
        self.next_frame_due = time.perf_counter()

    # --- EXPORT VIDEO / REKAM WEBCAM ---

    def handle_export_click(self) -> None:
        if self.is_webcam:
            if self.webcam_recorder.is_recording:
                self._stop_webcam_recording()
            else:
                self._start_webcam_recording()
            return

        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showinfo(
                "Pilih Video Dulu",
                "Silakan pilih file video terlebih dahulu (atau aktifkan Webcam Live untuk merekam).",
            )
            return

        was_playing = self.is_playing
        if was_playing:
            self.toggle_play()

        dlg = ExportDialog(
            self.root,
            source_video=self.video_path,
            config=self.config,
            default_split=bool(self.var_split.get()),
            is_image=self.is_image,
        )
        self.root.wait_window(dlg)

    def _start_webcam_recording(self) -> None:
        if self.last_ascii_img_rgb is None:
            return
        out_path = filedialog.asksaveasfilename(
            title="Simpan Rekaman Webcam ASCII",
            defaultextension=".mp4",
            initialfile="webcam_ascii.mp4",
            filetypes=[("Video MP4 H.264 (*.mp4)", "*.mp4")],
        )
        if not out_path:
            return
        try:
            self.webcam_recorder.start(out_path, self.last_ascii_img_rgb, fps=24.0)
            self.btn_export.configure(text="■ Stop Rekam", style="Danger.TButton")
        except Exception as exc:
            messagebox.showerror("Gagal Memulai Rekaman", str(exc))

    def _stop_webcam_recording(self, silent: bool = False) -> None:
        res = self.webcam_recorder.stop()
        self.btn_export.configure(text="● Rekam MP4" if self.is_webcam else "Export Video", style="Secondary.TButton")
        if not silent:
            if res.success:
                messagebox.showinfo(
                    "Rekaman Tersimpan",
                    f"Rekaman berhasil disimpan ({res.frames_written} frame • {_format_size(res.file_size_bytes)}):\n{res.output_path}",
                )
            elif res.error:
                messagebox.showerror("Gagal Menyimpan Rekaman", res.error)

    # --- EVENT KONTROL UI ---

    def toggle_play(self) -> None:
        self.is_playing = not self.is_playing
        self.btn_play.configure(text="⏸ Jeda" if self.is_playing else "▶ Putar")
        if self.is_playing:
            self.audio_player.play()
        else:
            self.audio_player.pause()
        self.next_frame_due = time.perf_counter()

    def _on_seek_press(self, _event: tk.Event) -> None:
        if not self.is_webcam:
            self.is_seeking_slider = True
            self.audio_player.pause()

    def _on_seek_drag(self, val_str: str) -> None:
        if not self.is_seeking_slider or self.cap is None or self.is_webcam:
            return
        target = int(float(val_str))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        self.segmenter.reset()
        ret, frame = self.cap.read()
        if ret:
            self.current_frame_idx = target
            self.current_frame_bgr = frame
            self._render_current_frame()

    def _on_seek_release(self, _event: tk.Event) -> None:
        if self.cap is not None and not self.is_webcam:
            target = int(self.var_seek.get())
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            self.segmenter.reset()
            ret, frame = self.cap.read()
            if ret:
                self.current_frame_idx = target
                self.current_frame_bgr = frame
                self._render_current_frame()
            self.audio_player.seek(target / max(1.0, self.fps))
            if self.is_playing:
                self.audio_player.play()
        self.is_seeking_slider = False
        self.next_frame_due = time.perf_counter()

    def _on_width_change(self, val_str: str) -> None:
        w = int(round(float(val_str)))
        self.config.width = w
        if hasattr(self, "lbl_width_val"):
            self.lbl_width_val.configure(text=f"{w} kol")
            self._render_current_frame()

    def _on_contrast_change(self, val_str: str) -> None:
        c = round(float(val_str), 2)
        self.config.contrast = c
        if hasattr(self, "lbl_contrast_val"):
            self.lbl_contrast_val.configure(text=f"{c:.2f}x")
            self._render_current_frame()

    def _on_dropdown_change(self, _event: Optional[tk.Event] = None) -> None:
        self.config.color_mode = self.color_label_to_key.get(self.var_color.get(), "rgb")
        self.config.charset_key = self.style_label_to_key.get(self.var_style.get(), "detail")
        new_bg = self.bg_label_to_key.get(self.var_bg.get(), "normal")
        self.config.bg_mode = new_bg
        self.config.distortion_mode = self.dist_label_to_key.get(self.var_dist.get(), "none")
        self.config.text_motion = self.motion_label_to_key.get(self.var_text_motion.get(), "scroll_left")

        if self.config.charset_key == "kalimat":
            self.kalimat_bar.grid()
        else:
            self.kalimat_bar.grid_remove()

        if self.config.distortion_mode != "none":
            self.dist_bar.grid()
        else:
            self.dist_bar.grid_remove()

        if new_bg in ("subject_only", "hybrid_bg"):
            self._ensure_segmenter_async()
        else:
            if self.segmenter.is_ready:
                self.segmenter.close()
                gc.collect()
            self.lbl_ai_status.configure(text="", style="File.TLabel")

        self._render_current_frame()

    def _on_dist_strength_change(self, val_str: str) -> None:
        s = round(float(val_str), 2)
        self.config.distortion_strength = s
        if hasattr(self, "lbl_dist_val"):
            self.lbl_dist_val.configure(text=f"{int(round(s * 100))}%")
            self._render_current_frame()

    def _on_custom_text_change(self, *_args) -> None:
        self.config.custom_text = self.var_custom_text.get()
        if self.config.charset_key == "kalimat":
            self._render_current_frame()

    def _on_toggle_change(self) -> None:
        self.config.enhance = bool(self.var_enhance.get())
        self.config.invert = bool(self.var_invert.get())
        self._render_current_frame()

    def open_in_terminal(self) -> None:
        if self.is_webcam:
            messagebox.showinfo("Mode Terminal", "Mode Terminal saat ini mendukung file video (.mp4/.mkv/dll).")
            return

        if not self.video_path or not os.path.exists(self.video_path):
            self.choose_video()
            if not self.video_path:
                return

        if self.is_playing:
            self.toggle_play()

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            self.video_path,
            "--terminal",
            "--color",
            self.config.color_mode,
            "--style",
            self.config.charset_key,
            "--contrast",
            str(self.config.contrast),
            "--bg",
            "subject_only" if self.config.bg_mode == "subject_only" else "normal",
            "--distortion",
            self.config.distortion_mode,
            "--dist-strength",
            str(self.config.distortion_strength),
            "--text",
            self.config.custom_text or DEFAULT_CUSTOM_TEXT,
            "--text-motion",
            self.config.text_motion,
        ]
        if not self.config.enhance:
            cmd.append("--no-enhance")
        if self.config.invert:
            cmd.append("--invert")

        creation_flags = subprocess.CREATE_NEW_CONSOLE if os.name == "nt" else 0
        try:
            subprocess.Popen(cmd, creationflags=creation_flags)
        except Exception as exc:
            messagebox.showerror("Gagal Membuka Terminal", str(exc))

    def save_snapshot(self) -> None:
        if self.last_idx_grid is None or self.last_ascii_img_rgb is None:
            return

        was_playing = self.is_playing
        if was_playing and not self.is_webcam:
            self.toggle_play()

        out_path = filedialog.asksaveasfilename(
            title="Simpan Frame ASCII",
            defaultextension=".png",
            initialfile="ascii_snapshot.png",
            filetypes=[
                ("Gambar Preview ASCII (.png)", "*.png"),
                ("Teks ASCII Murni (.txt)", "*.txt"),
            ],
        )
        if out_path:
            try:
                if out_path.lower().endswith(".txt"):
                    txt = self.converter.frame_to_text(self.last_idx_grid, self.config)
                    with open(out_path, "w", encoding="utf-8") as f:
                        f.write(txt)
                else:
                    Image.fromarray(self.last_ascii_img_rgb).save(out_path)
                messagebox.showinfo("Tersimpan", f"Berhasil disimpan ke:\n{out_path}")
            except Exception as exc:
                messagebox.showerror("Gagal Menyimpan", str(exc))

    # --- RENDERING & PLAYBACK LOOP ---

    def _fit_to_box(self, img_rgb: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
        ih, iw = img_rgb.shape[:2]
        if iw <= 0 or ih <= 0 or box_w <= 4 or box_h <= 4:
            return img_rgb
        scale = min(box_w / float(iw), box_h / float(ih))
        nw = max(1, int(round(iw * scale)))
        nh = max(1, int(round(ih * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        return cv2.resize(img_rgb, (nw, nh), interpolation=interp)

    def _draw_badge(self, img_rgb: np.ndarray, label: str) -> None:
        tw = len(label) * 9 + 16
        cv2.rectangle(img_rgb, (10, 10), (10 + tw, 34), (18, 22, 31), -1)
        cv2.rectangle(img_rgb, (10, 10), (10 + tw, 34), (58, 68, 88), 1)
        cv2.putText(
            img_rgb,
            label,
            (18, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (226, 232, 240),
            1,
            cv2.LINE_AA,
        )

    def _render_current_frame(self) -> None:
        if self.current_frame_bgr is None:
            return

        cw = max(64, self.canvas.winfo_width())
        ch = max(64, self.canvas.winfo_height())

        seg = self.segmenter if self.segmenter.is_ready else None
        t_sec = (
            self.current_frame_idx / max(1.0, self.fps)
            if (self.cap is not None and not self.is_webcam)
            else (time.perf_counter() - self.demo_start_time)
        )
        composed_rgb, idx_grid = self.converter.render_composed_frame(
            self.current_frame_bgr,
            self.config,
            segmenter=seg,
            t_sec=t_sec,
        )

        self.last_idx_grid = idx_grid
        self.last_ascii_img_rgb = composed_rgb

        if self.is_webcam and self.webcam_recorder.is_recording:
            self.webcam_recorder.write_frame(composed_rgb)

        pad = 12
        if self.var_split.get():
            half_w = max(32, (cw - pad * 3) // 2)
            avail_h = max(32, ch - pad * 2)

            # Resize dulu sebelum BGR->RGB agar tidak mengalokasi buffer RGB 1080p/4K utuh
            left_bgr = self._fit_to_box(self.current_frame_bgr, half_w, avail_h)
            left_img = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2RGB)
            right_img = self._fit_to_box(composed_rgb, half_w, avail_h).copy()

            left_lbl = (
                "WEBCAM ASLI"
                if self.is_webcam
                else ("FOTO ASLI" if self.is_image else "VIDEO ASLI")
            )
            if self.config.bg_mode == "hybrid_bg":
                right_lbl = f"HYBRID BG ({idx_grid.shape[1]}x{idx_grid.shape[0]})"
            elif self.config.charset_key == "braille":
                right_lbl = f"BRAILLE HD ({idx_grid.shape[1] * 2}x{idx_grid.shape[0] * 4} px)"
            elif self.config.charset_key == "kalimat":
                right_lbl = f"KALIMAT ({idx_grid.shape[1]}x{idx_grid.shape[0]})"
            else:
                right_lbl = f"ASCII ({idx_grid.shape[1]}x{idx_grid.shape[0]})"
            self._draw_badge(left_img, left_lbl)
            self._draw_badge(right_img, right_lbl)

            comp_h = max(left_img.shape[0], right_img.shape[0])
            gap = 12
            comp_w = left_img.shape[1] + gap + right_img.shape[1]
            composed = np.full((comp_h, comp_w, 3), (11, 13, 18), dtype=np.uint8)

            ly = (comp_h - left_img.shape[0]) // 2
            ry = (comp_h - right_img.shape[0]) // 2
            composed[ly : ly + left_img.shape[0], : left_img.shape[1]] = left_img
            rx = left_img.shape[1] + gap
            composed[ry : ry + right_img.shape[0], rx : rx + right_img.shape[1]] = right_img
            display_rgb = composed
        else:
            display_rgb = self._fit_to_box(composed_rgb, max(32, cw - pad * 2), max(32, ch - pad * 2))

        pil_img = Image.fromarray(display_rgb)
        self._photo_ref = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo_ref, anchor=tk.CENTER)

        rows, cols = idx_grid.shape
        res_info = (
            f"{cols}x{rows} ({cols * 2}x{rows * 4} px)"
            if self.config.charset_key == "braille"
            else f"{cols}x{rows} char"
        )
        if self.is_webcam:
            rec_tag = f"  •  ● REC {self.webcam_recorder.frames_written}f" if self.webcam_recorder.is_recording else ""
            self.lbl_stats.configure(text=f"LIVE WEBCAM  •  {res_info}{rec_tag}")
        elif self.is_image:
            self.lbl_stats.configure(text=f"MODE FOTO  •  {res_info}")
        elif self.cap is not None and self.total_frames > 0:
            cur_s = int(self.current_frame_idx / self.fps)
            tot_s = int(self.total_frames / self.fps)
            self.lbl_stats.configure(
                text=f"{cur_s // 60:02d}:{cur_s % 60:02d} / {tot_s // 60:02d}:{tot_s % 60:02d}  •  {res_info}"
            )
        else:
            self.lbl_stats.configure(text=f"LIVE DEMO  •  {res_info}")

    def _tick(self) -> None:
        now = time.perf_counter()
        if self.is_playing and not self.is_seeking_slider:
            frame_interval = 1.0 / max(1.0, self.fps)
            if now >= self.next_frame_due:
                if self.is_webcam and self.cap is not None:
                    ret, frame = self.cap.read()
                    if ret:
                        # Mirror horizontal agar natural seperti cermin
                        self.current_frame_bgr = cv2.flip(frame, 1)
                        self._render_current_frame()
                elif self.is_image and self.current_frame_bgr is not None:
                    # Render ulang hanya saat ada efek bergerak (Kalimat bergerak / Distorsi animasi) agar hemat CPU
                    is_animated_photo = (
                        (self.config.charset_key == "kalimat" and self.config.text_motion != "static")
                        or self.config.distortion_mode in ("glitch", "wave", "crt", "swirl")
                    )
                    if is_animated_photo:
                        self._render_current_frame()
                elif self.cap is not None:
                    behind = int((now - self.next_frame_due) / frame_interval)
                    for _ in range(min(4, max(0, behind))):
                        if self.cap.grab():
                            self.current_frame_idx += 1

                    ret, frame = self.cap.read()
                    if not ret:
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.segmenter.reset()
                        self.current_frame_idx = 0
                        self.audio_player.seek(0.0)
                        ret, frame = self.cap.read()
                    else:
                        self.current_frame_idx += 1
                        # Jaga sinkronisasi audio jika selisih > 0.35 detik
                        audio_t = self.audio_player.get_time_sec()
                        vid_t = self.current_frame_idx / max(1.0, self.fps)
                        if audio_t is not None and abs(audio_t - vid_t) > 0.35:
                            self.audio_player.seek(vid_t)

                    if ret:
                        self.current_frame_bgr = frame
                        self.var_seek.set(float(min(self.current_frame_idx, max(0, self.total_frames - 1))))
                        self._render_current_frame()
                else:
                    t = now - self.demo_start_time
                    self.current_frame_bgr = generate_demo_frame(t)
                    self._render_current_frame()

                self.next_frame_due = max(now + 0.004, self.next_frame_due + frame_interval)

        self.root.after(12, self._tick)

    def _on_close(self) -> None:
        self._release_capture()
        self.audio_player.close()
        self.segmenter.close()
        self.root.destroy()


def play_video_ascii(video_path: str) -> None:
    play_video_terminal(video_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Video to ASCII Studio — UI Minimalis, Webcam AI, Terminal Player & Export MP4/GIF."
    )
    parser.add_argument("video", nargs="?", default=None, help="Path file video opsional.")
    parser.add_argument("--terminal", "-t", action="store_true", help="Putar langsung di dalam terminal.")
    parser.add_argument("--export", "-o", default=None, help="Export langsung ke file .mp4 atau .gif tanpa UI.")
    parser.add_argument("--split", action="store_true", help="Sertakan Split Preview (Asli vs ASCII) saat --export.")
    parser.add_argument("--no-audio", action="store_true", help="Jangan sertakan audio asli saat --export .mp4.")
    parser.add_argument("--width", "-w", type=int, default=180, help="Lebar karakter ASCII (default: 180, maks 360).")
    parser.add_argument("--color", choices=list(COLOR_MODES.keys()), default="rgb", help="Mode warna.")
    parser.add_argument("--style", choices=list(CHARSET_PRESETS.keys()), default="detail", help="Gaya karakter.")
    parser.add_argument("--text", default=DEFAULT_CUSTOM_TEXT, help="Kalimat kustom untuk mode --style kalimat.")
    parser.add_argument(
        "--text-motion",
        choices=list(TEXT_MOTION_MODES.keys()),
        default="scroll_left",
        help="Animasi gerakan kalimat kustom: scroll_left, scroll_right, rain_down, diagonal, static.",
    )
    parser.add_argument("--bg", choices=list(BG_MODES.keys()), default="normal", help="Efek latar AI.")
    parser.add_argument(
        "--distortion",
        choices=list(DISTORTION_MODES.keys()),
        default="none",
        help="Efek distorsi: none, glitch, wave, crt, fisheye, swirl.",
    )
    parser.add_argument("--dist-strength", type=float, default=0.55, help="Intensitas distorsi (0.1 - 1.0).")
    parser.add_argument("--contrast", type=float, default=1.15, help="Tingkat kontras (default: 1.15).")
    parser.add_argument("--no-enhance", action="store_true", help="Matikan fitur Auto-HD.")
    parser.add_argument("--invert", action="store_true", help="Balik tingkat terang/gelap karakter.")
    parser.add_argument("--speed", type=float, default=1.0, help="Kecepatan putar di terminal.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AsciiConfig(
        width=args.width,
        contrast=args.contrast,
        charset_key=args.style,
        color_mode=args.color,
        bg_mode=args.bg,
        distortion_mode=args.distortion,
        distortion_strength=max(0.05, min(1.0, args.dist_strength)),
        custom_text=args.text,
        text_motion=args.text_motion,
        enhance=not args.no_enhance,
        invert=args.invert,
        speed=args.speed,
    )

    if args.export:
        if not args.video:
            print("Error: Harap sertakan path file video saat menggunakan --export.")
            sys.exit(1)

        def cli_progress(cur: int, tot: int, eta: float) -> None:
            pct = min(100.0, (cur / max(1, tot)) * 100.0)
            sys.stdout.write(f"\rMerender ASCII: {pct:5.1f}% ({cur}/{tot} frame) | Sisa ~{int(eta)} dtk   ")
            sys.stdout.flush()

        opts = ExportOptions(
            output_path=args.export,
            include_audio=not args.no_audio,
            split_view=args.split,
        )
        if is_image_file(args.video):
            res = export_image_ascii(args.video, cfg, opts, progress_callback=cli_progress)
        else:
            res = export_video_ascii(args.video, cfg, opts, progress_callback=cli_progress)
        print()
        if res.success:
            print(
                f"Export selesai! -> {res.output_path} "
                f"({res.frames_written} frame, {_format_size(res.file_size_bytes)}, {res.elapsed_sec:.1f} dtk)"
            )
        else:
            print(f"Export gagal: {res.error}")
            sys.exit(1)
    elif args.terminal:
        if not args.video:
            print("Error: Harap sertakan path file video saat menggunakan --terminal.")
            sys.exit(1)
        play_video_terminal(args.video, cfg, play_audio=not args.no_audio)
    else:
        _enable_dpi_awareness()
        root = tk.Tk()
        VideoToAsciiApp(root, initial_video=args.video, initial_config=cfg)
        root.mainloop()


if __name__ == "__main__":
    main()

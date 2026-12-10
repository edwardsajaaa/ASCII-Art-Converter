"""
Pemutar audio sinkron untuk video menggunakan FFmpeg (imageio-ffmpeg) + sounddevice.
Menyimpan PCM stereo int16 secara hemat memori dan melakukan streaming real-time
tanpa jeda dengan dukungan Play/Pause, Seek presisi, Loop, Mute, dan Volume.
"""

from __future__ import annotations

import os
import subprocess
import threading
from typing import Callable, Optional

import imageio_ffmpeg
import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None


CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
SAMPLE_RATE = 44100
CHANNELS = 2


class VideoAudioPlayer:
    """Pemutar trek audio asli video secara thread-safe & sinkron dengan pemutaran frame."""

    def __init__(self, loop: bool = True):
        self.loop = loop
        self._lock = threading.Lock()
        self._pcm: Optional[np.ndarray] = None  # shape (N, 2), dtype int16
        self._pos: int = 0
        self._playing: bool = False
        self._muted: bool = False
        self._volume: float = 0.85
        self._stream = None
        self._load_gen: int = 0
        self._active_proc: Optional[subprocess.Popen] = None
        self.has_audio: bool = False
        self.duration_sec: float = 0.0
        self.last_error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return sd is not None

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def volume(self) -> float:
        return self._volume

    def _decode_pcm(self, video_path: str, gen_id: int) -> Optional[np.ndarray]:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-nostdin",
            "-v", "error",
            "-i", video_path,
            "-vn",
            "-f", "s16le",
            "-acodec", "pcm_s16le",
            "-ac", str(CHANNELS),
            "-ar", str(SAMPLE_RATE),
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )
        with self._lock:
            self._active_proc = proc

        try:
            raw_bytes, _err = proc.communicate()
        finally:
            with self._lock:
                if self._active_proc is proc:
                    self._active_proc = None

        # Jika user sudah berpindah video sebelum decode selesai, abaikan hasilnya
        with self._lock:
            if gen_id != self._load_gen:
                return None

        if not raw_bytes:
            return None

        # Pastikan jumlah byte genap terhadap ukuran frame (2 channel * 2 byte = 4 byte)
        frame_bytes = CHANNELS * 2
        usable = (len(raw_bytes) // frame_bytes) * frame_bytes
        if usable <= 0:
            return None

        pcm = np.frombuffer(raw_bytes[:usable], dtype=np.int16).reshape(-1, CHANNELS).copy()
        return pcm

    def _ensure_stream_unlocked(self) -> None:
        if sd is None or self._stream is not None:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=1024,
                callback=self._audio_callback,
            )
            self._stream.start()
            self.last_error = None
        except Exception as exc:
            self._stream = None
            self.last_error = str(exc)

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        with self._lock:
            pcm = self._pcm
            if pcm is None or not self._playing or len(pcm) == 0:
                outdata.fill(0.0)
                return

            total = len(pcm)
            pos = self._pos
            gain = 0.0 if self._muted else (self._volume / 32768.0)

            written = 0
            while written < frames:
                if pos >= total:
                    if self.loop:
                        pos = 0
                    else:
                        outdata[written:] = 0.0
                        self._playing = False
                        break

                take = min(frames - written, total - pos)
                if gain > 0.0:
                    outdata[written : written + take] = pcm[pos : pos + take].astype(np.float32) * gain
                else:
                    outdata[written : written + take] = 0.0
                pos += take
                written += take

            self._pos = pos

    def load_sync(self, video_path: str, start_playing: bool = False) -> bool:
        """Muat trek audio video secara sinkron (cocok untuk mode Terminal)."""
        self.unload()
        if sd is None or not os.path.exists(video_path):
            return False

        with self._lock:
            self._load_gen += 1
            gen_id = self._load_gen

        pcm = self._decode_pcm(video_path, gen_id)
        with self._lock:
            if gen_id != self._load_gen:
                return False
            if pcm is None or len(pcm) == 0:
                self._pcm = None
                self.has_audio = False
                self.duration_sec = 0.0
                return False

            self._pcm = pcm
            self._pos = 0
            self.has_audio = True
            self.duration_sec = len(pcm) / float(SAMPLE_RATE)
            self._playing = start_playing
            self._ensure_stream_unlocked()
            return self._stream is not None

    def load_async(
        self,
        video_path: str,
        initial_time_getter: Optional[Callable[[], float]] = None,
        is_playing_getter: Optional[Callable[[], bool]] = None,
        on_ready: Optional[Callable[[bool], None]] = None,
    ) -> None:
        """Muat trek audio di background thread agar UI tidak pernah macet saat membuka video."""
        self.unload()
        if sd is None or not os.path.exists(video_path):
            if on_ready:
                on_ready(False)
            return

        with self._lock:
            self._load_gen += 1
            gen_id = self._load_gen

        def worker() -> None:
            pcm = self._decode_pcm(video_path, gen_id)
            ok = False
            with self._lock:
                if gen_id != self._load_gen:
                    return
                if pcm is not None and len(pcm) > 0:
                    self._pcm = pcm
                    self.has_audio = True
                    self.duration_sec = len(pcm) / float(SAMPLE_RATE)
                    start_t = initial_time_getter() if initial_time_getter else 0.0
                    self._pos = int(np.clip(start_t * SAMPLE_RATE, 0, max(0, len(pcm) - 1)))
                    self._playing = bool(is_playing_getter()) if is_playing_getter else True
                    self._ensure_stream_unlocked()
                    ok = self._stream is not None
                else:
                    self._pcm = None
                    self.has_audio = False
                    self.duration_sec = 0.0
            if on_ready:
                on_ready(ok)

        threading.Thread(target=worker, daemon=True).start()

    def play(self) -> None:
        with self._lock:
            if self._pcm is not None:
                self._ensure_stream_unlocked()
                self._playing = True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def seek(self, seconds: float) -> None:
        with self._lock:
            if self._pcm is not None and len(self._pcm) > 0:
                target = int(round(max(0.0, seconds) * SAMPLE_RATE))
                if self.loop:
                    target = target % len(self._pcm)
                else:
                    target = min(target, len(self._pcm) - 1)
                self._pos = target

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = float(np.clip(volume, 0.0, 1.0))

    def get_time_sec(self) -> Optional[float]:
        with self._lock:
            if self._pcm is None or not self.has_audio:
                return None
            return self._pos / float(SAMPLE_RATE)

    def unload(self) -> None:
        with self._lock:
            self._load_gen += 1
            self._playing = False
            self._pcm = None
            self._pos = 0
            self.has_audio = False
            self.duration_sec = 0.0
            proc = self._active_proc
            self._active_proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

    def close(self) -> None:
        self.unload()
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

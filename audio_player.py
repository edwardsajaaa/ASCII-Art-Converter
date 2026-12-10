"""
Pemutar audio streaming super hemat RAM (O(1) konstan ~350 KB, berapa pun durasi video!)
menggunakan FFmpeg pipe + circular ring buffer + sounddevice.
Mendukung Play/Pause, Seek presisi (-ss), Loop otomatis, Mute, dan Volume tanpa jeda.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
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
FRAME_BYTES = CHANNELS * 2  # int16 stereo = 4 bytes/frame
RING_FRAMES = SAMPLE_RATE * 2  # Ring buffer tetap 2 detik (~352 KB RAM total!)
READ_CHUNK_FRAMES = 4096  # ~93 ms per pembacaan pipe


class VideoAudioPlayer:
    """Pemutar audio video berbasis streaming ring-buffer dengan penggunaan RAM konstan <1 MB."""

    def __init__(self, loop: bool = True):
        self.loop = loop
        self._lock = threading.Lock()
        self._ring = np.zeros((RING_FRAMES, CHANNELS), dtype=np.int16)
        self._r_idx: int = 0
        self._w_idx: int = 0
        self._buffered: int = 0
        self._eof: bool = False

        self._video_path: Optional[str] = None
        self._played_frames: int = 0
        self._seek_base_sec: float = 0.0
        self._playing: bool = False
        self._muted: bool = False
        self._volume: float = 0.85

        self._stream = None
        self._gen_id: int = 0
        self._active_proc: Optional[subprocess.Popen] = None
        self._stop_feeder = threading.Event()
        self._feeder_thread: Optional[threading.Thread] = None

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

    def _stop_current_feeder(self, wait_join: bool = False) -> None:
        self._stop_feeder.set()
        with self._lock:
            proc = self._active_proc
            self._active_proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
        t = self._feeder_thread
        if wait_join and t is not None and t is not threading.current_thread() and t.is_alive():
            t.join(timeout=0.5)
        self._feeder_thread = None

    def _start_stream_from(
        self,
        video_path: str,
        start_sec: float,
        gen_id: int,
        on_first_probe: Optional[Callable[[bool], None]] = None,
    ) -> None:
        """Jalankan thread feeder FFmpeg yang mengisi ring-buffer 352 KB dengan backpressure."""
        self._stop_current_feeder()
        self._stop_feeder = threading.Event()
        stop_ev = self._stop_feeder

        with self._lock:
            if gen_id != self._gen_id:
                return
            self._r_idx = 0
            self._w_idx = 0
            self._buffered = 0
            self._eof = False
            self._seek_base_sec = max(0.0, start_sec)
            self._played_frames = 0

        def feeder() -> None:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            first_probed = False
            cur_start = max(0.0, start_sec)

            while not stop_ev.is_set():
                with self._lock:
                    if gen_id != self._gen_id:
                        return

                cmd = [
                    ffmpeg_exe,
                    "-nostdin",
                    "-v", "error",
                ]
                if cur_start > 0.01:
                    cmd += ["-ss", f"{cur_start:.3f}"]
                cmd += [
                    "-i", video_path,
                    "-vn",
                    "-f", "s16le",
                    "-acodec", "pcm_s16le",
                    "-ac", str(CHANNELS),
                    "-ar", str(SAMPLE_RATE),
                    "pipe:1",
                ]

                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        creationflags=CREATE_NO_WINDOW,
                    )
                except Exception as exc:
                    self.last_error = str(exc)
                    if not first_probed and on_first_probe:
                        on_first_probe(False)
                    return

                with self._lock:
                    if gen_id != self._gen_id or stop_ev.is_set():
                        try:
                            proc.terminate()
                        except Exception:
                            pass
                        return
                    self._active_proc = proc

                assert proc.stdout is not None
                chunk_bytes = READ_CHUNK_FRAMES * FRAME_BYTES
                leftover = b""
                got_any = False

                try:
                    while not stop_ev.is_set():
                        # Backpressure: tidur singkat jika buffer sudah terisi > 70% (~1.4 detik)
                        while not stop_ev.is_set():
                            with self._lock:
                                if gen_id != self._gen_id:
                                    return
                                free_space = RING_FRAMES - self._buffered
                            if free_space >= READ_CHUNK_FRAMES:
                                break
                            time.sleep(0.02)

                        if stop_ev.is_set():
                            break

                        raw = proc.stdout.read(chunk_bytes)
                        if not raw:
                            break

                        data = leftover + raw
                        usable = (len(data) // FRAME_BYTES) * FRAME_BYTES
                        leftover = data[usable:]
                        if usable == 0:
                            continue

                        samples = np.frombuffer(data[:usable], dtype=np.int16).reshape(-1, CHANNELS)
                        n_frames = len(samples)

                        if not got_any:
                            got_any = True
                            if not first_probed:
                                first_probed = True
                                with self._lock:
                                    self.has_audio = True
                                    self._ensure_stream_unlocked()
                                if on_first_probe:
                                    on_first_probe(True)

                        # Tulis ke ring buffer (tanpa alokasi array besar)
                        offset = 0
                        while offset < n_frames and not stop_ev.is_set():
                            with self._lock:
                                if gen_id != self._gen_id:
                                    return
                                free = RING_FRAMES - self._buffered
                                if free <= 0:
                                    pass
                                else:
                                    take = min(n_frames - offset, free)
                                    first_part = min(take, RING_FRAMES - self._w_idx)
                                    self._ring[self._w_idx : self._w_idx + first_part] = samples[
                                        offset : offset + first_part
                                    ]
                                    rem = take - first_part
                                    if rem > 0:
                                        self._ring[0:rem] = samples[offset + first_part : offset + take]
                                    self._w_idx = (self._w_idx + take) % RING_FRAMES
                                    self._buffered += take
                                    offset += take
                                    continue
                            time.sleep(0.015)
                finally:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                    with self._lock:
                        if self._active_proc is proc:
                            self._active_proc = None

                if not first_probed:
                    first_probed = True
                    with self._lock:
                        self.has_audio = False
                    if on_first_probe:
                        on_first_probe(False)
                    return

                if stop_ev.is_set():
                    return

                # Jika mencapai akhir trek: ulangi dari 0.0 jika loop=True, else tandai EOF
                if self.loop and got_any:
                    cur_start = 0.0
                    continue
                else:
                    with self._lock:
                        self._eof = True
                    return

        t = threading.Thread(target=feeder, daemon=True)
        self._feeder_thread = t
        t.start()

    def _audio_callback(self, outdata: np.ndarray, frames: int, _time_info, _status) -> None:
        with self._lock:
            if not self._playing or self._buffered == 0:
                outdata.fill(0.0)
                if self._eof and self._buffered == 0:
                    self._playing = False
                return

            avail = min(frames, self._buffered)
            gain = 0.0 if self._muted else (self._volume / 32768.0)

            first_part = min(avail, RING_FRAMES - self._r_idx)
            if gain > 0.0:
                outdata[0:first_part] = self._ring[self._r_idx : self._r_idx + first_part].astype(np.float32) * gain
                rem = avail - first_part
                if rem > 0:
                    outdata[first_part:avail] = self._ring[0:rem].astype(np.float32) * gain
            else:
                outdata[0:avail] = 0.0

            if avail < frames:
                outdata[avail:] = 0.0

            self._r_idx = (self._r_idx + avail) % RING_FRAMES
            self._buffered -= avail
            self._played_frames += avail

    def load_sync(self, video_path: str, start_playing: bool = False) -> bool:
        """Mulai streaming audio secara sinkron (tunggu probe chunk pertama ~40 ms)."""
        self.unload()
        if sd is None or not os.path.exists(video_path):
            return False

        ready_ev = threading.Event()
        result_box = [False]

        def on_probe(ok: bool) -> None:
            result_box[0] = ok
            ready_ev.set()

        with self._lock:
            self._gen_id += 1
            gen_id = self._gen_id
            self._video_path = video_path
            self._playing = start_playing

        self._start_stream_from(video_path, 0.0, gen_id, on_first_probe=on_probe)
        ready_ev.wait(timeout=3.0)
        return result_box[0] and self._stream is not None

    def load_async(
        self,
        video_path: str,
        initial_time_getter: Optional[Callable[[], float]] = None,
        is_playing_getter: Optional[Callable[[], bool]] = None,
        on_ready: Optional[Callable[[bool], None]] = None,
    ) -> None:
        """Mulai streaming audio di latar belakang (startup <50 ms, RAM konstan ~352 KB)."""
        self.unload()
        if sd is None or not os.path.exists(video_path):
            if on_ready:
                on_ready(False)
            return

        with self._lock:
            self._gen_id += 1
            gen_id = self._gen_id
            self._video_path = video_path
            self._playing = bool(is_playing_getter()) if is_playing_getter else True

        start_t = initial_time_getter() if initial_time_getter else 0.0
        self._start_stream_from(video_path, start_t, gen_id, on_first_probe=on_ready)

    def play(self) -> None:
        with self._lock:
            if self.has_audio:
                self._ensure_stream_unlocked()
                self._playing = True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def seek(self, seconds: float) -> None:
        with self._lock:
            vpath = self._video_path
            has_a = self.has_audio
            if not vpath or not has_a:
                return
            self._gen_id += 1
            gen_id = self._gen_id
        self._start_stream_from(vpath, max(0.0, seconds), gen_id)

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = float(np.clip(volume, 0.0, 1.0))

    def get_time_sec(self) -> Optional[float]:
        with self._lock:
            if not self.has_audio:
                return None
            return self._seek_base_sec + (self._played_frames / float(SAMPLE_RATE))

    def unload(self) -> None:
        with self._lock:
            self._gen_id += 1
            self._playing = False
            self._video_path = None
            self.has_audio = False
            self.duration_sec = 0.0
            self._r_idx = 0
            self._w_idx = 0
            self._buffered = 0
            self._played_frames = 0
        self._stop_current_feeder()

    def close(self) -> None:
        self.unload()
        self._stop_current_feeder(wait_join=True)
        with self._lock:
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

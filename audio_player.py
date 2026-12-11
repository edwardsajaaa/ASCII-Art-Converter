"""
Pemutar audio streaming anti-putus & hemat RAM (~1 MB konstan, berapa pun durasi video)
menggunakan FFmpeg pipe + pre-buffered float32 chunk queue + sounddevice (high latency buffer).
"""

from __future__ import annotations

from collections import deque
import os
import subprocess
import threading
import time
from typing import Callable, Deque, Optional, Tuple

import imageio_ffmpeg
import numpy as np

try:
    import sounddevice as sd
except Exception:
    sd = None

_POPEN_KWARGS = {"creationflags": 0x08000000} if os.name == "nt" else {}
SAMPLE_RATE = 44100
CHANNELS = 2
FRAME_BYTES = CHANNELS * 2
CHUNK_FRAMES = 4096       # ~93 ms per chunk
PREBUFFER_CHUNKS = 3      # Pre-buffer ~280 ms sebelum bunyi agar tidak pernah underrun
MAX_BUFFERED_CHUNKS = 32  # Maks ~3.0 detik di RAM (~1 MB tetap!)
ENV_RATE = 60             # Resolusi envelope Reaktif Audio (titik per detik)
_ENV_SR = 12000
_MIC_SR, _MIC_BLOCK = 22050, 512


class VideoAudioPlayer:
    """Pemutar audio streaming bebas putus (master clock) dengan RAM konstan ~1 MB."""

    def __init__(self, loop: bool = True):
        self.loop = loop
        self._lock = threading.Lock()
        self._chunks: Deque[np.ndarray] = deque()  # float32 (-1.0..1.0)
        self._chunk_offset = 0
        self._primed = False
        self._eof = False

        self._video_path: Optional[str] = None
        self._seek_base_sec = 0.0
        self._played_frames = 0
        self._playing = False
        self._muted = False
        self._volume = 0.85

        self._stream = None
        self._gen_id = 0
        self._proc: Optional[subprocess.Popen] = None
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.has_audio = False
        self.underruns = 0
        self.last_error: Optional[str] = None

    @property
    def is_muted(self) -> bool:
        return self._muted

    def _ensure_stream(self) -> None:
        if sd is None or self._stream is not None:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=2048,
                latency="high",
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            self.last_error = str(exc)

    def _stop_feeder(self, join: bool = False) -> None:
        self._stop_ev.set()
        with self._lock:
            proc, self._proc = self._proc, None
        if proc:
            try:
                proc.terminate()
            except Exception:
                pass
        if join and self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.5)
        self._thread = None

    def _start_stream(
        self, video_path: str, start_sec: float, gen_id: int,
        on_probe: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._stop_feeder()
        stop_ev = threading.Event()
        self._stop_ev = stop_ev

        with self._lock:
            if gen_id != self._gen_id:
                return
            self._chunks.clear()
            self._chunk_offset = 0
            self._primed = False
            self._eof = False
            self._seek_base_sec = max(0.0, start_sec)
            self._played_frames = 0

        def feeder() -> None:
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            probed = False
            cur_start = max(0.0, start_sec)

            while not stop_ev.is_set():
                with self._lock:
                    if gen_id != self._gen_id:
                        return

                cmd = [ffmpeg, "-nostdin", "-v", "error"]
                if cur_start > 0.01:
                    cmd += ["-ss", f"{cur_start:.3f}"]
                cmd += [
                    "-i", video_path, "-vn",
                    "-f", "s16le", "-acodec", "pcm_s16le",
                    "-ac", str(CHANNELS), "-ar", str(SAMPLE_RATE), "pipe:1",
                ]

                try:
                    proc = subprocess.Popen(
                        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                        **_POPEN_KWARGS,
                    )
                except Exception as exc:
                    self.last_error = str(exc)
                    if not probed and on_probe:
                        on_probe(False)
                    return

                with self._lock:
                    if gen_id != self._gen_id or stop_ev.is_set():
                        proc.terminate()
                        return
                    self._proc = proc

                got_any, leftover = False, b""
                assert proc.stdout is not None
                try:
                    while not stop_ev.is_set():
                        while not stop_ev.is_set():
                            with self._lock:
                                if gen_id != self._gen_id:
                                    return
                                full = len(self._chunks) >= MAX_BUFFERED_CHUNKS
                            if not full:
                                break
                            time.sleep(0.015)

                        raw = proc.stdout.read(CHUNK_FRAMES * FRAME_BYTES)
                        if not raw:
                            break
                        data = leftover + raw
                        usable = (len(data) // FRAME_BYTES) * FRAME_BYTES
                        leftover = data[usable:]
                        if not usable:
                            continue

                        # Konversi ke float32 di thread feeder agar callback audio 0 alokasi & bebas stutter
                        chunk = np.frombuffer(data[:usable], dtype=np.int16).reshape(-1, CHANNELS).astype(np.float32) * (1.0 / 32768.0)
                        fire_probe = False
                        with self._lock:
                            if gen_id != self._gen_id:
                                return
                            self._chunks.append(chunk)
                            if len(self._chunks) >= PREBUFFER_CHUNKS:
                                self._primed = True
                            if not probed:
                                probed = True
                                self.has_audio = True
                                self._ensure_stream()
                                fire_probe = True
                        if fire_probe and on_probe:
                            on_probe(True)
                        got_any = True
                finally:
                    try:
                        proc.stdout.close()
                        proc.terminate()
                        proc.wait(timeout=0.5)
                    except Exception:
                        pass
                    with self._lock:
                        if self._proc is proc:
                            self._proc = None

                if not probed:
                    probed = True
                    with self._lock:
                        self.has_audio = False
                    if on_probe:
                        on_probe(False)
                    return

                with self._lock:
                    # Jika video sangat pendek (<3 chunk), pastikan tetap langsung diputar
                    if self._chunks:
                        self._primed = True

                if self.loop and got_any and not stop_ev.is_set():
                    cur_start = 0.0
                    continue
                with self._lock:
                    self._eof = True
                return

        self._thread = threading.Thread(target=feeder, daemon=True)
        self._thread.start()

    def _callback(self, outdata: np.ndarray, frames: int, _ti, status) -> None:
        if status and getattr(status, "output_underflow", False):
            self.underruns += 1
        with self._lock:
            if not self._playing or not self._primed or not self._chunks:
                outdata.fill(0.0)
                if self._eof and not self._chunks:
                    self._playing = False
                return

            vol = 0.0 if self._muted else self._volume
            written = 0
            while written < frames and self._chunks:
                head = self._chunks[0]
                avail = len(head) - self._chunk_offset
                take = min(frames - written, avail)
                if vol > 0.0:
                    np.multiply(head[self._chunk_offset : self._chunk_offset + take], vol, out=outdata[written : written + take])
                else:
                    outdata[written : written + take] = 0.0
                self._chunk_offset += take
                written += take
                if self._chunk_offset >= len(head):
                    self._chunks.popleft()
                    self._chunk_offset = 0

            if written < frames:
                outdata[written:] = 0.0
            self._played_frames += written

    def load_sync(self, video_path: str, start_playing: bool = False) -> bool:
        ready = threading.Event()
        ok_box = [False]
        self.load_async(
            video_path,
            is_playing_getter=lambda: start_playing,
            on_ready=lambda ok: (ok_box.__setitem__(0, ok), ready.set()),
        )
        ready.wait(timeout=3.0)
        return ok_box[0] and self._stream is not None

    def load_async(
        self, video_path: str,
        initial_time_getter: Optional[Callable[[], float]] = None,
        is_playing_getter: Optional[Callable[[], bool]] = None,
        on_ready: Optional[Callable[[bool], None]] = None,
    ) -> None:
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
        self._start_stream(video_path, initial_time_getter() if initial_time_getter else 0.0, gen_id, on_probe=on_ready)

    def play(self) -> None:
        with self._lock:
            if self.has_audio:
                self._ensure_stream()
                self._playing = True

    def pause(self) -> None:
        with self._lock:
            self._playing = False

    def seek(self, seconds: float) -> None:
        with self._lock:
            if not self._video_path or not self.has_audio:
                return
            self._gen_id += 1
            vpath, gen_id = self._video_path, self._gen_id
        self._start_stream(vpath, max(0.0, seconds), gen_id)

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = float(np.clip(volume, 0.0, 1.0))

    def get_time_sec(self) -> Optional[float]:
        with self._lock:
            if not self.has_audio or not self._primed:
                return None
            return self._seek_base_sec + self._played_frames / float(SAMPLE_RATE)

    def unload(self) -> None:
        with self._lock:
            self._gen_id += 1
            self._playing = False
            self._primed = False
            self._video_path = None
            self.has_audio = False
            self._chunks.clear()
            self._chunk_offset = 0
            self._played_frames = 0
        self._stop_feeder()

    def close(self) -> None:
        self.unload()
        self._stop_feeder(join=True)
        with self._lock:
            stream, self._stream = self._stream, None
        if stream:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass


class _Reactor:
    """Ubah energi audio (0..1) menjadi denyut halus: deteksi beat, attack cepat, release lembut."""

    def __init__(self, rate_hz: float) -> None:
        k = 60.0 / max(1.0, rate_hz)
        self.alpha, self.decay = 1.0 - 0.95 ** k, 0.90 ** k
        self.slow = self.pulse = 0.0

    def push(self, e: float) -> float:
        self.slow += (e - self.slow) * self.alpha
        raw = min(1.0, 0.55 * e + 0.9 * max(0.0, (e - self.slow) * 3.0))
        self.pulse = max(raw, self.pulse * self.decay)
        return self.pulse


class AudioEnvelope:
    """Pra-analisis energi audio file (~0.5 MB/jam) agar preview, terminal & export bereaksi identik."""

    def __init__(self) -> None:
        self.ready = False
        self._pulse: Optional[np.ndarray] = None
        self._phase: Optional[np.ndarray] = None
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def load(self, path: str) -> bool:
        hop = _ENV_SR // ENV_RATE
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", path, "-vn",
            "-ac", "1", "-ar", str(_ENV_SR), "-f", "s16le", "pipe:1",
        ]
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **_POPEN_KWARGS)
        except Exception:
            return False
        assert proc.stdout is not None
        parts, tail, pend = [], b"", np.empty(0, np.float32)
        try:
            while not self._cancel.is_set():
                raw = proc.stdout.read(hop * 2 * 512)
                if not raw:
                    break
                data = tail + raw
                usable = len(data) // 2 * 2
                tail = data[usable:]
                x = np.concatenate([pend, np.frombuffer(data[:usable], np.int16).astype(np.float32) * (1.0 / 32768.0)])
                n = len(x) // hop
                if n:
                    parts.append(np.sqrt(np.mean(np.square(x[: n * hop].reshape(n, hop)), axis=1)))
                pend = x[n * hop :]
        finally:
            try:
                proc.stdout.close()
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                pass
        if self._cancel.is_set() or not parts:
            return False

        env = np.concatenate(parts)
        env = np.power(np.clip(env / max(0.01, float(np.percentile(env, 97))), 0.0, 1.0), 0.8)
        r = _Reactor(ENV_RATE)
        pulse = np.fromiter((r.push(float(e)) for e in env), dtype=np.float32, count=len(env))
        self._phase = np.cumsum((0.5 + 1.5 * pulse) / ENV_RATE).astype(np.float32)
        self._pulse = pulse
        self.ready = True
        return True

    def sample(self, t_sec: float) -> Tuple[float, float]:
        """Kembalikan (level denyut 0..1, fase gerak teks). Fase -1 berarti belum siap."""
        if not self.ready or self._pulse is None or self._phase is None:
            return 0.0, -1.0
        i, n = max(0, int(t_sec * ENV_RATE)), len(self._pulse)
        if i >= n:
            return 0.0, float(self._phase[-1]) + (t_sec - n / ENV_RATE) * 0.5
        return float(self._pulse[i]), float(self._phase[i])


class MicReactor:
    """Level mikrofon real-time (Webcam/Foto/Demo) dengan AGC otomatis & deteksi beat."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream = None
        self._reactor = _Reactor(_MIC_SR / _MIC_BLOCK)
        self._ref, self._pulse, self._phase = 0.02, 0.0, 0.0
        self.error: Optional[str] = None

    @property
    def is_active(self) -> bool:
        return self._stream is not None

    def start(self) -> bool:
        if self._stream is not None:
            return True
        if sd is None:
            self.error = "Pustaka sounddevice tidak tersedia."
            return False
        try:
            self._stream = sd.InputStream(samplerate=_MIC_SR, channels=1, dtype="float32", blocksize=_MIC_BLOCK, callback=self._callback)
            self._stream.start()
            return True
        except Exception as exc:
            self._stream, self.error = None, str(exc)
            return False

    def _callback(self, indata: np.ndarray, frames: int, _ti, _status) -> None:
        rms = float(np.sqrt(np.mean(np.square(indata))))
        with self._lock:
            self._ref = max(rms, self._ref * 0.998, 0.02)
            self._pulse = self._reactor.push((rms / self._ref) ** 0.8)
            self._phase += frames / _MIC_SR * (0.5 + 1.5 * self._pulse)

    def sample(self) -> Tuple[float, float]:
        with self._lock:
            return self._pulse, self._phase

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._pulse = 0.0

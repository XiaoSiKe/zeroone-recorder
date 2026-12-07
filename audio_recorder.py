from __future__ import annotations

import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

from config import FFMPEG_PATH, TARGET_SAMPLE_RATE

_VIRTUAL_KEYWORDS = ("uu远程", "todesk", "virtual", "立体声混音", "stereo mix", "声音映射器", "sound mapper")


def find_fallback_physical_device(exclude_index: Optional[int]) -> Optional[int]:
    """Find an alternative physical microphone index if the chosen wireless dongle is powered off."""
    for name, idx in list_input_devices():
        if idx is None or idx == exclude_index:
            continue
        low = name.lower()
        if any(k in low for k in _VIRTUAL_KEYWORDS):
            continue
        return idx
    return None


def ensure_windows_mic_unmuted(min_volume: float = 0.90) -> None:
    """Windows 专属的麦克风解除静音逻辑；macOS 无需此操作，保留为空实现以兼容调用方。"""
    return


def refresh_portaudio() -> None:
    """Re-initialize PortAudio when idle so newly connected/switched microphones after reboot are detected."""
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


def list_input_devices() -> list[tuple[str, Optional[int]]]:
    """Return a clean deduplicated list of (display_name, device_index)."""
    items: list[tuple[str, Optional[int]]] = [("系统默认麦克风", None)]
    try:
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()
    except Exception:
        return items

    # Prefer MME (widest Windows compatibility) or default host API to avoid duplicates.
    preferred_api = sd.default.hostapi
    for idx, api in enumerate(hostapis):
        if "MME" in str(api.get("name", "")):
            preferred_api = idx
            break

    seen_names: set[str] = set()
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) <= 0:
            continue
        if dev.get("hostapi") != preferred_api:
            continue
        name = str(dev.get("name", f"麦克风 #{idx}")).strip()
        lower_name = name.lower()
        if not name or name in seen_names:
            continue
        if "声音映射器" in name or "sound mapper" in lower_name:
            continue
        seen_names.add(name)
        items.append((name, idx))

    # Fallback if preferred host API listed nothing.
    if len(items) == 1:
        for idx, dev in enumerate(devices):
            if dev.get("max_input_channels", 0) <= 0:
                continue
            name = str(dev.get("name", f"麦克风 #{idx}")).strip()
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            items.append((name, idx))

    return items


def resolve_device_by_name(device_name: Optional[str]) -> Optional[int]:
    if not device_name:
        return None
    for name, idx in list_input_devices():
        if name == device_name:
            return idx
    return None


def _resample_to_16k(audio: np.ndarray, src_rate: int) -> np.ndarray:
    if src_rate == TARGET_SAMPLE_RATE or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    dst_len = max(1, int(round(audio.size * TARGET_SAMPLE_RATE / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class AudioRecorder:
    """Thread-safe microphone recorder that buffers 16 kHz mono float32 PCM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._chunks: list[np.ndarray] = []
        self._src_rate: int = TARGET_SAMPLE_RATE
        self._level: float = 0.0
        self._recording: bool = False
        self._started_at: float = 0.0
        self._total_samples: int = 0
        self._silence_samples: int = 0
        self._has_speech: bool = False
        self._max_peak: float = 0.0
        self._active_device: Optional[int] = None
        self._tried_fallback: bool = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def level(self) -> float:
        return self._level

    @property
    def elapsed_seconds(self) -> float:
        if not self._recording:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ANN001
        mono = indata[:, 0].astype(np.float32, copy=True) if indata.ndim > 1 else indata.astype(np.float32, copy=True)
        chunk_16k = _resample_to_16k(mono, self._src_rate)

        rms = float(np.sqrt(np.mean(chunk_16k * chunk_16k) + 1e-12))
        norm_level = min(1.0, (rms * 20.0) ** 0.78)

        with self._lock:
            self._chunks.append(chunk_16k)
            self._total_samples += chunk_16k.size
            if chunk_16k.size:
                blk_peak = float(np.max(np.abs(chunk_16k)))
                if blk_peak > self._max_peak:
                    self._max_peak = blk_peak
            self._level = 0.60 * self._level + 0.40 * norm_level
            if rms > 0.0035:
                self._has_speech = True
                self._silence_samples = 0
            else:
                self._silence_samples += chunk_16k.size

    def needs_dead_device_fallback(self) -> bool:
        """Return True if >0.8s has elapsed with pure digital zero/dither (<0.0001 peak)."""
        with self._lock:
            if not self._recording or self._tried_fallback:
                return False
            if self._total_samples < int(TARGET_SAMPLE_RATE * 0.8):
                return False
            return self._max_peak < 0.0001

    def start(self, device: Optional[int] = None, is_fallback: bool = False) -> None:
        self.stop()
        ensure_windows_mic_unmuted()
        with self._lock:
            self._chunks = []
            self._level = 0.0
            self._total_samples = 0
            self._silence_samples = 0
            self._has_speech = False
            self._max_peak = 0.0
            self._tried_fallback = is_fallback

        devices_to_try: list[Optional[int]] = [device]
        if device is not None:
            devices_to_try.append(None)

        last_err: Optional[Exception] = None
        for dev_candidate in devices_to_try:
            rates_to_try = [TARGET_SAMPLE_RATE]
            try:
                dev_info = sd.query_devices(dev_candidate, "input")
                default_sr = int(round(float(dev_info.get("default_samplerate", 48000))))
                if default_sr not in rates_to_try and default_sr >= 8000:
                    rates_to_try.append(default_sr)
            except Exception:
                refresh_portaudio()
                rates_to_try.append(48000)

            for rate in rates_to_try:
                try:
                    self._src_rate = rate
                    blocksize = max(256, int(rate * 0.05))  # 50 ms blocks for snappy meter
                    stream = sd.InputStream(
                        device=dev_candidate,
                        samplerate=rate,
                        channels=1,
                        dtype="float32",
                        blocksize=blocksize,
                        callback=self._callback,
                    )
                    stream.start()
                    self._stream = stream
                    self._active_device = dev_candidate
                    self._started_at = time.monotonic()
                    self._recording = True
                    return
                except Exception as exc:
                    last_err = exc

        raise RuntimeError(f"无法打开麦克风：{last_err}")

    def get_current_audio(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            return np.concatenate(self._chunks, axis=0)

    def clear_buffer(self) -> None:
        """Discard buffered audio without interrupting the active microphone stream."""
        with self._lock:
            self._chunks = []
            self._total_samples = 0
            self._silence_samples = 0
            self._has_speech = False

    def pop_segment_if_ready(
        self,
        min_speech_sec: float = 9.0,
        silence_sec: float = 0.9,
        max_segment_sec: float = 24.0,
    ) -> Optional[np.ndarray]:
        """Auto-commit long speech segments on natural pauses so SenseVoice stays fast and accurate."""
        with self._lock:
            dur = self._total_samples / TARGET_SAMPLE_RATE
            sil = self._silence_samples / TARGET_SAMPLE_RATE
            should_commit = (
                dur >= max_segment_sec
                or (self._has_speech and dur >= min_speech_sec and sil >= silence_sec)
            )
            if not should_commit or not self._chunks:
                return None
            audio = np.concatenate(self._chunks, axis=0)
            self._chunks = []
            self._total_samples = 0
            self._silence_samples = 0
            self._has_speech = False
            return audio

    def stop(self) -> np.ndarray:
        stream = self._stream
        self._stream = None
        self._recording = False
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._level = 0.0
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            audio = np.concatenate(self._chunks, axis=0)
            self._chunks = []
            self._total_samples = 0
            self._silence_samples = 0
            self._has_speech = False
            return audio


def _find_ffmpeg() -> Optional[str]:
    if FFMPEG_PATH.exists():
        return str(FFMPEG_PATH)
    return shutil.which("ffmpeg")


class FileAudioRecorder:
    """Independent microphone recorder streaming directly to compact M4A (AAC 32kbps) or WAV fallback."""

    def __init__(self) -> None:
        self._stream: Optional[sd.InputStream] = None
        self._queue: queue.Queue[Optional[bytes]] = queue.Queue()
        self._writer_thread: Optional[threading.Thread] = None
        self._recording: bool = False
        self._started_at: float = 0.0
        self._output_path: Optional[Path] = None

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def elapsed_seconds(self) -> float:
        if not self._recording:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    @property
    def output_path(self) -> Optional[Path]:
        return self._output_path

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ANN001
        if self._recording:
            self._queue.put(indata.tobytes())

    def _writer_loop_m4a(self, out_path: Path, samplerate: int, ffmpeg_exe: str) -> None:
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(samplerate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "32k",
            "-ar",
            "24000",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        try:
            assert proc.stdin is not None
            while True:
                chunk = self._queue.get()
                if chunk is None:
                    break
                try:
                    proc.stdin.write(chunk)
                except BrokenPipeError:
                    break
        finally:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=8.0)
            except Exception:
                proc.kill()

    def _writer_loop_wav(self, wav_path: Path, samplerate: int) -> None:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(samplerate)
            while True:
                chunk = self._queue.get()
                if chunk is None:
                    break
                wf.writeframes(chunk)

    @staticmethod
    def _build_output_path(output_dir: Path, ext: str) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        candidate = output_dir / f"{stamp}{ext}"
        idx = 1
        while candidate.exists():
            candidate = output_dir / f"{stamp}_{idx}{ext}"
            idx += 1
        return candidate

    def start(self, output_dir: Path, device: Optional[int] = None) -> Path:
        self.stop()
        ensure_windows_mic_unmuted()

        rates_to_try: list[int] = []
        try:
            dev_info = sd.query_devices(device, "input")
            default_sr = int(round(float(dev_info.get("default_samplerate", 44100))))
            if default_sr >= 8000:
                rates_to_try.append(default_sr)
        except Exception:
            pass
        for sr in (48000, 44100, 16000):
            if sr not in rates_to_try:
                rates_to_try.append(sr)

        ffmpeg_exe = _find_ffmpeg()
        ext = ".m4a" if ffmpeg_exe else ".wav"
        out_path = self._build_output_path(output_dir, ext)
        self._queue = queue.Queue()
        self._output_path = out_path

        last_err: Optional[Exception] = None
        for rate in rates_to_try:
            if ffmpeg_exe:
                writer = threading.Thread(
                    target=self._writer_loop_m4a,
                    args=(out_path, rate, ffmpeg_exe),
                    daemon=True,
                )
            else:
                writer = threading.Thread(
                    target=self._writer_loop_wav,
                    args=(out_path, rate),
                    daemon=True,
                )
            try:
                writer.start()
                self._recording = True
                stream = sd.InputStream(
                    device=device,
                    samplerate=rate,
                    channels=1,
                    dtype="int16",
                    blocksize=max(512, int(rate * 0.05)),
                    callback=self._callback,
                )
                stream.start()
                self._stream = stream
                self._writer_thread = writer
                self._started_at = time.monotonic()
                return out_path
            except Exception as exc:
                self._recording = False
                self._queue.put(None)
                writer.join(timeout=2.0)
                self._writer_thread = None
                try:
                    if out_path.exists():
                        out_path.unlink()
                except Exception:
                    pass
                last_err = exc

        self._output_path = None
        raise RuntimeError(f"无法开启录音：{last_err}")

    def stop(self) -> Optional[Path]:
        if not self._recording and self._stream is None:
            return None
        self._recording = False
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        self._queue.put(None)
        writer = self._writer_thread
        self._writer_thread = None
        if writer is not None:
            writer.join(timeout=8.0)
        saved = self._output_path
        self._output_path = None
        return saved

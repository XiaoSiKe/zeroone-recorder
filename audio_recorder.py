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
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from config import FFMPEG_PATH, TARGET_SAMPLE_RATE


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
        return audio.astype(np.float32, copy=True)
    # The common 48 kHz path only needs three samples per output sample.
    if src_rate == 3 * TARGET_SAMPLE_RATE and not audio.size % 3:
        return audio.reshape(-1, 3).mean(axis=1, dtype=np.float32)
    dst_len = max(1, int(round(audio.size * TARGET_SAMPLE_RATE / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


class Microphone:
    """Use one Core Audio stream for both consumers. Only the GUI thread subscribes."""

    def __init__(self) -> None:
        self._stream: Optional[sd.InputStream] = None
        self._sinks: tuple[Callable, ...] = ()
        self._rate = TARGET_SAMPLE_RATE
        self._last_input = 0.0
        self._last_signal = 0.0
        self._level = 0.0

    @property
    def active(self) -> bool:
        return self._stream is not None

    @property
    def level(self) -> float:
        return self._level

    @property
    def warning(self) -> str:
        now = time.monotonic()
        if now - self._last_input > 2:
            return "麦克风已中断，请检查设备后重试"
        if now - self._last_signal > 2:
            return "无输入，请检查麦克风或静音设置"
        return ""

    def _callback(self, data, frames, time_info, status) -> None:
        if not frames:
            return
        mono = data[:, 0]
        self._last_input = time.monotonic()
        if np.max(np.abs(mono)) >= 0.0001:
            self._last_signal = self._last_input
        rms = float(np.sqrt(np.mean(mono * mono)))
        self._level = 0.6 * self._level + 0.4 * min(1.0, (rms * 20) ** 0.78)
        for sink in self._sinks:
            sink(mono, self._rate)

    def subscribe(self, sink: Callable, device: Optional[int]) -> int:
        if self.active:
            self._sinks += (sink,)
            return self._rate

        try:
            info = sd.query_devices(device, "input")
            rate = int(round(info["default_samplerate"]))
            index = info["index"]
        except Exception as exc:
            raise RuntimeError(f"找不到麦克风，请重新选择：{exc}") from exc

        # Start at the native rate. Converting in Python avoids changing the device clock.
        last_error = None
        for rate in dict.fromkeys((rate, 48000, 44100, TARGET_SAMPLE_RATE)):
            stream = None
            try:
                self._rate = rate
                self._level = 0.0
                self._last_input = self._last_signal = time.monotonic()
                stream = sd.InputStream(device=index, samplerate=rate, channels=1,
                                        dtype="float32", blocksize=int(rate * 0.05),
                                        callback=self._callback)
                stream.start()
            except Exception as exc:
                last_error = exc
                if stream is not None:
                    stream.close()
                continue
            self._stream = stream
            self._sinks = (sink,)
            return rate
        raise RuntimeError(f"无法打开麦克风：{last_error}")

    def unsubscribe(self, sink: Callable) -> None:
        self._sinks = tuple(item for item in self._sinks if item != sink)
        if not self._sinks and self._stream is not None:
            stream, self._stream = self._stream, None
            # Disconnecting a device can make both operations fail. Always
            # let the callers drain their buffered samples and finalize files.
            for release in (stream.stop, stream.close):
                try:
                    release()
                except sd.PortAudioError:
                    pass


class AudioRecorder:
    """Thread-safe microphone recorder that buffers 16 kHz mono float32 PCM."""

    def __init__(self, mic: Optional[Microphone] = None) -> None:
        self.mic = mic or Microphone()
        self._lock = threading.Lock()
        self._recording = False
        self._started_at = 0.0
        self._has_signal = False
        self.clear_buffer()

    @property
    def has_signal(self) -> bool:
        return self._has_signal

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def level(self) -> float:
        return self.mic.level

    @property
    def elapsed_seconds(self) -> float:
        if not self._recording:
            return 0.0
        return max(0.0, time.monotonic() - self._started_at)

    def _receive(self, mono: np.ndarray, rate: int) -> None:
        chunk = _resample_to_16k(mono, rate)
        rms = float(np.sqrt(np.mean(chunk * chunk)))
        with self._lock:
            if not self._recording:
                return
            self._chunks.append(chunk)
            self._total_samples += chunk.size
            if rms >= 0.0001:
                self._has_signal = True
            if rms > 0.0035:
                self._has_speech = True
                self._silence_samples = 0
            else:
                self._silence_samples += chunk.size

    def start(self, device: Optional[int] = None) -> None:
        self.stop()
        self._has_signal = False
        self.mic.subscribe(self._receive, device)
        self._started_at = time.monotonic()
        self._recording = True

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
        if self._recording:
            self._recording = False
            self.mic.unsubscribe(self._receive)
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            audio = np.concatenate(self._chunks, axis=0)
            self._chunks = []
            self._total_samples = 0
            self._silence_samples = 0
            self._has_speech = False
            return audio


def _find_ffmpeg() -> Optional[str]:
    if FFMPEG_PATH.is_file() and shutil.which(str(FFMPEG_PATH)):
        return str(FFMPEG_PATH)
    exe = shutil.which("ffmpeg")
    if not exe and sys.platform == "darwin":
        # Finder launches with a minimal PATH.
        for directory in ("/opt/homebrew/bin", "/usr/local/bin", Path.home() / ".local/bin"):
            exe = shutil.which("ffmpeg", path=str(directory))
            if exe:
                break
    return exe


class FileAudioRecorder:
    """Independent microphone recorder streaming directly to compact M4A (AAC 32kbps) or WAV fallback."""

    def __init__(self, mic: Optional[Microphone] = None) -> None:
        self.mic = mic or Microphone()
        self.error = ""
        self.has_signal = False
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

    def _receive(self, mono: np.ndarray, rate: int) -> None:
        if not self._recording or self.error:
            return
        if np.max(np.abs(mono)) >= 0.0001:
            self.has_signal = True
        pcm = np.clip(mono * 32768, -32768, 32767).astype("<i2")
        try:
            self._queue.put_nowait(pcm.tobytes())
        except queue.Full:
            self.error = "磁盘写入过慢，录音可能不完整"

    def _chunks(self):
        while True:
            try:
                chunk = self._queue.get(timeout=0.5)
            except queue.Empty:
                if self.error:
                    break
                continue
            if chunk is None:
                break
            yield chunk

    def _write(self, path: Path, rate: int, encoder: Optional[str]) -> None:
        try:
            if encoder:
                self._writer_loop_m4a(path, rate, encoder)
            else:
                self._writer_loop_wav(path, rate)
        except Exception as exc:
            self.error = f"录音写入失败：{exc}"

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
            with proc.stdin:
                for chunk in self._chunks():
                    proc.stdin.write(chunk)
        finally:
            try:
                code = proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        if code:
            raise RuntimeError(f"音频编码失败（ffmpeg {code}）")

    def _writer_loop_wav(self, wav_path: Path, samplerate: int) -> None:
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(samplerate)
            for chunk in self._chunks():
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
        if self._recording or (self._writer_thread and self._writer_thread.is_alive()):
            raise RuntimeError("上一份录音仍在保存中")
        encoder = _find_ffmpeg()
        path = self._build_output_path(output_dir, ".m4a" if encoder else ".wav")
        self._queue = queue.Queue(maxsize=400)
        self.has_signal = False
        self.error = ""
        rate = self.mic.subscribe(self._receive, device)
        try:
            self._writer_thread = threading.Thread(
                target=self._write, args=(path, rate, encoder), daemon=True
            )
            self._writer_thread.start()
        except Exception:
            self.mic.unsubscribe(self._receive)
            raise
        self._output_path = path
        self._started_at = time.monotonic()
        self._recording = True
        return path

    def stop(self) -> Optional[Path]:
        if not self._recording:
            return None
        self._recording = False
        self.mic.unsubscribe(self._receive)
        writer = self._writer_thread
        if writer and writer.is_alive():
            try:
                self._queue.put(None, timeout=1)
            except queue.Full:
                self.error = "录音写入超时，请检查磁盘"
            writer.join(timeout=9)
            if writer.is_alive():
                self.error = "录音保存超时，请检查文件"
        saved, self._output_path = self._output_path, None
        if not self.error and (not saved or not saved.is_file() or not saved.stat().st_size):
            self.error = "录音文件未写入，请检查磁盘空间"
        return saved

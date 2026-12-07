from __future__ import annotations

import os
import re
import tarfile
import threading
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import sherpa_onnx

from config import DEFAULT_MODEL_DIR, MODELS_DIR, TARGET_SAMPLE_RATE

_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")
MODEL_ARCHIVE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
)
# HuggingFace 镜像（国内网络环境下 github.com 不可达时的回退源）
HF_MIRROR_BASE = (
    "https://hf-mirror.com/csukuangfj/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09/resolve/main"
)
HF_MIRROR_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2025-09-09"
HF_MIRROR_FILES = ("model.int8.onnx", "tokens.txt")


def _download_file(url: str, dest: Path, timeout: int = 600) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out_f:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out_f.write(chunk)


def _download_from_hf_mirror() -> None:
    model_dir = MODELS_DIR / HF_MIRROR_DIR_NAME
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename in HF_MIRROR_FILES:
        dest = model_dir / filename
        if dest.exists() and dest.stat().st_size > 0:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            _download_file(f"{HF_MIRROR_BASE}/{filename}", tmp)
            tmp.replace(dest)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass


def _scan_model_files(model_dir: Path = DEFAULT_MODEL_DIR) -> Optional[tuple[Path, Path]]:
    candidates = [model_dir]
    if MODELS_DIR.exists():
        candidates.extend(sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()))

    for folder in candidates:
        if not folder.exists():
            continue
        tokens = folder / "tokens.txt"
        int8_model = folder / "model.int8.onnx"
        fp32_model = folder / "model.onnx"
        if tokens.exists() and int8_model.exists():
            return int8_model, tokens
        if tokens.exists() and fp32_model.exists():
            return fp32_model, tokens
    return None


def ensure_model_downloaded(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    found = _scan_model_files(model_dir)
    if found is not None:
        return found

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = MODELS_DIR / "sensevoice-int8.tar.bz2"
    try:
        try:
            _download_file(MODEL_ARCHIVE_URL, archive_path, timeout=120)
        except Exception:
            # github.com 不可达（如国内网络），改用 HuggingFace 镜像逐文件下载
            _download_from_hf_mirror()
            found = _scan_model_files(model_dir)
            if found is not None:
                return found
            raise
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=MODELS_DIR)
    finally:
        if archive_path.exists():
            try:
                archive_path.unlink()
            except Exception:
                pass

    found = _scan_model_files(model_dir)
    if found is not None:
        return found
    raise FileNotFoundError(
        f"未找到 SenseVoice 模型文件，请确认模型已解压至：{model_dir}"
    )


def find_model_files(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[Path, Path]:
    return ensure_model_downloaded(model_dir)


class SenseVoiceEngine:
    """Offline Chinese ASR engine powered by SenseVoice-Small via sherpa-onnx."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        self._model_dir = model_dir
        self._recognizer: Optional[sherpa_onnx.OfflineRecognizer] = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        model_path, tokens_path = find_model_files(self._model_dir)
        threads = max(2, min(4, os.cpu_count() or 4))
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            language="zh",
            use_itn=True,
            num_threads=threads,
            provider="cpu",
            debug=False,
        )
        self._recognizer = recognizer

    def transcribe(self, audio: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> str:
        if self._recognizer is None:
            raise RuntimeError("语音识别模型尚未加载完成")
        if audio.size < int(sample_rate * 0.18):
            return ""

        samples = np.ascontiguousarray(audio, dtype=np.float32)
        # Remove DC offset so peak/RMS reflect actual acoustic signal
        samples = samples - float(np.mean(samples))
        peak = float(np.max(np.abs(samples)))
        if peak < 0.0008:
            return ""

        # Automatic gain normalization for quiet laptop/headset microphones
        if peak < 0.35:
            gain = min(25.0, 0.45 / peak)
            samples = np.ascontiguousarray(np.clip(samples * gain, -1.0, 1.0), dtype=np.float32)

        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            raw_text = str(stream.result.text)

        cleaned = _SPECIAL_TAG_RE.sub("", raw_text).strip()
        return cleaned

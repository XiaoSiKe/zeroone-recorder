from __future__ import annotations

import json
from pathlib import Path
from typing import Any

APP_NAME = "零一录音"
APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
BIN_DIR = APP_DIR / "bin"
FFMPEG_PATH = BIN_DIR / "ffmpeg"
RECORDINGS_DIR = APP_DIR / "录音"
DEFAULT_MODEL_DIR = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
CONFIG_PATH = APP_DIR / "config.json"

TARGET_SAMPLE_RATE = 16000


def load_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def save_config(cfg: dict[str, Any]) -> None:
    try:
        CONFIG_PATH.write_text(
            json.dumps(cfg, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass

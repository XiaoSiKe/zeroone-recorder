#!/bin/bash
# 零一录音 · macOS 一键安装脚本
# 自动完成：创建虚拟环境 → 安装依赖 → 下载离线语音模型 → 生成「零一录音.app」
set -eu
cd "$(dirname "$0")"
command -v clang >/dev/null || { echo "请先运行 xcode-select --install"; exit 1; }

valid_python() {
  [ -x "$1" ] && "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null
}

PY=".venv/bin/python"
if ! valid_python "$PY"; then
  candidate="${PYTHON_BIN:-$(command -v python3 || true)}"
  if ! valid_python "$candidate" && command -v uv >/dev/null; then
    candidate="$(uv python find 3.12 --managed-python 2>/dev/null || true)"
  fi
  if ! valid_python "$candidate"; then
    echo "请安装 Python 3.10+（建议 3.12），或通过 PYTHON_BIN 指定解释器。"
    exit 1
  fi
  if [ -d .venv ]; then
    mv .venv ".venv.backup-$(date +%Y%m%d%H%M%S)"
  fi
  "$candidate" -m venv .venv
fi

echo "==> 检查依赖、Python 动态库和本地模型 ..."
"$PY" -m pip install -r requirements.txt
"$PY" - <<'PYTHON'
import sysconfig
from pathlib import Path
from asr_engine import ensure_model_downloaded
from AVFoundation import AVCaptureDevice
import sounddevice, PySide6, AppKit

lib = Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")
if not lib.is_file():
    raise SystemExit(f"未找到 Python 动态库 {lib}，请使用带动态库的 Python 3.12")
link = Path(".venv/lib/libpython-launcher.dylib")
link.unlink(missing_ok=True)
link.symlink_to(lib.resolve())
ensure_model_downloaded()
PYTHON

echo "==> 生成「零一录音.app」..."
PROJECT_DIR="$(pwd)"
APP_DIR="$PROJECT_DIR/零一录音.app/Contents"
mkdir -p "$APP_DIR/MacOS" "$APP_DIR/Resources"

cat > "$APP_DIR/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>零一录音</string>
    <key>CFBundleDisplayName</key>
    <string>零一录音</string>
    <key>CFBundleIdentifier</key>
    <string>com.zeroone.recorder</string>
    <key>CFBundleVersion</key>
    <string>1.1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>1.1.0</string>
    <key>CFBundleExecutable</key>
    <string>launcher</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSMicrophoneUsageDescription</key>
    <string>需要访问麦克风，用于本地离线语音转文字。</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

clang -Wall -O2 -DPROJECT_DIR="\"$PROJECT_DIR\"" -o "$APP_DIR/MacOS/launcher" "$PROJECT_DIR/launcher.c"
codesign --force --sign - "$PROJECT_DIR/零一录音.app"
codesign --verify --strict "$PROJECT_DIR/零一录音.app"
"$APP_DIR/MacOS/launcher" --check-install

echo ""
echo "✅ 安装完成！"
echo "   双击项目目录里的「零一录音.app」即可使用。"
echo "   首次录音时系统会请求「麦克风」权限，请允许。"
echo "   （本应用为菜单栏工具，不显示 Dock 图标；菜单栏右侧可找到它的图标。）"

#!/bin/bash
# 零一录音 · macOS 一键安装脚本
# 自动完成：创建虚拟环境 → 安装依赖 → 下载离线语音模型 → 生成「零一录音.app」
set -e
cd "$(dirname "$0")"

echo "==> 检查 Python 3 ..."
PYTHON_BIN="$(command -v python3 || true)"
if [ -z "$PYTHON_BIN" ]; then
  echo "未找到 python3。请先安装 Command Line Tools（xcode-select --install）或 python.org 的 Python 3.10+。"
  exit 1
fi

VENV_DIR=".venv"
if [ ! -d "$VENV_DIR" ]; then
  echo "==> 创建虚拟环境 ..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
echo "==> 安装依赖 ..."
"$PY" -m pip install --upgrade pip -q
"$PY" -m pip install -r requirements.txt

echo "==> 检查 SenseVoice 离线语音模型 ..."
if ! ls models/*/model*.onnx >/dev/null 2>&1; then
  echo "==> 首次使用需下载模型（约 230MB，请耐心等待）..."
  "$PY" -c "from asr_engine import ensure_model_downloaded; ensure_model_downloaded(); print('模型就绪')"
fi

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
    <string>1.0</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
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

# 新版 macOS Gatekeeper 要求 .app 的可执行文件为原生二进制，优先编译 launcher.c
if command -v clang >/dev/null 2>&1; then
  clang -O2 -DPROJECT_DIR="\"$PROJECT_DIR\"" -o "$APP_DIR/MacOS/launcher" "$PROJECT_DIR/launcher.c"
else
  echo "⚠️ 未找到 clang，回退为脚本启动器（部分新版系统可能无法直接双击打开）"
  cat > "$APP_DIR/MacOS/launcher" <<EOF
#!/bin/bash
cd "$PROJECT_DIR"
exec "$PROJECT_DIR/$VENV_DIR/bin/python" "$PROJECT_DIR/main.py"
EOF
fi
chmod +x "$APP_DIR/MacOS/launcher"

echo ""
echo "✅ 安装完成！"
echo "   双击项目目录里的「零一录音.app」即可使用。"
echo "   首次启动时系统会请求「麦克风」权限，请允许。"
echo "   （本应用为菜单栏工具，不显示 Dock 图标；菜单栏右侧可找到它的图标。）"

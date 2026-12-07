#!/bin/bash
# 语音转文字悬浮窗 · 快速启动（优先使用已生成的 .app）
cd "$(dirname "$0")"

if [ -d "零一录音.app" ]; then
  open "./零一录音.app"
elif [ -x ".venv/bin/python" ]; then
  exec .venv/bin/python main.py
else
  echo "尚未安装，请先运行：bash setup_mac.sh"
  read -r -p "按回车退出..."
fi

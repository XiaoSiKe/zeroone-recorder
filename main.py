from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback
from typing import Optional

from config import APP_DIR

# Prevent silent crashes under pythonw.exe where stdout/stderr are None
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _install_exception_guard() -> None:
    log_path = APP_DIR / "app_error.log"

    def _log_exc(exc_type, exc_value, exc_tb) -> None:  # noqa: ANN001
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            msg = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(f"[{stamp}]\n{msg}\n")
        except Exception:
            pass

    sys.excepthook = _log_exc
    if hasattr(threading, "excepthook"):
        threading.excepthook = lambda args: _log_exc(args.exc_type, args.exc_value, args.exc_traceback)

import numpy as np
from PySide6.QtCore import QObject, QPoint, QThread, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMenu, QSystemTrayIcon

from asr_engine import SenseVoiceEngine
from audio_recorder import (
    AudioRecorder,
    FileAudioRecorder,
    ensure_windows_mic_unmuted,
    find_fallback_physical_device,
    list_input_devices,
    refresh_portaudio,
    resolve_device_by_name,
)
from config import APP_NAME, RECORDINGS_DIR, load_config, save_config
from ui_widgets import (
    ExpandedPanelWidget,
    FloatingOrbWidget,
    clamp_window_to_desktop,
    create_app_icon,
)

SINGLE_INSTANCE_KEY = "zeroone_recorder_stt_v1"


def _macos_activate_early() -> None:
    """macOS 26 上，菜单栏应用若在激活前创建窗口，窗口永远不会被排入屏幕。
    必须在 QApplication 创建后、任何窗口 show 之前激活应用。"""
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApp

        NSApp().setActivationPolicy_(1)  # Accessory：不占用 Dock
        NSApp().activateIgnoringOtherApps_(True)
    except Exception:
        pass


def _macos_show_window_fix(activate: bool = False) -> None:
    """macOS 菜单栏应用（LSUIElement）的窗口有时不会被窗口服务器排入屏幕：
    用原生 API 让窗口跨 Space 显示并强制置前；activate=True 时顺带激活一次应用。"""
    if sys.platform != "darwin":
        return
    try:
        from AppKit import NSApp, NSWindowCollectionBehaviorCanJoinAllSpaces

        ns_app = NSApp()
        ns_app.setActivationPolicy_(1)  # Accessory：不占用 Dock
        if activate:
            ns_app.activateIgnoringOtherApps_(True)
        for w in ns_app.windows():
            w.setHidesOnDeactivate_(False)  # 失焦不隐藏
            w.setCollectionBehavior_(
                w.collectionBehavior() | NSWindowCollectionBehaviorCanJoinAllSpaces
            )
            if w.isVisible():
                w.setLevel_(3)  # NSFloatingWindowLevel：悬浮层级
                w.orderFrontRegardless()
    except Exception:
        pass


def join_transcript(base: str, extra: str) -> str:
    base_clean = base.strip()
    extra_clean = extra.strip()
    if not base_clean:
        return extra_clean
    if not extra_clean:
        return base_clean
    # Avoid unnecessary space between Chinese characters; keep space for ASCII endings
    if base_clean[-1].isascii() and base_clean[-1].isalnum() and extra_clean[0].isascii():
        return f"{base_clean} {extra_clean}"
    return f"{base_clean}{extra_clean}"


class ModelLoaderThread(QThread):
    loaded = Signal()
    failed = Signal(str)

    def __init__(self, engine: SenseVoiceEngine) -> None:
        super().__init__()
        self._engine = engine

    def run(self) -> None:
        try:
            self._engine.load()
            self.loaded.emit()
        except Exception as exc:
            self.failed.emit(f"模型加载失败：{exc}")


class TranscribeThread(QThread):
    finished_text = Signal(str, bool, int)  # (text, is_final, generation)
    failed = Signal(str, bool, int)

    def __init__(
        self,
        engine: SenseVoiceEngine,
        audio: np.ndarray,
        is_final: bool,
        generation: int,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._audio = audio
        self._is_final = is_final
        self._generation = generation

    def run(self) -> None:
        try:
            text = self._engine.transcribe(self._audio)
            self.finished_text.emit(text, self._is_final, self._generation)
        except Exception as exc:
            self.failed.emit(str(exc), self._is_final, self._generation)


class FloatingVoiceApp(QObject):
    def __init__(self, app: QApplication) -> None:
        super().__init__()
        self._app = app
        self._cfg = load_config()
        self._engine = SenseVoiceEngine()
        self._recorder = AudioRecorder()
        self._file_recorder = FileAudioRecorder()
        self._file_recording_enabled: bool = bool(self._cfg.get("file_recording_enabled", True))
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)

        self._committed_text: str = ""
        self._preview_busy = False
        self._quitting = False
        self._edit_gen: int = 0
        self._last_user_edit_at: float = 0.0
        self._active_workers: list[QThread] = []
        self._segment_lock = threading.Lock()

        self._icon = create_app_icon(64)
        self._app.setWindowIcon(self._icon)

        self._orb = FloatingOrbWidget()
        self._panel = ExpandedPanelWidget()

        self._connect_signals()
        self._setup_tray()
        self._setup_timers()
        self._apply_file_recording_enabled(self._file_recording_enabled, save=False)
        self._refresh_devices()
        self._restore_orb_position()

        self._orb.show()
        # 延迟执行：等待 Qt 创建出原生 NSWindow 后再修正窗口状态
        QTimer.singleShot(300, lambda: _macos_show_window_fix(activate=True))
        self._start_model_load()

    def _connect_signals(self) -> None:
        self._orb.clicked.connect(self.expand_panel)
        self._orb.position_changed.connect(self._on_orb_moved)
        self._orb.reset_position_requested.connect(self.reset_orb_position)
        self._orb.file_recording_enabled_toggled.connect(self._on_file_recording_enabled_toggled)
        self._orb.open_recordings_folder_requested.connect(self.open_recordings_folder)
        self._orb.quit_requested.connect(self.quit_app)

        self._panel.collapse_requested.connect(self.collapse_to_orb)
        self._panel.toggle_recording_requested.connect(self.toggle_recording)
        self._panel.toggle_file_recording_requested.connect(self.toggle_file_recording)
        self._panel.open_recordings_folder_requested.connect(self.open_recordings_folder)
        self._panel.file_recording_enabled_toggled.connect(self._on_file_recording_enabled_toggled)
        self._panel.copy_requested.connect(self.copy_transcript)
        self._panel.clear_requested.connect(self.clear_transcript)
        self._panel.mic_selected.connect(self._on_mic_selected)
        self._panel.panel_moved.connect(self._on_panel_moved)
        self._panel.user_edited.connect(self._on_user_edited)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(self._icon, self)
        self._tray.setToolTip(f"{APP_NAME}（左键切换窗口）")

        menu = QMenu()
        act_expand = QAction("展开语音窗", menu)
        act_expand.triggered.connect(self.expand_panel)
        menu.addAction(act_expand)

        act_orb = QAction("收起为悬浮图标", menu)
        act_orb.triggered.connect(self.collapse_to_orb)
        menu.addAction(act_orb)

        self._tray_rec_toggle = QAction("启用录音功能", menu)
        self._tray_rec_toggle.setCheckable(True)
        self._tray_rec_toggle.setChecked(self._file_recording_enabled)
        self._tray_rec_toggle.triggered.connect(
            lambda _checked=False: self._on_file_recording_enabled_toggled(self._tray_rec_toggle.isChecked())
        )
        menu.addAction(self._tray_rec_toggle)

        act_open_dir = QAction("打开录音文件夹", menu)
        act_open_dir.triggered.connect(self.open_recordings_folder)
        menu.addAction(act_open_dir)

        act_reset = QAction("重置悬浮图标位置", menu)
        act_reset.triggered.connect(self.reset_orb_position)
        menu.addAction(act_reset)

        menu.addSeparator()

        act_quit = QAction("退出", menu)
        act_quit.triggered.connect(self.quit_app)
        menu.addAction(act_quit)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _setup_timers(self) -> None:
        # Smooth UI meter & timer tick while STT recording
        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(50)
        self._meter_timer.timeout.connect(self._tick_meter)

        # Periodic live Chinese transcription preview while speaking
        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(1200)
        self._preview_timer.timeout.connect(self._tick_live_preview)

        # Independent timer for audio-file recording pill
        self._file_rec_timer = QTimer(self)
        self._file_rec_timer.setInterval(200)
        self._file_rec_timer.timeout.connect(self._tick_file_recorder)

        # Keep-visible guard: never vanish on Win+D, display change, or accidental close
        self._keep_alive_timer = QTimer(self)
        self._keep_alive_timer.setInterval(2500)
        self._keep_alive_timer.timeout.connect(self._ensure_visible)
        self._keep_alive_timer.start()

    def _ensure_visible(self) -> None:
        if self._quitting:
            return
        _macos_show_window_fix()
        if not self._orb.isVisible() and not self._panel.isVisible():
            self._orb.show()
            self._orb.raise_()
        elif self._orb.isVisible() and self._orb.isMinimized():
            self._orb.showNormal()
            self._orb.raise_()
        elif self._panel.isVisible():
            if self._panel.isMinimized() or self._panel.isMaximized():
                self._panel.showNormal()
                self._panel.raise_()
            screen = QApplication.screenAt(self._panel.frameGeometry().center()) or QApplication.primaryScreen()
            if screen is not None:
                target_size = self._panel.compute_target_size(screen.geometry())
                if self._panel.size() != target_size:
                    self._panel.setFixedSize(target_size)
                if not self._panel._dragging:
                    clamped = clamp_window_to_desktop(self._panel.pos(), self._panel.size())
                    if clamped != self._panel.pos():
                        self._panel.move(clamped)

    def _refresh_devices(self) -> None:
        ensure_windows_mic_unmuted()
        if not self._recorder.is_recording and not self._file_recorder.is_recording:
            refresh_portaudio()
        devices = list_input_devices()
        saved_name = self._cfg.get("device_name")
        if saved_name and resolve_device_by_name(saved_name) is None:
            saved_name = None
        self._panel.set_devices(devices, saved_name)

    def _default_orb_pos(self) -> QPoint:
        screen = QApplication.primaryScreen()
        if screen is None:
            return QPoint(1200, 700)
        avail = screen.availableGeometry()
        x = avail.right() - self._orb.width() - 32
        y = avail.bottom() - self._orb.height() - 88
        return QPoint(x, y)

    def _restore_orb_position(self) -> None:
        x = self._cfg.get("orb_x")
        y = self._cfg.get("orb_y")
        if isinstance(x, int) and isinstance(y, int):
            pos = clamp_window_to_desktop(QPoint(x, y), self._orb.size())
        else:
            pos = self._default_orb_pos()
        self._orb.move(pos)

    def reset_orb_position(self) -> None:
        pos = self._default_orb_pos()
        self._orb.move(pos)
        self._on_orb_moved(pos.x(), pos.y())
        if self._panel.isVisible():
            self.collapse_to_orb()
        self._orb.show()
        self._orb.raise_()

    def _on_orb_moved(self, x: int, y: int) -> None:
        self._cfg["orb_x"] = x
        self._cfg["orb_y"] = y
        save_config(self._cfg)

    def _on_panel_moved(self, x: int, y: int) -> None:
        # Keep the orb anchored near the panel's top-right corner when the panel is dragged
        orb_pos = QPoint(
            x + self._panel.width() - self._orb.width() - 6,
            y + 6,
        )
        clamped = clamp_window_to_desktop(orb_pos, self._orb.size())
        self._orb.move(clamped)
        self._on_orb_moved(clamped.x(), clamped.y())

    def _start_model_load(self) -> None:
        self._panel.set_model_ready(False)
        worker = ModelLoaderThread(self._engine)
        worker.loaded.connect(self._on_model_loaded)
        worker.failed.connect(self._on_model_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _on_model_loaded(self) -> None:
        self._panel.set_model_ready(True)

    def _on_model_failed(self, msg: str) -> None:
        self._panel.set_model_ready(False, error=msg)

    def _cleanup_worker(self, worker: QThread) -> None:
        if worker in self._active_workers:
            self._active_workers.remove(worker)
        worker.deleteLater()

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            if self._panel.isVisible():
                self.collapse_to_orb()
            else:
                self.expand_panel()

    def bring_to_front(self) -> None:
        if self._panel.isVisible():
            self._panel.raise_()
            self._panel.activateWindow()
        else:
            self.expand_panel()

    def expand_panel(self) -> None:
        self._refresh_devices()

        orb_center = self._orb.frameGeometry().center()
        screen = QApplication.screenAt(orb_center) or QApplication.primaryScreen()
        screen_geo = screen.geometry() if screen else self._orb.geometry()
        target_size = self._panel.compute_target_size(screen_geo)
        self._panel.setFixedSize(target_size)

        # Pop open anchored intelligently relative to the orb's quadrant on screen
        avail = screen.availableGeometry() if screen else screen_geo
        if orb_center.x() > avail.center().x():
            px = self._orb.frameGeometry().right() - target_size.width() + 8
        else:
            px = self._orb.frameGeometry().left() - 8

        if orb_center.y() > avail.center().y():
            py = self._orb.frameGeometry().bottom() - target_size.height() + 8
        else:
            py = self._orb.frameGeometry().top() - 8

        panel_pos = clamp_window_to_desktop(QPoint(px, py), target_size)
        self._panel.move(panel_pos)

        self._orb.hide()
        self._panel.showNormal()
        self._panel.raise_()
        self._panel.activateWindow()
        _macos_show_window_fix()

    def collapse_to_orb(self) -> None:
        if self._recorder.is_recording:
            self.stop_recording()
        self._panel.hide()
        self._orb.show()
        self._orb.raise_()
        _macos_show_window_fix()

    def _on_mic_selected(self, device_name: Optional[str]) -> None:
        self._cfg["device_name"] = device_name
        save_config(self._cfg)
        self._refresh_devices()
        if self._recorder.is_recording:
            # Restart stream seamlessly on the newly chosen microphone
            self.stop_recording()

    def _sync_orb_recording_indicator(self) -> None:
        self._orb.set_recording(
            self._recorder.is_recording or self._file_recorder.is_recording
        )

    def _apply_file_recording_enabled(self, enabled: bool, save: bool = True) -> None:
        self._file_recording_enabled = bool(enabled)
        if not self._file_recording_enabled and self._file_recorder.is_recording:
            self.stop_file_recording()
        self._panel.set_file_recording_enabled(self._file_recording_enabled)
        self._orb.set_file_recording_enabled(self._file_recording_enabled)
        self._tray_rec_toggle.setChecked(self._file_recording_enabled)
        if save:
            self._cfg["file_recording_enabled"] = self._file_recording_enabled
            save_config(self._cfg)

    def _on_file_recording_enabled_toggled(self, enabled: bool) -> None:
        self._apply_file_recording_enabled(enabled, save=True)

    def open_recordings_folder(self) -> None:
        RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", str(RECORDINGS_DIR)])
            elif sys.platform == "win32":
                os.startfile(str(RECORDINGS_DIR))  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", str(RECORDINGS_DIR)])
        except Exception as exc:
            self._panel.show_error(f"无法打开录音文件夹：{exc}")

    def toggle_file_recording(self) -> None:
        if not self._file_recording_enabled:
            return
        if self._file_recorder.is_recording:
            self.stop_file_recording()
        else:
            self.start_file_recording()

    def start_file_recording(self) -> None:
        device_idx = resolve_device_by_name(self._cfg.get("device_name"))
        try:
            self._file_recorder.start(output_dir=RECORDINGS_DIR, device=device_idx)
        except Exception as exc:
            self._panel.show_error(str(exc))
            return

        self._panel.set_file_recording_state(True, elapsed_sec=0.0)
        self._sync_orb_recording_indicator()
        self._file_rec_timer.start()

    def stop_file_recording(self) -> None:
        self._file_rec_timer.stop()
        saved_path = self._file_recorder.stop()
        self._panel.set_file_recording_state(False, elapsed_sec=0.0)
        self._sync_orb_recording_indicator()
        if saved_path is not None and saved_path.exists():
            self._panel.show_temp_notice(f"录音已保存：{saved_path.name}")

    def _tick_file_recorder(self) -> None:
        if not self._file_recorder.is_recording:
            self._file_rec_timer.stop()
            return
        self._panel.set_file_recording_state(
            True,
            elapsed_sec=self._file_recorder.elapsed_seconds,
        )

    def toggle_recording(self) -> None:
        if self._recorder.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self) -> None:
        if not self._engine.is_loaded:
            self._panel.show_error("语音模型还在加载中，请稍候…")
            return

        # Keep whatever text is currently in the editor as the committed prefix
        self._committed_text = self._panel.get_transcript().strip()

        device_idx = resolve_device_by_name(self._cfg.get("device_name"))
        try:
            self._recorder.start(device=device_idx)
        except Exception as exc:
            self._panel.show_error(str(exc))
            return

        self._sync_orb_recording_indicator()
        self._panel.set_recording_state(True, elapsed_sec=0.0, level=0.0)
        self._meter_timer.start()
        self._preview_timer.start()

    def stop_recording(self) -> None:
        self._meter_timer.stop()
        self._preview_timer.stop()
        audio = self._recorder.stop()
        self._sync_orb_recording_indicator()
        self._panel.set_recording_state(False)

        if audio.size < 16000 * 0.18:
            self._panel.set_transcribing(False)
            return

        self._panel.set_transcribing(True)
        gen = self._edit_gen
        worker = TranscribeThread(self._engine, audio, is_final=True, generation=gen)
        worker.finished_text.connect(self._on_transcribed)
        worker.failed.connect(self._on_transcribe_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _on_user_edited(self, new_text: str) -> None:
        """Respect manual edits/deletions immediately, even while recording."""
        self._committed_text = new_text
        self._edit_gen += 1
        self._last_user_edit_at = time.monotonic()
        if self._recorder.is_recording:
            # Drop already-captured audio so deleted words never reappear
            self._recorder.clear_buffer()

    def _tick_meter(self) -> None:
        if not self._recorder.is_recording:
            self._meter_timer.stop()
            return
        if self._recorder.needs_dead_device_fallback():
            alt_idx = find_fallback_physical_device(self._recorder._active_device)
            if alt_idx is not None:
                try:
                    self._recorder.start(device=alt_idx, is_fallback=True)
                except Exception:
                    pass
        self._panel.set_recording_state(
            True,
            elapsed_sec=self._recorder.elapsed_seconds,
            level=self._recorder.level,
        )

    def _tick_live_preview(self) -> None:
        if not self._recorder.is_recording or not self._engine.is_loaded or self._preview_busy:
            return
        # Never interrupt the user while they are selecting or actively deleting/editing text
        if self._panel.has_active_selection() or (time.monotonic() - self._last_user_edit_at) < 0.8:
            return

        gen = self._edit_gen

        # Auto-commit long speech segments on natural pause to keep latency low
        committed_chunk = self._recorder.pop_segment_if_ready()
        if committed_chunk is not None:
            self._preview_busy = True
            worker = TranscribeThread(self._engine, committed_chunk, is_final=False, generation=gen)
            worker.finished_text.connect(self._on_segment_committed)
            worker.failed.connect(self._on_preview_failed)
            worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
            self._active_workers.append(worker)
            worker.start()
            return

        audio = self._recorder.get_current_audio()
        if audio.size < int(16000 * 0.45):
            return

        self._preview_busy = True
        worker = TranscribeThread(self._engine, audio, is_final=False, generation=gen)
        worker.finished_text.connect(self._on_transcribed)
        worker.failed.connect(self._on_preview_failed)
        worker.finished.connect(lambda w=worker: self._cleanup_worker(w))
        self._active_workers.append(worker)
        worker.start()

    def _on_segment_committed(self, text: str, _is_final: bool, generation: int) -> None:
        self._preview_busy = False
        if generation != self._edit_gen:
            return
        if text:
            self._committed_text = join_transcript(self._committed_text, text)
            if not self._panel.has_active_selection():
                self._panel.set_transcript(self._committed_text)

    def _on_transcribed(self, text: str, is_final: bool, generation: int) -> None:
        if not is_final:
            self._preview_busy = False
            if (
                not self._recorder.is_recording
                or generation != self._edit_gen
                or self._panel.has_active_selection()
                or (time.monotonic() - self._last_user_edit_at) < 0.8
            ):
                return
            if text:
                self._panel.set_transcript(join_transcript(self._committed_text, text))
            return

        if generation == self._edit_gen and text:
            self._committed_text = join_transcript(self._committed_text, text)
            self._panel.set_transcript(self._committed_text)
        self._panel.set_transcribing(False)

    def _on_preview_failed(self, _err: str, _is_final: bool, _generation: int) -> None:
        self._preview_busy = False

    def _on_transcribe_failed(self, err: str, _is_final: bool, _generation: int) -> None:
        self._panel.set_transcribing(False)
        self._panel.show_error(f"识别失败：{err}")

    def copy_transcript(self) -> None:
        text = self._panel.get_transcript().strip()
        if not text:
            self._panel.show_error("当前没有可复制的文字")
            return
        clipboard = QApplication.clipboard()
        clipboard.setText(text)
        self._panel.flash_copied()

    def clear_transcript(self) -> None:
        self._committed_text = ""
        self._edit_gen += 1
        self._last_user_edit_at = time.monotonic()
        if self._recorder.is_recording:
            self._recorder.clear_buffer()
        self._panel.set_transcript("")

    def quit_app(self) -> None:
        self._quitting = True
        self._keep_alive_timer.stop()
        self._meter_timer.stop()
        self._preview_timer.stop()
        self._file_rec_timer.stop()
        if self._recorder.is_recording:
            self._recorder.stop()
        if self._file_recorder.is_recording:
            self._file_recorder.stop()
        self._orb.allow_close()
        self._panel.allow_close()
        self._orb.close()
        self._panel.close()
        self._tray.hide()
        # 兜底：若 1.5 秒内事件循环未能正常退出（如后台线程阻塞），强制结束进程
        QTimer.singleShot(1500, lambda: os._exit(0))
        self._app.quit()


def main() -> int:
    _install_exception_guard()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(False)
    _macos_activate_early()

    # Single-instance check: wake the existing instance only after it ACKs.
    # 旧实例若已卡死/无响应（其窗口不可见），等待 1.2s 无 ACK 后由本实例接管，
    # 避免「双击应用永远没反应」的僵死状态。
    probe = QLocalSocket()
    probe.connectToServer(SINGLE_INSTANCE_KEY)
    if probe.waitForConnected(300):
        probe.write(b"RAISE")
        probe.flush()
        if probe.waitForReadyRead(1200):
            probe.readAll()
            probe.disconnectFromServer()
            return 0
        probe.abort()

    QLocalServer.removeServer(SINGLE_INSTANCE_KEY)
    server = QLocalServer()
    server.listen(SINGLE_INSTANCE_KEY)

    controller = FloatingVoiceApp(app)

    def _on_new_instance() -> None:
        sock = server.nextPendingConnection()
        if sock is not None:
            sock.readyRead.connect(lambda: sock.readAll())
            # 先回 ACK，再唤起窗口：让新实例确认旧实例存活后才退出
            sock.write(b"OK")
            sock.flush()
            sock.waitForBytesWritten(500)
            sock.disconnectFromServer()
        controller.bring_to_front()

    server.newConnection.connect(_on_new_instance)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

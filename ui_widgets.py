from __future__ import annotations

import math
import sys
from typing import Optional

from PySide6.QtCore import (
    QByteArray,
    QEasingCurve,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    QVariantAnimation,
    Signal,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtGui import (
    QAction,
    QDesktopServices,
    QBrush,
    QColor,
    QCursor,
    QFont,
    QIcon,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


# 麦克风图标 SVG（按参考图逐像素逆向测绘，viewBox 27x33）
# 占位符 {color} 会被替换为目标颜色，用于黑/白两种状态
_MIC_SVG_TEMPLATE = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 27 33">'
    '<g fill="{color}" stroke="none">'
    '<path d="M 12 0 L 19 0 L 15 4 C 16.8 4.3 18.8 5.3 19 6.8 L 19 16.5 '
    "C 19 19.8 16.3 22.2 13 22.2 C 9.7 22.2 7 19.8 7 16.5 L 7 4.5 Q 7 0 12 0 Z\"/>"
    '<rect x="12" y="28" width="3" height="3"/>'
    '<rect x="6" y="31" width="14" height="2" rx="1"/>'
    "</g>"
    '<path d="M 1.5 15.5 A 11.5 11.5 0 0 0 24.5 15.5" fill="none" '
    'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
    "</svg>"
)

_mic_renderers: dict[str, QSvgRenderer] = {}


def _get_mic_renderer(color_hex: str) -> QSvgRenderer:
    renderer = _mic_renderers.get(color_hex)
    if renderer is None:
        svg = _MIC_SVG_TEMPLATE.replace("{color}", color_hex)
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        _mic_renderers[color_hex] = renderer
    return renderer


def paint_mic_glyph(painter: QPainter, center: QPointF, scale: float, color: QColor) -> None:
    """Render the vector (SVG) microphone glyph centered at `center`. Always crisp at any DPI."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    glyph_h = 20.4 * scale
    glyph_w = glyph_h * 27.0 / 33.0
    rect = QRectF(
        center.x() - glyph_w / 2.0,
        center.y() - 9.8 * scale,
        glyph_w,
        glyph_h,
    )
    _get_mic_renderer(color.name()).render(painter, rect)
    painter.restore()


def create_app_icon(size: int = 64) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    rect = QRectF(3, 3, size - 6, size - 6)
    radius = rect.width() * 0.26
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#111111"))
    painter.drawRoundedRect(rect, radius, radius)

    paint_mic_glyph(painter, rect.center(), scale=size / 42.0, color=QColor("#FFFFFF"))
    painter.end()
    return QIcon(pixmap)


def create_mic_button_icon(color: str = "#525252", size: int = 20) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    paint_mic_glyph(painter, QPointF(size / 2.0, size / 2.0), scale=size / 27.0, color=QColor(color))
    painter.end()
    return QIcon(pixmap)


def create_stop_button_icon(color: str = "#FFFFFF", size: int = 16) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    inset = size * 0.22
    painter.drawRoundedRect(QRectF(inset, inset, size - inset * 2, size - inset * 2), 2.5, 2.5)
    painter.end()
    return QIcon(pixmap)


def _floating_window_flags() -> Qt.WindowType:
    """macOS 上 Qt.Tool 工具窗口在应用未激活时会被系统隐藏（LSUIElement 应用几乎永不激活），
    因此 macOS 使用普通 Window 标志 + 置顶 + 无边框，保证悬浮窗始终可见。"""
    flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
    if sys.platform == "darwin":
        return flags | Qt.WindowType.Window
    return flags | Qt.WindowType.Tool


def _menu_style(font_size: float = 12.5) -> str:
    """Monochrome (black & white) minimalist context-menu stylesheet."""
    return f"""
    QMenu {{
        background-color: #FFFFFF;
        color: #111111;
        border: 1px solid #E4E4E7;
        border-radius: 10px;
        padding: 5px;
        font-family: "PingFang SC", "Helvetica Neue", sans-serif;
        font-size: {font_size}px;
    }}
    QMenu::item {{
        padding: 6px 16px;
        border-radius: 6px;
    }}
    QMenu::item:selected {{
        background-color: #111111;
        color: #FFFFFF;
    }}
    QMenu::separator {{
        height: 1px;
        background: #E4E4E7;
        margin: 5px 8px;
    }}
    """


def clamp_window_to_desktop(pos: QPoint, size: QSize) -> QPoint:
    """Keep a floating window inside the closest monitor's available geometry."""
    center = QPoint(pos.x() + size.width() // 2, pos.y() + size.height() // 2)
    screen = QApplication.screenAt(center) or QApplication.primaryScreen()
    if screen is None:
        return pos
    avail = screen.availableGeometry()
    x = max(avail.left(), min(pos.x(), avail.right() - size.width() + 1))
    y = max(avail.top(), min(pos.y(), avail.bottom() - size.height() + 1))
    return QPoint(x, y)


class ElidedLabel(QLabel):
    """Single-line label that elides overflow with '…' instead of widening its parent window."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None, shrink_only: bool = False) -> None:
        super().__init__(parent)
        self._full_text = text or ""
        h_policy = QSizePolicy.Policy.Maximum if shrink_only else QSizePolicy.Policy.Ignored
        self.setSizePolicy(h_policy, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self._sync_tooltip()

    def text(self) -> str:
        return self._full_text

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text or ""
        self._sync_tooltip()
        self.updateGeometry()
        self.update()

    def _single_line_text(self) -> str:
        return " ".join(self._full_text.splitlines()).strip()

    def _sync_tooltip(self) -> None:
        display = self._single_line_text()
        if not display:
            self.setToolTip("")
            return
        avail = self.contentsRect().width()
        if (avail > 0 and self.fontMetrics().horizontalAdvance(display) > avail) or "\n" in self._full_text:
            self.setToolTip(self._full_text)
        else:
            self.setToolTip("")

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, max(16, self.fontMetrics().height() + 2))

    def sizeHint(self) -> QSize:  # noqa: N802
        fm = self.fontMetrics()
        display = self._single_line_text()
        return QSize(fm.horizontalAdvance(display) + 2, max(18, fm.height() + 2))

    def resizeEvent(self, event) -> None:  # noqa: ANN001, N802
        super().resizeEvent(event)
        self._sync_tooltip()

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        rect = self.contentsRect()
        if rect.width() <= 0 or rect.height() <= 0:
            return
        elided = self.fontMetrics().elidedText(
            self._single_line_text(),
            Qt.TextElideMode.ElideRight,
            rect.width(),
        )
        self.style().drawItemText(
            painter,
            rect,
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine),
            self.palette(),
            self.isEnabled(),
            elided,
            self.foregroundRole(),
        )


class VoiceLevelBar(QWidget):
    """Compact live 7-bar audio level indicator shown while listening."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(46, 18)
        self._level = 0.0
        self._phase = 0.0
        self._active = False

    def set_state(self, active: bool, level: float) -> None:
        self._active = active
        self._level = max(0.0, min(1.0, level))
        if active:
            self._phase += 0.35
        self.update()

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._active:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)

        bar_count = 7
        bar_w = 3.2
        gap = 3.2
        total_w = bar_count * bar_w + (bar_count - 1) * gap
        start_x = (self.width() - total_w) / 2.0
        mid_y = self.height() / 2.0

        weights = [0.45, 0.72, 0.92, 1.0, 0.92, 0.72, 0.45]
        for i in range(bar_count):
            wave = 0.5 + 0.5 * math.sin(self._phase + i * 0.85)
            energy = max(0.18, min(1.0, self._level * 1.15 * weights[i] + 0.16 * wave))
            h = max(3.5, energy * (self.height() - 2.0))
            x = start_x + i * (bar_w + gap)
            rect = QRectF(x, mid_y - h / 2.0, bar_w, h)
            painter.setBrush(QColor("#111111"))
            painter.drawRoundedRect(rect, bar_w / 2.0, bar_w / 2.0)


class FloatingOrbWidget(QWidget):
    """Collapsed floating circular microphone icon — draggable anywhere, click to expand."""

    clicked = Signal()
    position_changed = Signal(int, int)
    reset_position_requested = Signal()
    file_recording_enabled_toggled = Signal(bool)
    open_recordings_folder_requested = Signal()
    quit_requested = Signal()

    ORB_DIAMETER = 54
    CANVAS_SIZE = 74

    def __init__(self) -> None:
        super().__init__(None, _floating_window_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        # macOS: 防止工具窗口在应用失去焦点时被系统隐藏
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)
        self.setFixedSize(self.CANVAS_SIZE, self.CANVAS_SIZE)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip("零一录音 · 点击展开 · 按住拖动位置")

        self._hovered = False
        self._pressed = False
        self._recording = False
        self._file_recording_enabled = True
        self._dragging = False
        self._allow_close = False
        self._press_global = QPoint()
        self._drag_offset = QPoint()
        self._pulse = 0.0

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(45)
        self._pulse_timer.timeout.connect(self._tick_pulse)

    def set_recording(self, recording: bool) -> None:
        self._recording = recording
        if recording:
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse = 0.0
        self.update()

    def _tick_pulse(self) -> None:
        self._pulse = (self._pulse + 0.06) % 1.0
        self.update()

    def enterEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self._dragging = False
            self._press_global = event.globalPosition().toPoint()
            self._drag_offset = self._press_global - self.frameGeometry().topLeft()
            self.update()
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._pressed and (event.buttons() & Qt.MouseButton.LeftButton):
            cur = event.globalPosition().toPoint()
            if not self._dragging and (cur - self._press_global).manhattanLength() >= 6:
                self._dragging = True
                self.setCursor(QCursor(Qt.CursorShape.ClosedHandCursor))
            if self._dragging:
                target = clamp_window_to_desktop(cur - self._drag_offset, self.size())
                self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            was_dragging = self._dragging
            self._pressed = False
            self._dragging = False
            self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            self.update()
            if was_dragging:
                self.position_changed.emit(self.x(), self.y())
            else:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def set_file_recording_enabled(self, enabled: bool) -> None:
        self._file_recording_enabled = enabled

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_menu_style(13))
        act_open = QAction("展开语音窗", menu)
        act_open.triggered.connect(self.clicked.emit)
        menu.addAction(act_open)

        act_rec_toggle = QAction("启用录音功能", menu)
        act_rec_toggle.setCheckable(True)
        act_rec_toggle.setChecked(self._file_recording_enabled)
        act_rec_toggle.triggered.connect(
            lambda _checked=False, a=act_rec_toggle: self.file_recording_enabled_toggled.emit(a.isChecked())
        )
        menu.addAction(act_rec_toggle)

        act_open_dir = QAction("打开录音文件夹", menu)
        act_open_dir.triggered.connect(self.open_recordings_folder_requested.emit)
        menu.addAction(act_open_dir)

        act_reset = QAction("重置到右下角", menu)
        act_reset.triggered.connect(self.reset_position_requested.emit)
        menu.addAction(act_reset)

        menu.addSeparator()

        act_quit = QAction("退出程序", menu)
        act_quit.triggered.connect(self.quit_requested.emit)
        menu.addAction(act_quit)

        menu.exec(global_pos)

    def allow_close(self) -> None:
        self._allow_close = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._allow_close:
            event.ignore()
            self.show()
            return
        super().closeEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0
        r = self.ORB_DIAMETER / 2.0

        # Rounded-square tile geometry
        tile = self.ORB_DIAMETER
        radius = tile * 0.26

        # Recording pulse ring (monochrome, rounded-square outline)
        if self._recording:
            pulse_r = r + 2.0 + self._pulse * 8.0
            alpha = int(150 * (1.0 - self._pulse))
            painter.setPen(QPen(QColor(17, 17, 17, alpha), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            pulse_rect = QRectF(cx - pulse_r, cy - pulse_r, pulse_r * 2.0, pulse_r * 2.0)
            painter.drawRoundedRect(pulse_rect, radius + self._pulse * 6.0, radius + self._pulse * 6.0)

        # Main rounded-square orb — ink black tile; inverted to white while recording
        orb_rect = QRectF(cx - r, cy - r, tile, tile)
        if self._recording:
            bg = QColor("#FFFFFF")
            glyph_color = QColor("#111111")
            border = QPen(QColor("#111111"), 1.6)
        elif self._pressed:
            bg = QColor("#000000")
            glyph_color = QColor("#FFFFFF")
            border = QPen(QColor(255, 255, 255, 130), 1.3)
        elif self._hovered:
            bg = QColor("#2A2A2A")
            glyph_color = QColor("#FFFFFF")
            border = QPen(QColor(255, 255, 255, 150), 1.3)
        else:
            bg = QColor("#111111")
            glyph_color = QColor("#FFFFFF")
            border = QPen(QColor(255, 255, 255, 170), 1.5)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(orb_rect, radius, radius)

        # Crisp rim
        painter.setPen(border)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(orb_rect.adjusted(0.8, 0.8, -0.8, -0.8), radius - 0.8, radius - 0.8)

        # Vector microphone icon
        paint_mic_glyph(painter, QPointF(cx, cy), scale=1.18, color=glyph_color)


class RecordPillButton(QPushButton):
    """28x28 record icon button that expands leftward to ~2x width with an independent timer while recording."""

    open_folder_requested = Signal()
    disable_feature_requested = Signal()

    IDLE_WIDTH = 28
    ACTIVE_WIDTH = 64
    ACTIVE_WIDTH_LONG = 76
    BTN_HEIGHT = 28

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._recording = False
        self._hovered = False
        self._pressed = False
        self._elapsed_sec = 0.0
        self._blink_phase = 0.0

        self.setFixedSize(self.IDLE_WIDTH, self.BTN_HEIGHT)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setToolTip("开始录音（右键可打开录音文件夹或关闭此功能）")

        self._width_anim = QVariantAnimation(self)
        self._width_anim.setDuration(180)
        self._width_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._width_anim.valueChanged.connect(self._on_anim_width)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(60)
        self._pulse_timer.timeout.connect(self._tick_blink)

    def _on_anim_width(self, value) -> None:  # noqa: ANN001
        self.setFixedWidth(int(round(float(value))))
        self.update()

    def _tick_blink(self) -> None:
        self._blink_phase = (self._blink_phase + 0.14) % (2.0 * math.pi)
        self.update()

    def _animate_to_width(self, target_w: int) -> None:
        if self.width() == target_w and self._width_anim.state() != QVariantAnimation.State.Running:
            return
        self._width_anim.stop()
        self._width_anim.setStartValue(float(self.width()))
        self._width_anim.setEndValue(float(target_w))
        self._width_anim.start()

    def set_recording_state(self, recording: bool, elapsed_sec: float = 0.0) -> None:
        prev = self._recording
        self._recording = recording
        self._elapsed_sec = max(0.0, elapsed_sec)

        if recording:
            target_w = self.ACTIVE_WIDTH_LONG if int(self._elapsed_sec) >= 3600 else self.ACTIVE_WIDTH
            if not prev or (
                self._width_anim.state() != QVariantAnimation.State.Running and self.width() != target_w
            ):
                self._animate_to_width(target_w)
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
            self.setToolTip("正在录音 · 点击停止并保存")
        else:
            self._pulse_timer.stop()
            self._blink_phase = 0.0
            if prev or self.width() != self.IDLE_WIDTH:
                self._animate_to_width(self.IDLE_WIDTH)
            self.setToolTip("开始录音（右键可打开录音文件夹或关闭此功能）")
        self.update()

    def enterEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: ANN001, N802
        self._hovered = False
        self._pressed = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        self._pressed = False
        self.update()
        super().mouseReleaseEvent(event)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_menu_style())
        act_open = QAction("打开录音文件夹", menu)
        act_open.triggered.connect(self.open_folder_requested.emit)
        menu.addAction(act_open)

        act_hide = QAction("关闭录音功能", menu)
        act_hide.triggered.connect(self.disable_feature_requested.emit)
        menu.addAction(act_hide)

        menu.exec(global_pos)

    def _format_timer(self) -> str:
        total = int(self._elapsed_sec)
        hours = total // 3600
        mins = (total % 3600) // 60
        secs = total % 60
        if hours > 0:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(0.6, 0.6, self.width() - 1.2, self.height() - 1.2)
        if self._recording:
            if self._pressed:
                bg = QColor("#000000")
            elif self._hovered:
                bg = QColor("#2A2A2A")
            else:
                bg = QColor("#111111")
            border = QColor("#111111")
        else:
            if self._pressed:
                bg = QColor("#E4E4E7")
            elif self._hovered:
                bg = QColor("#F4F4F5")
            else:
                bg = QColor("#FFFFFF")
            border = QColor("#D4D4D8")

        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.0))
        painter.drawRoundedRect(rect, 8.0, 8.0)

        cy = self.height() / 2.0
        if not self._recording or self.width() < 42:
            # Compact 28x28 record icon: subtle outer ring + crisp ink center dot
            cx = self.width() / 2.0
            ring_color = QColor("#111111") if self._hovered else QColor("#525252")
            painter.setPen(QPen(ring_color, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), 6.2, 6.2)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#111111"))
            painter.drawEllipse(QPointF(cx, cy), 3.1, 3.1)
        else:
            # Expanded pill: breathing white dot on left + independent timer
            pulse_alpha = int(165 + 90 * (0.5 + 0.5 * math.sin(self._blink_phase)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, pulse_alpha))
            painter.drawEllipse(QPointF(11.5, cy), 3.5, 3.5)

            font = QFont("Helvetica Neue", 9)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("#FFFFFF"))
            text_rect = QRectF(17.5, 0.0, self.width() - 21.5, self.height())
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self._format_timer())


class ExpandedPanelWidget(QWidget):
    """Expanded rounded-rectangle card occupying ~1/16 of the screen."""

    collapse_requested = Signal()
    toggle_recording_requested = Signal()
    toggle_file_recording_requested = Signal()
    open_recordings_folder_requested = Signal()
    file_recording_enabled_toggled = Signal(bool)
    copy_requested = Signal()
    clear_requested = Signal()
    mic_selected = Signal(object)  # device_name: Optional[str]
    panel_moved = Signal(int, int)
    user_edited = Signal(str)

    SHADOW_MARGIN = 12
    CORNER_RADIUS = 18

    def __init__(self) -> None:
        super().__init__(None, _floating_window_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        # macOS: 防止工具窗口在应用失去焦点时被系统隐藏
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)

        self._dragging = False
        self._allow_close = False
        self._drag_offset = QPoint()
        self._recording = False
        self._file_recording = False
        self._file_recording_enabled = True
        self._model_ready = False
        self._busy = False
        self._updating_programmatically = False
        self._devices: list[tuple[str, Optional[int]]] = [("系统默认麦克风", None)]
        self._selected_device_name: Optional[str] = None
        self._mic_icon_white = create_mic_button_icon("#FFFFFF", 18)
        self._mic_icon_muted = create_mic_button_icon("#525252", 18)
        self._stop_icon_white = create_stop_button_icon("#FFFFFF", 15)
        self._stop_icon_black = create_stop_button_icon("#111111", 15)

        self._copy_feedback_timer = QTimer(self)
        self._copy_feedback_timer.setSingleShot(True)
        self._copy_feedback_timer.setInterval(1800)
        self._copy_feedback_timer.timeout.connect(self._reset_copy_button)

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.setInterval(2600)
        self._notice_timer.timeout.connect(self._restore_idle_status)

        self._build_ui()
        self._apply_styles()

        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setFixedSize(self.compute_target_size(screen.geometry()))

    def compute_target_size(self, screen_geo: QRect) -> QSize:
        """Compute rounded-rectangle dimensions equal to ~1/16 screen area (1/4 W x 1/4 H)."""
        card_w = max(390, min(560, int(round(screen_geo.width() / 4.0))))
        card_h = max(236, min(340, int(round(screen_geo.height() / 4.0))))
        return QSize(card_w + self.SHADOW_MARGIN * 2, card_h + self.SHADOW_MARGIN * 2)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        m = self.SHADOW_MARGIN
        outer.setContentsMargins(m + 14, m + 11, m + 14, m + 13)
        outer.setSpacing(10)

        # Header row (draggable)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(8)

        self._status_dot = QLabel()
        self._status_dot.setFixedSize(9, 9)
        self._status_dot.setObjectName("statusDot")

        self._status_label = ElidedLabel("正在加载中文语音模型…", shrink_only=True)
        self._status_label.setObjectName("statusLabel")

        self._level_bar = VoiceLevelBar()

        self._record_btn = RecordPillButton()
        self._record_btn.clicked.connect(self.toggle_file_recording_requested.emit)
        self._record_btn.open_folder_requested.connect(self.open_recordings_folder_requested.emit)
        self._record_btn.disable_feature_requested.connect(
            lambda: self.file_recording_enabled_toggled.emit(False)
        )

        self._mic_btn = QPushButton()
        self._mic_btn.setObjectName("iconBtn")
        self._mic_btn.setIcon(self._mic_icon_muted)
        self._mic_btn.setIconSize(QSize(15, 15))
        self._mic_btn.setFixedSize(28, 28)
        self._mic_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._mic_btn.setToolTip("选择麦克风")
        self._mic_btn.clicked.connect(self._open_mic_menu)

        self._collapse_btn = QPushButton("—")
        self._collapse_btn.setObjectName("iconBtn")
        self._collapse_btn.setFixedSize(28, 28)
        self._collapse_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._collapse_btn.setToolTip("收起为圆形麦克风图标 (Esc)")
        self._collapse_btn.clicked.connect(self.collapse_requested.emit)

        header.addWidget(self._status_dot)
        header.addWidget(self._status_label, 1)
        header.addWidget(self._level_bar)
        header.addWidget(self._record_btn)
        header.addWidget(self._mic_btn)
        header.addWidget(self._collapse_btn)
        outer.addLayout(header)

        # Editable transcript area
        self._text_edit = QPlainTextEdit()
        self._text_edit.setObjectName("transcriptEdit")
        self._text_edit.setPlaceholderText("点击下方「开始说话」，说中文会自动转成文字…")
        self._text_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._text_edit.textChanged.connect(self._on_text_changed)
        outer.addWidget(self._text_edit, 1)

        # Bottom action buttons: [复制 (~50%)] [开始/停止说话] [清空]
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(8)

        self._copy_btn = QPushButton("复制")
        self._copy_btn.setObjectName("copyBtn")
        self._copy_btn.setFixedHeight(38)
        self._copy_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._copy_btn.clicked.connect(self.copy_requested.emit)

        self._speak_btn = QPushButton(" 开始说话")
        self._speak_btn.setObjectName("speakBtn")
        self._speak_btn.setIcon(self._mic_icon_white)
        self._speak_btn.setIconSize(QSize(16, 16))
        self._speak_btn.setFixedHeight(38)
        self._speak_btn.setMinimumWidth(116)
        self._speak_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._speak_btn.clicked.connect(self.toggle_recording_requested.emit)

        self._clear_btn = QPushButton("清空")
        self._clear_btn.setObjectName("clearBtn")
        self._clear_btn.setFixedHeight(38)
        self._clear_btn.setFixedWidth(56)
        self._clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self._clear_btn.clicked.connect(self.clear_requested.emit)

        actions.addWidget(self._copy_btn, 5)
        actions.addWidget(self._speak_btn, 4)
        actions.addWidget(self._clear_btn, 0)
        outer.addLayout(actions)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                font-family: "PingFang SC", "Helvetica Neue", sans-serif;
            }
            #statusLabel {
                color: #525252;
                font-size: 12.5px;
                font-weight: 500;
            }
            #iconBtn {
                background-color: #FFFFFF;
                color: #525252;
                border: 1px solid #D4D4D8;
                border-radius: 8px;
                font-size: 13px;
                font-weight: 600;
            }
            #iconBtn:hover {
                background-color: #F4F4F5;
                color: #111111;
            }
            #iconBtn:pressed {
                background-color: #E4E4E7;
            }
            #transcriptEdit {
                background-color: #FAFAFA;
                color: #111111;
                border: 1px solid #E4E4E7;
                border-radius: 12px;
                padding: 9px 11px;
                font-size: 14.5px;
                selection-background-color: #111111;
                selection-color: #FFFFFF;
            }
            #transcriptEdit:focus {
                border: 1px solid #111111;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 4px 1px 4px 1px;
            }
            QScrollBar::handle:vertical {
                background: rgba(17, 17, 17, 0.18);
                border-radius: 3px;
                min-height: 24px;
            }
            QScrollBar::handle:vertical:hover {
                background: rgba(17, 17, 17, 0.38);
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            #speakBtn {
                background-color: #111111;
                color: #FFFFFF;
                border: 1px solid #111111;
                border-radius: 10px;
                font-size: 14px;
                font-weight: 600;
                padding: 0 14px;
            }
            #speakBtn:hover {
                background-color: #2A2A2A;
                border-color: #2A2A2A;
            }
            #speakBtn:pressed {
                background-color: #000000;
            }
            #speakBtn:disabled {
                background-color: #E4E4E7;
                border-color: #E4E4E7;
                color: #A3A3A3;
            }
            #speakBtn[recording="true"] {
                background-color: #FFFFFF;
                color: #111111;
                border: 1.5px solid #111111;
            }
            #speakBtn[recording="true"]:hover {
                background-color: #F4F4F5;
            }
            #speakBtn[recording="true"]:pressed {
                background-color: #E4E4E7;
            }
            #copyBtn {
                background-color: #FFFFFF;
                color: #111111;
                border: 1px solid #D4D4D8;
                border-radius: 10px;
                font-size: 13.5px;
                font-weight: 600;
                padding: 0 14px;
            }
            #copyBtn:hover {
                background-color: #F4F4F5;
                border-color: #A3A3A3;
            }
            #copyBtn:pressed {
                background-color: #E4E4E7;
            }
            #copyBtn[copied="true"] {
                background-color: #111111;
                border-color: #111111;
                color: #FFFFFF;
            }
            #clearBtn {
                background-color: transparent;
                color: #A3A3A3;
                border: 1px solid #E4E4E7;
                border-radius: 10px;
                font-size: 13px;
                padding: 0 10px;
            }
            #clearBtn:hover {
                background-color: #F4F4F5;
                color: #525252;
            }
            """
        )
        self._set_dot_color("#A3A3A3")

    def _set_dot_color(self, hex_color: str, hollow: bool = False) -> None:
        if hollow:
            self._status_dot.setStyleSheet(
                "background-color: #FFFFFF; border: 1.5px solid #111111; border-radius: 4px;"
            )
        else:
            self._status_dot.setStyleSheet(
                f"background-color: {hex_color}; border: none; border-radius: 4px;"
            )

    def set_devices(
        self,
        devices: list[tuple[str, Optional[int]]],
        selected_name: Optional[str],
    ) -> None:
        self._devices = devices
        self._selected_device_name = selected_name
        label = selected_name if selected_name else "系统默认麦克风"
        if selected_name and all(name != selected_name for name, _ in devices):
            label += "，已断开"
        self._mic_btn.setToolTip(f"切换麦克风（当前：{label}）")

    def _open_mic_menu(self) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_menu_style())
        for name, dev_idx in self._devices:
            act = QAction(name, menu)
            act.setCheckable(True)
            is_selected = (
                (self._selected_device_name is None and dev_idx is None)
                or (self._selected_device_name == name)
            )
            act.setChecked(is_selected)
            chosen_name = None if dev_idx is None else name
            act.triggered.connect(lambda _checked=False, n=chosen_name: self.mic_selected.emit(n))
            menu.addAction(act)

        pos = self._mic_btn.mapToGlobal(QPoint(0, self._mic_btn.height() + 4))
        menu.exec(pos)

    def set_model_ready(self, ready: bool, error: Optional[str] = None) -> None:
        self._model_ready = ready
        if error:
            self._set_dot_color("#111111", hollow=True)
            self._status_label.setText(error)
            self._speak_btn.setEnabled(False)
            return
        if ready:
            self._set_dot_color("#111111")
            self._status_label.setText("就绪 · 点击开始说话")
            self._speak_btn.setEnabled(True)
        else:
            self._set_dot_color("#A3A3A3")
            self._status_label.setText("正在加载中文语音模型…")
            self._speak_btn.setEnabled(False)

    def offer_mic_settings(self) -> None:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("麦克风权限")
        dialog.setText("请允许「零一录音」使用麦克风")
        dialog.setInformativeText("在系统设置的「隐私与安全性 → 麦克风」中打开权限，再重新开始。")
        settings = dialog.addButton("打开系统设置", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.exec()
        if dialog.clickedButton() is settings:
            QDesktopServices.openUrl(QUrl("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"))

    def set_input_level(self, level: float, warning: str) -> None:
        self._level_bar.set_state(True, level)
        if not self._busy and not self._notice_timer.isActive():
            label = warning or "正在录音"
            if label != self._status_label.text():
                self._status_label.setText(label)
                self._set_dot_color("#111111", hollow=bool(warning))

    def set_recording_state(self, recording: bool, elapsed_sec: float = 0.0,
                            level: float = 0.0, warning: str = "") -> None:
        changed = recording != self._recording
        self._recording = recording
        self._mic_btn.setEnabled(not recording and not self._file_recording)
        self._level_bar.set_state(recording, level)
        if recording:
            mins, secs = divmod(int(elapsed_sec), 60)
            label = warning or f"正在聆听 {mins:02d}:{secs:02d}"
            if self._status_label.text() != label and (changed or not self._notice_timer.isActive()):
                self._status_label.setText(label)
                self._set_dot_color("#111111", hollow=bool(warning))
        if not changed:
            return
        self._notice_timer.stop()
        self._speak_btn.setProperty("recording", "true" if recording else "false")
        self._speak_btn.style().unpolish(self._speak_btn)
        self._speak_btn.style().polish(self._speak_btn)
        if recording:
            self._speak_btn.setIcon(self._stop_icon_black)
            self._speak_btn.setIconSize(QSize(14, 14))
            self._speak_btn.setText(" 停止说话")
            self._speak_btn.setEnabled(True)
        elif not self._busy and self._model_ready:
            self._set_dot_color("#111111")
            self._status_label.setText("就绪 · 点击开始说话")
            self._speak_btn.setIcon(self._mic_icon_white)
            self._speak_btn.setIconSize(QSize(16, 16))
            self._speak_btn.setText(" 开始说话")
            self._speak_btn.setEnabled(True)

    def set_transcribing(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._set_dot_color("#A3A3A3")
            self._status_label.setText("正在整理文字…")
            self._speak_btn.setIcon(QIcon())
            self._speak_btn.setText("识别中…")
            self._speak_btn.setEnabled(False)
            self._level_bar.set_state(False, 0.0)
        elif self._model_ready and not self._recording:
            self._set_dot_color("#111111")
            self._status_label.setText("转写完成 · 可直接复制")
            self._speak_btn.setIcon(self._mic_icon_white)
            self._speak_btn.setIconSize(QSize(16, 16))
            self._speak_btn.setText(" 开始说话")
            self._speak_btn.setEnabled(True)

    def set_file_recording_enabled(self, enabled: bool) -> None:
        self._file_recording_enabled = enabled
        self._record_btn.setVisible(enabled)

    def set_file_recording_state(self, recording: bool, elapsed_sec: float = 0.0) -> None:
        if self._file_recording != recording:
            self._notice_timer.stop()
        self._file_recording = recording
        self._mic_btn.setEnabled(not recording and not self._recording)
        if not recording and not self._recording:
            self._level_bar.set_state(False, 0.0)
        self._record_btn.set_recording_state(recording, elapsed_sec)

    def show_temp_notice(self, message: str) -> None:
        if self._recording or self._busy:
            return
        self._set_dot_color("#111111")
        self._status_label.setText(message)
        self._notice_timer.start()

    def _restore_idle_status(self) -> None:
        if not self._recording and not self._busy and self._model_ready:
            self._set_dot_color("#111111")
            self._status_label.setText("就绪 · 点击开始说话")

    def show_error(self, message: str) -> None:
        self._notice_timer.stop()
        self._set_dot_color("#111111", hollow=True)
        self._status_label.setText(message)
        if self._recording or self._file_recording:
            self._notice_timer.start()

    def _on_text_changed(self) -> None:
        if not self._updating_programmatically:
            self.user_edited.emit(self._text_edit.toPlainText())

    def has_active_selection(self) -> bool:
        return self._text_edit.textCursor().hasSelection()

    def set_transcript(self, text: str) -> None:
        if text == self._text_edit.toPlainText():
            return
        self._updating_programmatically = True
        try:
            self._text_edit.setPlainText(text)
            cursor = self._text_edit.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self._text_edit.setTextCursor(cursor)
            self._text_edit.ensureCursorVisible()
        finally:
            self._updating_programmatically = False

    def get_transcript(self) -> str:
        return self._text_edit.toPlainText()

    def flash_copied(self) -> None:
        self._copy_btn.setText("✓ 已复制")
        self._copy_btn.setProperty("copied", "true")
        self._copy_btn.style().unpolish(self._copy_btn)
        self._copy_btn.style().polish(self._copy_btn)
        self._copy_feedback_timer.start()

    def _reset_copy_button(self) -> None:
        self._copy_btn.setText("复制")
        self._copy_btn.setProperty("copied", "false")
        self._copy_btn.style().unpolish(self._copy_btn)
        self._copy_btn.style().polish(self._copy_btn)

    def allow_close(self) -> None:
        self._allow_close = True

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if not self._allow_close:
            event.ignore()
            self.collapse_requested.emit()
            return
        super().closeEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.key() == Qt.Key.Key_Escape:
            self.collapse_requested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def _show_panel_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(_menu_style())
        act_toggle = QAction("启用录音功能", menu)
        act_toggle.setCheckable(True)
        act_toggle.setChecked(self._file_recording_enabled)
        act_toggle.triggered.connect(
            lambda _checked=False, a=act_toggle: self.file_recording_enabled_toggled.emit(a.isChecked())
        )
        menu.addAction(act_toggle)

        act_dir = QAction("打开录音文件夹", menu)
        act_dir.triggered.connect(self.open_recordings_folder_requested.emit)
        menu.addAction(act_dir)

        menu.exec(global_pos)

    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.RightButton:
            self._show_panel_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._dragging and (event.buttons() & Qt.MouseButton.LeftButton):
            target = clamp_window_to_desktop(
                event.globalPosition().toPoint() - self._drag_offset,
                self.size(),
            )
            self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            self.panel_moved.emit(self.x(), self.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: ANN001, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        m = self.SHADOW_MARGIN
        card_rect = QRectF(
            m,
            m,
            self.width() - m * 2,
            self.height() - m * 2,
        )

        # Layered soft outer drop shadow (never clips on translucent Windows frames)
        for i, alpha in enumerate((10, 18, 28, 42)):
            spread = (4 - i) * 1.8
            shadow_rect = card_rect.adjusted(-spread, -spread + 1.2, spread, spread + 2.2)
            path = QPainterPath()
            path.addRoundedRect(shadow_rect, self.CORNER_RADIUS + spread * 0.45, self.CORNER_RADIUS + spread * 0.45)
            painter.fillPath(path, QColor(0, 0, 0, alpha))

        # Main rounded card surface — clean white
        card_path = QPainterPath()
        card_path.addRoundedRect(card_rect, self.CORNER_RADIUS, self.CORNER_RADIUS)
        painter.fillPath(card_path, QBrush(QColor(255, 255, 255, 252)))

        # Subtle hairline edge
        border_pen = QPen(QColor(0, 0, 0, 26), 1.0)
        painter.setPen(border_pen)
        painter.drawPath(card_path)

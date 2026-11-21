"""Qt visual system for the Windows customer interface."""
from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QAbstractButton, QCheckBox, QFrame, QLabel, QPushButton, QStyle, QStyleOptionButton, QVBoxLayout, QWidget,
)

ORANGE = "#ff8b42"

STYLE = """
QWidget { color: #f1f3f5; font-family: "Segoe UI"; font-size: 14px; }
QWidget#shell { background: #242830; }
QWidget#sidebar { background: #13161a; border-right: 1px solid #30343d; }
QWidget#workspace {
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #333944,stop:0.55 #282d35,stop:1 #22262e);
}
QWidget#body, QScrollArea, QWidget#qt_scrollarea_viewport { background: transparent; border: 0; }
QFrame[role="panel"], QFrame[role="hero"] {
    border: 1px solid #565e6a; border-radius: 18px;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #3c424d,stop:1 #282c34);
}
QFrame[role="hero"] {
    border-color: #67707b;
    background: qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #454c57,stop:0.52 #313640,stop:1 #252830);
}
QLabel { background: transparent; }
QLabel[role="brand"] { font-size: 15px; font-weight: 700; }
QLabel[role="title"] { font-size: 30px; font-weight: 700; }
QLabel[role="heroTitle"] { font-size: 34px; font-weight: 700; }
QLabel[role="heading"] { font-size: 18px; font-weight: 650; }
QLabel[role="muted"] { color: #bec4cc; }
QLabel[role="caption"] { color: #abb3bf; font-size: 12px; }
QLabel[role="clock"] { color: #ffd0b1; font-size: 16px; font-weight: 650; }
QLabel[role="pill"] {
    background: #2d323b; color: #d9dfe6; border: 1px solid #59616d;
    border-radius: 12px; padding: 5px 11px;
}
QPushButton {
    border: 1px solid #626b78; border-radius: 9px; background: #363c46;
    padding: 8px 15px; font-weight: 600; min-height: 20px;
}
QPushButton:hover { background: #48515e; border-color: #89919c; }
QPushButton:pressed { background: #292f37; }
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QListWidget:focus, QCheckBox:focus {
    border: 2px solid #ffa369;
}
QPushButton:disabled { background: #292d34; border-color: #454a54; color: #9ba1aa; }
QPushButton[role="primary"], QPushButton[role="record"] {
    background: #ff8b42; color: #1a1715; border-color: #ffac76;
}
QPushButton[role="primary"]:hover, QPushButton[role="record"]:hover { background: #ffa36b; }
QPushButton[role="primary"]:pressed, QPushButton[role="record"]:pressed { background: #e67635; }
QPushButton[role="primary"]:disabled, QPushButton[role="record"]:disabled {
    background: #393438; border-color: #584849; color: #aaa2a1;
}
QPushButton[role="clarifyMic"] { background: #afe6f4; color: #12242a; border-color: #b9ecfa; }
QPushButton[role="clarifyMic"]:hover { background: #c8f2fc; }
QPushButton[role="confirmMic"] { background: #ddd1ff; color: #25183e; border-color: #eadfff; }
QPushButton[role="confirmMic"]:hover { background: #ede5ff; }
QPushButton[role="shortcut"] {
    min-height: 35px; text-align: left; padding-left: 15px;
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #424955,stop:1 #353b45);
}
QPushButton[role="shortcut"]:hover { background: #504940; border-color: #b18467; }
QPushButton[role="shortcut"]:disabled { color: #a5abb4; background: #30343c; }
QPushButton[role="nav"] {
    text-align: left; padding: 11px 13px; background: transparent;
    color: #c6cbd3; border-color: transparent;
}
QPushButton[role="nav"]:hover { background: #232730; color: #ffffff; }
QPushButton[role="nav"]:checked { background: #332a26; border: 1px solid #86523a; color: #ffc6a0; }
QPushButton[role="nav"]:focus { border: 2px solid #ffa369; }
QLineEdit, QComboBox, QListWidget, QPlainTextEdit {
    background: #1c2027; border: 1px solid #545e6a; border-radius: 8px;
    padding: 8px 10px; selection-background-color: #865233; selection-color: white;
}
QListWidget::item { padding: 9px 7px; border-bottom: 1px solid #383e48; }
QListWidget::item:hover { background: #2e343e; }
QListWidget::item:selected { background: #5a3a2c; color: #ffe8d9; }
QLineEdit:disabled, QComboBox:disabled { color: #a6acb4; }
QComboBox QAbstractItemView, QMenu { background: #20242b; color: #f1f3f5; selection-background-color: #68442f; }
QTabWidget::pane { border: 0; }
QTabWidget#permissionTabs QTabBar::tab {
    background: #242930; border: 1px solid #515a66; border-radius: 14px;
    padding: 8px 15px; margin-right: 7px; margin-bottom: 9px;
}
QTabWidget#permissionTabs QTabBar::tab:selected {
    background: #4b3c35; color: #ffd0ae; border-color: #a27356;
}
QTabWidget#permissionTabs QTabBar::tab:hover { border-color: #c99776; }
QListWidget#installedApps::item { padding: 0; }
QCheckBox { spacing: 9px; border: 2px solid transparent; }
QCheckBox::indicator {
    width: 17px; height: 17px; border-radius: 4px; background: #20252e; border: 1px solid #87919f;
}
QCheckBox::indicator:hover { border-color: #ffb184; }
QCheckBox::indicator:checked { background: #ff8b42; border-color: #ffaf7e; }
QCheckBox::indicator:disabled { background: #343941; border-color: #626972; }
QScrollBar:vertical { background: #232932; width: 11px; margin: 0; }
QScrollBar::handle:vertical { background: #6b7481; border-radius: 5px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QProgressBar { background: #1c2027; border: 0; border-radius: 2px; }
QProgressBar::chunk { background: #ff8b42; border-radius: 2px; }
QToolTip { color: #fff; background: #252830; border: 1px solid #737b84; padding: 4px; }
QDialog, QMessageBox { background: #282d35; }
"""


def label(text="", role=None, *, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    return widget


def button(text, role=None):
    widget = QPushButton(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if role:
        widget.setProperty("role", role)
    return widget


def panel(role="panel", *, spacing=12, margin=20):
    frame = QFrame()
    frame.setProperty("role", role)
    box = QVBoxLayout(frame)
    box.setContentsMargins(margin, margin, margin, margin)
    box.setSpacing(spacing)
    return frame, box


def glyph(name, color="#bec6d0"):
    bitmap = QPixmap(40, 40)
    bitmap.fill(Qt.GlobalColor.transparent)
    bitmap.setDevicePixelRatio(2)
    pen = QPen(QColor(color), 1.55, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    with QPainter(bitmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(pen)
        if name in {"voice", "brand"}:
            for i, height in enumerate((5, 10, 15, 9, 5)):
                x = 3 + i * 3.5
                painter.drawLine(QPointF(x, 10 - height / 2), QPointF(x, 10 + height / 2))
        elif name == "permissions":
            painter.drawRoundedRect(QRectF(3, 8, 14, 9), 2, 2)
            painter.drawArc(QRectF(6, 3, 8, 9), 0, 180 * 16)
            painter.drawPoint(QPointF(10, 12))
        elif name == "models":
            painter.drawEllipse(QRectF(7, 6, 6, 6))
            painter.drawEllipse(QRectF(2, 12, 4, 4))
            painter.drawEllipse(QRectF(14, 12, 4, 4))
            painter.drawLine(QPointF(6, 13), QPointF(8, 11))
            painter.drawLine(QPointF(12, 11), QPointF(14, 13))
        elif name == "settings":
            for x, y in ((4, 7), (10, 12), (16, 8)):
                painter.drawLine(QPointF(x, 3), QPointF(x, y - 1.5))
                painter.drawLine(QPointF(x, y + 1.5), QPointF(x, 17))
                painter.drawLine(QPointF(x - 2, y), QPointF(x + 2, y))
        elif name == "file":
            painter.drawRoundedRect(QRectF(5, 3, 10, 14), 2, 2)
            painter.drawLine(QPointF(8, 8), QPointF(12, 8))
            painter.drawLine(QPointF(8, 12), QPointF(12, 12))
        elif name == "apps":
            for x in (4, 11):
                for y in (4, 11):
                    painter.drawRoundedRect(QRectF(x, y, 5, 5), 1.1, 1.1)
        elif name == "folder":
            painter.drawRoundedRect(QRectF(2, 6, 16, 10), 2, 2)
            painter.drawLine(QPointF(4, 6), QPointF(4, 4))
            painter.drawLine(QPointF(4, 4), QPointF(9, 4))
            painter.drawLine(QPointF(9, 4), QPointF(11, 6))
        elif name == "stop":
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(5, 5, 10, 10), 1, 1)
        elif name == "mic":
            painter.drawRoundedRect(QRectF(7, 2, 6, 10), 3, 3)
            painter.drawArc(QRectF(4, 6, 12, 10), 180 * 16, 180 * 16)
            painter.drawLine(QPointF(10, 16), QPointF(10, 19))
    return QIcon(bitmap)


class AppSwitch(QAbstractButton):
    """A status switch whose thumb moves only after the permission is saved."""

    def __init__(self, *, checked, reduce_motion):
        super().__init__()
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedSize(63, 31)
        self.position = float(checked)
        self.reduce_motion = reduce_motion
        self.animation = QVariantAnimation(self)
        self.animation.setDuration(175)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.valueChanged.connect(self.set_position)
        self.toggled.connect(self.animate_to_state)
        self.setToolTip("On" if checked else "Off")

    def nextCheckState(self):
        # The approval dialog and save decide when the visible state changes.
        pass

    def set_position(self, value):
        self.position = value
        self.update()

    def animate_to_state(self, checked):
        self.setToolTip("On" if checked else "Off")
        self.animation.stop()
        target = float(checked)
        if self.reduce_motion():
            self.set_position(target)
            return
        self.animation.setStartValue(self.position)
        self.animation.setEndValue(target)
        self.animation.start()

    def paintEvent(self, event):
        track = QRectF(2, 3, 59, 25)
        position = self.position
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#ffb480" if self.hasFocus() else "#7d8794"), 1))
            painter.setBrush(QColor("#99d4b7" if self.isChecked() else "#343b45"))
            painter.drawRoundedRect(track, 12.5, 12.5)
            painter.setPen(QColor("#193125" if self.isChecked() else "#e6eaf0"))
            area = QRectF(7 if self.isChecked() else 28, 4, 25, 23)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self.toolTip())
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#f2f6f7"))
            painter.drawEllipse(QPointF(15 + 33 * position, 15.5), 9.5, 9.5)


class CheckBox(QCheckBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        x, y = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self).center().toTuple()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor("#25190f" if self.isEnabled() else "#d1d6de"), 2,
                                Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(x - 4, y), QPointF(x - 1, y + 3))
            painter.drawLine(QPointF(x - 1, y + 3), QPointF(x + 5, y - 4))


class VoiceVisual(QWidget):
    """Audio-reactive waveform with an optional static, reduced-motion rendering."""

    def __init__(self):
        super().__init__()
        self.level = 0.0
        self.phase = 0.0
        self.active = False
        self.reduce_motion = False
        self.setMinimumSize(176, 168)
        self.setMaximumWidth(300)

    def sizeHint(self):
        return QSize(275, 216)

    def set_meter(self, active, level=0.0):
        self.active = active
        self.level = level
        if active and not self.reduce_motion:
            self.phase += 0.18
        elif not active:
            self.phase = 0
        self.update()

    def paintEvent(self, event):
        center = QPointF(self.width() * 0.52, self.height() * 0.50)
        radius = min(self.width(), self.height()) * 0.43
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            halo = QRadialGradient(center, radius * 1.45)
            halo.setColorAt(0.0, QColor(255, 130, 64, 46 if self.active else 22))
            halo.setColorAt(1.0, QColor(255, 130, 64, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(center, radius * 1.45, radius * 1.45)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for scale, alpha in ((1.0, 38), (0.82, 32), (0.65, 44)):
                painter.setPen(QPen(QColor(255, 173, 126, alpha), 1.0))
                painter.drawEllipse(center, radius * scale, radius * scale)
            painter.setPen(QPen(QColor(255, 122, 48, 190 if self.active else 105), 1.7))
            angle = 36 * math.sin(self.phase) if self.active and not self.reduce_motion else 0
            arc = QRectF(center.x() - radius, center.y() - radius, radius * 2, radius * 2)
            painter.drawArc(arc, int((23 + angle) * 16), 68 * 16)
            painter.drawArc(arc, int((209 + angle) * 16), 39 * 16)
            for index in range(19):
                x = center.x() + (index - 9) * radius * 0.082
                envelope = max(0.18, 1 - abs(index - 9) / 10)
                shape = abs(math.sin(index * 1.42 + self.phase))
                gain = 1.0 + 1.9 * self.level if self.active and not self.reduce_motion else 1.0
                height = radius * (0.075 + 0.21 * shape * envelope * gain)
                opacity = 239 if self.active or envelope > 0.5 else 158
                painter.setPen(QPen(QColor(255, 158, 98, opacity), 2.6,
                                    Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(x, center.y() - height), QPointF(x, center.y() + height))

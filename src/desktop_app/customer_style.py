"""Qt visual system for the Windows customer interface."""
from __future__ import annotations

import math

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QBrush, QColor, QIcon, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QAbstractButton, QCheckBox, QComboBox, QFrame, QGraphicsBlurEffect, QGraphicsScene, QLabel, QPushButton, QStyle, QStyleOptionButton, QStyleOptionComboBox, QStyleOptionTab, QTabBar, QTabWidget, QVBoxLayout, QWidget,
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


PALETTES = {
    "ember": ("Ember", "#ffad84", "#e3a085", "#a47997", "#211923", "#fff2eb"),
    "ocean": ("Ocean", "#83d4ff", "#83acca", "#6275a7", "#151e31", "#edf7ff"),
    "jade": ("Jade", "#91e4bf", "#7fb49b", "#668991", "#142822", "#edf8f2"),
    "orchid": ("Orchid", "#d9afff", "#a98fcb", "#a17c9b", "#241a32", "#faf0ff"),
    "graphite": ("Graphite", "#c3d1df", "#9daab8", "#7e879a", "#1a2028", "#f0f4f9"),
    "rose": ("Rose", "#ffabc2", "#d689a5", "#ad7294", "#301a28", "#fff0f5"),
    "lavender": ("Lavender", "#bcc3fa", "#9da7e4", "#897bba", "#202137", "#f1f2ff"),
    "matcha": ("Matcha", "#c1e6a2", "#9bb880", "#748c75", "#20291c", "#f3f8e9"),
    "sand": ("Sand", "#f5d496", "#b99a72", "#a68d7c", "#292218", "#fff7e9"),
    "arctic": ("Arctic", "#a4e9ea", "#7bb9c1", "#788faa", "#18272e", "#ecfafb"),
}


def palette_colors(name):
    return PALETTES.get(name, PALETTES["ocean"])


def appearance_style(theme, texture, palette="ocean"):
    light = theme == "light"
    palettes = {
        "realistic": ("rgba(136, 167, 213, 100)", "rgba(37, 49, 76, 190)", "#9eb9e5"),
        "natural": ("rgba(101, 125, 161, 108)", "rgba(37, 46, 65, 210)", "#748bab"),
        "soft": ("rgba(113, 103, 148, 110)", "rgba(45, 43, 65, 228)", "#7d7397"),
    }
    light_palettes = {
        "realistic": ("rgba(255, 255, 255, 220)", "rgba(202, 222, 250, 155)", "#8caed4"),
        "natural": ("rgba(255, 255, 255, 230)", "rgba(222, 233, 249, 202)", "#a8bad4"),
        "soft": ("rgba(255, 255, 255, 241)", "rgba(233, 226, 247, 225)", "#baafd0"),
    }
    choices = light_palettes if light else palettes
    highlight, shade, edge = choices.get(texture, choices["natural"])
    style = STYLE
    if light:
        # Keep the focus and primary-action accents from the shared style.
        colors = {
            '#f1f3f5': '#17243a', '#bec4cc': '#384964', '#abb3bf': '#465875',
            '#d9dfe6': '#22334d', '#c6cbd3': '#293d5a', '#ffc6a0': '#7b360d',
            '#ffd0b1': '#813607', '#ffd0ae': '#783409', '#9ba1aa': '#576682',
            '#a6acb4': '#596781', '#a5abb4': '#596781', '#aaa2a1': '#625052',
            '#242830': '#e8effa', '#13161a': '#e0e9f8', '#30343d': '#becde1',
            '#333944': '#dae8fb', '#282d35': '#f6edf9', '#22262e': '#e9f1fa',
            '#2d323b': '#e0ebfb', '#1c2027': '#f8fbff', '#20242b': '#f4f8ff',
            '#363c46': '#e5eefb', '#48515e': '#dceaff', '#292f37': '#cbdcf5',
            '#292d34': '#e2e8f1', '#393438': '#ece0db', '#232730': '#dbe8f9',
            '#332a26': '#ffe6d4', '#242930': '#e9f0fb', '#4b3c35': '#ffe6d4',
            '#2e343e': '#e1edff', '#383e48': '#d4dfee', '#232932': '#e2ebf8',
            '#424955': '#f7faff', '#353b45': '#e3edfb', '#504940': '#ffe7d6',
            '#30343c': '#e3e9f3', '#20252e': '#f4f8ff',
        }
        for dark, replacement in colors.items():
            style = style.replace(dark, replacement)
        style += """
QPushButton[role="nav"]:hover { color: #142844; }
QToolTip { color: #fff; background: #252830; }
"""
    _, accent, _, _, base, paper = palette_colors(palette)
    surface = paper if light else base
    foreground = "#192334" if light else "#f3f6fc"
    for previous in ("#ff8b42", "#ffa369", "#ffac76", "#ffb184", "#ffa36b", "#e67635", "#865233"):
        style = style.replace(previous, accent)
    return style + f"""
QWidget#workspace, QWidget#assistantContent {{ background: transparent; }}
QMenu, QComboBox QAbstractItemView {{
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {highlight},stop:0.27 {surface},stop:1 {surface});
    color: {foreground}; border: 1px solid {accent};
    border-radius: 10px; selection-color: #192334; selection-background-color: {accent};
}}
QComboBox QAbstractItemView::item:selected {{ color: #192334; background: {accent}; }}
QTabWidget#permissionTabs QTabBar::tab {{ background: {surface}; color: {foreground}; border: 1px solid {edge};
    border-radius: 10px; padding: 8px 13px; margin: 0 5px 8px 0; }}
QTabWidget#permissionTabs QTabBar::tab:selected {{ border-color: {accent}; color: {foreground}; }}
QTabWidget#permissionTabs QTabBar::tab:hover {{ border-color: {accent}; }}
QLineEdit, QComboBox, QListWidget, QPlainTextEdit {{
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 {highlight},stop:0.12 {surface},stop:1 {surface});
    border-color: {edge};
}}

QFrame[role="panel"], QFrame[role="hero"] {{
    border: 1px solid {edge}; border-radius: 20px;
    background: qlineargradient(x1:0,y1:0,x2:0.85,y2:1,
        stop:0 {highlight}, stop:0.52 {shade}, stop:1 {shade});
}}
QPushButton, QLineEdit, QComboBox {{ border-radius: 12px; }}
QComboBox {{ padding-right: 34px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right;
    width: 30px; border: 0; background: transparent; }}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
QPushButton[role="shortcut"] {{
    border: 1px solid {edge};
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 {highlight}, stop:1 {shade});
}}
QPushButton[role="shortcut"]:hover {{ border-color: #e99e70; }}
QMenu::item {{ padding: 7px 20px; }}
QMenu::item:selected {{ background: {accent}; color: #192334; }}
"""


def label(text="", role=None, *, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    if role:
        widget.setProperty("role", role)
    widget.setWordWrap(wrap)
    return widget


def button(text, role=None):
    widget = GlassButton(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if role:
        widget.setProperty("role", role)
    return widget


class GlassWorkspace(QWidget):
    """Paint one shared backdrop and cache its blurred image per appearance."""

    def __init__(self):
        super().__init__(objectName="workspace")
        self.light = False
        self.palette_name = "ocean"
        self.reduce_motion = False
        self.texture = "natural"
        self.backdrop = QImage()
        self.blurred = QImage()

    def set_appearance(self, theme, texture, palette="ocean", reduce_motion=False, motion_speed=1.0):
        self.light = theme == "light"
        self.palette_name = palette
        self.reduce_motion = reduce_motion
        self.motion_speed = motion_speed if motion_speed in (.5, .75, 1., 1.25, 1.5) else 1.0
        self.texture = texture if texture in {"realistic", "natural", "soft"} else "natural"
        self.backdrop = QImage()
        self.blurred = QImage()
        self.update()
        for widget in self.findChildren(GlassPanel) + self.findChildren(GlassButton):
            widget.update()

    def images(self):
        if not self.backdrop.isNull():
            return self.backdrop, self.blurred

        width, height = 720, 480
        image = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
        _, accent, glow_a, glow_b, base, paper = palette_colors(self.palette_name)
        image.fill(QColor(paper if self.light else base))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        colors = (glow_a, glow_b, accent)
        for (x, y, radius), color in zip(((125, 118, 270), (575, 92, 285), (530, 438, 275)), colors):
            glow = QRadialGradient(QPointF(x, y), radius)
            center = QColor(color)
            center.setAlpha(176 if self.light else 117)
            glow.setColorAt(0, center)
            glow.setColorAt(1, QColor(0, 0, 0, 0))
            painter.fillRect(image.rect(), glow)

        ribbon = QPainterPath(QPointF(-30, 336))
        ribbon.cubicTo(185, 180, 416, 343, 760, 117)
        ribbon.cubicTo(525, 400, 282, 223, -30, 450)
        ribbon.closeSubpath()
        gleam = QLinearGradient(0, 110, 720, 400)
        for stop, value, alpha in ((0, accent, 160), (.5, base, 36), (1, glow_b, 130)):
            reflection = QColor(value)
            reflection.setAlpha(alpha)
            gleam.setColorAt(stop, reflection)
        painter.fillPath(ribbon, gleam)
        painter.end()

        scene = QGraphicsScene()
        item = scene.addPixmap(QPixmap.fromImage(image))
        effect = QGraphicsBlurEffect()
        effect.setBlurRadius({"realistic": 10, "natural": 20, "soft": 32}[self.texture])
        item.setGraphicsEffect(effect)
        blurred = image.copy()
        painter = QPainter(blurred)
        scene.render(painter, QRectF(image.rect()), QRectF(image.rect()))
        painter.end()
        self.backdrop, self.blurred = image, blurred
        return image, blurred

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.rect(), self.images()[0])


def glass_workspace(widget):
    parent = widget.parentWidget()
    while parent is not None and not isinstance(parent, GlassWorkspace):
        parent = parent.parentWidget()
    return parent


def motion_duration(widget, base):
    workspace = widget if isinstance(widget, GlassWorkspace) else glass_workspace(widget)
    if workspace is None:
        return base
    return max(1, round(base / workspace.motion_speed))


def paint_glass(widget, painter, workspace, radius, *, glow=0.0, point=None, active=False, pressed=False, bounds=None):
    rect = QRectF(widget.rect() if bounds is None else bounds).adjusted(.7, .7, -.7, -.7)
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.setRenderHints(QPainter.RenderHint.Antialiasing |
                           QPainter.RenderHint.SmoothPixmapTransform)
    painter.save()
    painter.setClipPath(path)
    origin = widget.mapTo(workspace, widget.rect().topLeft())
    backdrop = QRectF(-origin.x(), -origin.y(), workspace.width(), workspace.height())
    shift = {"realistic": 11, "natural": 5, "soft": 2}[workspace.texture]
    painter.drawImage(backdrop.adjusted(-shift, -shift, shift, shift), workspace.images()[1])
    alpha = {"realistic": 52, "natural": 86, "soft": 136}[workspace.texture]
    _, accent, _, _, base, paper = palette_colors(workspace.palette_name)
    tint = QColor(paper if workspace.light else base)
    tint.setAlpha(alpha + (30 if pressed else 0))
    painter.fillPath(path, tint)

    sheen = QLinearGradient(0, 0, rect.width() * .55, rect.height())
    sheen.setColorAt(0, QColor(255, 255, 255, 67 + int(glow * 25)))
    sheen.setColorAt(.38, QColor(255, 255, 255, 8))
    sheen.setColorAt(1, QColor(255, 255, 255, 0))
    painter.fillPath(path, sheen)
    if active or glow:
        color = QColor(accent)
        color.setAlpha(48 if active else int(glow * 32))
        painter.fillPath(path, color)
    if glow and point is not None:
        reflection = QRadialGradient(QPointF(point), max(52.0, rect.width() * .48))
        reflection.setColorAt(0, QColor(255, 255, 255, int(82 * glow)))
        reflection.setColorAt(1, QColor(255, 255, 255, 0))
        painter.fillPath(path, reflection)
    painter.restore()

    if workspace.light:
        outline = QColor("#365451" if active or glow else "#687680")
        painter.setPen(QPen(outline, 1.6 if active else 1.0))
        painter.drawPath(path)
        return
    edge = QLinearGradient(0, 0, rect.width() * .75, rect.height())
    edge.setColorAt(0, QColor(255, 255, 255, 222 if glow or active else 159))
    edge.setColorAt(.47, QColor(255, 255, 255, 45))
    edge.setColorAt(1, QColor(accent) if active or glow else QColor(205, 220, 250, 118))
    painter.setPen(QPen(QBrush(edge), 1.4 if active else 1.0))
    painter.drawPath(path)


def voice_action_icon():
    picture = QPixmap(128, 128)
    picture.fill(Qt.GlobalColor.transparent)
    with QPainter(picture) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#20283e"))
        painter.setPen(QPen(QColor("#b4d9fa"), 2))
        painter.drawRoundedRect(QRectF(4, 4, 120, 120), 28, 28)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#6288ae"), 2))
        painter.drawEllipse(QRectF(20, 20, 88, 88))
        painter.drawArc(QRectF(14, 14, 100, 100), 25 * 16, 85 * 16)
        painter.setPen(QPen(QColor("#a4e2ff"), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for index, half in enumerate((6, 12, 9, 19, 14, 24, 16, 19, 9, 12, 6)):
            x = 30 + index * 6.8
            painter.drawLine(QPointF(x, 64-half), QPointF(x, 64+half))
    return QIcon(picture)


class GlassPanel(QFrame):
    def paintEvent(self, event):
        workspace = glass_workspace(self)
        if workspace is None:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        paint_glass(self, painter, workspace, 22)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 21, 21)
        painter.setClipPath(clip)
        for control in self.findChildren(GlassButton):
            if not control.isVisible() or not control.isEnabled() or control.light_surface() is not self:
                continue
            strength = min(1.0, control.glow * .62 + abs(control.press_amount) * .65)
            if strength <= 0:
                continue
            center = QPointF(control.mapTo(self, control.rect().center()))
            radius = control.width() * .5 + 31
            light = QRadialGradient(center, radius)
            color = QColor(palette_colors(workspace.palette_name)[1])
            for stop, opacity in ((0, .65), (.45, .42), (.76, .18), (1, 0)):
                color.setAlphaF(opacity * strength)
                light.setColorAt(stop, color)
            painter.fillRect(QRectF(center.x() - radius, center.y() - radius,
                                    radius * 2, radius * 2), QBrush(light))


class GlassButton(QPushButton):
    def __init__(self, text):
        super().__init__(text)
        self.setMouseTracking(True)
        self.glow = 0.0
        self.pointer = QPointF()
        self.hover_animation = QVariantAnimation(self)
        self.hover_animation.setDuration(185)
        self.hover_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.hover_animation.valueChanged.connect(self.set_glow)
        self.press_motion = QVariantAnimation(self)
        self.press_motion.setDuration(360)
        self.press_motion.setStartValue(0.0)
        self.press_motion.setKeyValueAt(.19, 1.0)
        self.press_motion.setKeyValueAt(.49, -.60)
        self.press_motion.setKeyValueAt(.72, .20)
        self.press_motion.setKeyValueAt(.87, -.07)
        self.press_motion.setEndValue(0.0)
        self.press_amount = 0.0
        self.press_motion.valueChanged.connect(self.set_press_amount)
        self.pressed.connect(self.bounce)

    def sizeHint(self):
        hint = super().sizeHint()
        font = self.font()
        font.setWeight(font.Weight.DemiBold)
        from PySide6.QtGui import QFontMetrics
        width = QFontMetrics(font).horizontalAdvance(self.text())
        if not self.icon().isNull():
            width += self.iconSize().width() + 8
        hint.setWidth(max(hint.width(), width + 40))
        return hint

    def bounce(self):
        workspace = glass_workspace(self)
        if workspace is not None and not workspace.reduce_motion:
            self.press_motion.stop()
            self.press_motion.setDuration(motion_duration(self, 360))
            self.press_motion.start()

    def light_surface(self):
        parent = self.parentWidget()
        while parent is not None and not isinstance(parent, GlassPanel):
            parent = parent.parentWidget()
        return parent

    def repaint_light(self):
        self.update()
        surface = self.light_surface()
        if surface is not None:
            center = self.mapTo(surface, self.rect().center())
            radius = self.width() // 2 + 32
            surface.update(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)

    def set_press_amount(self, amount):
        self.press_amount = float(amount)
        self.repaint_light()

    def set_glow(self, value):
        self.glow = float(value)
        self.repaint_light()

    def animate_hover(self, end):
        self.hover_animation.stop()
        workspace = glass_workspace(self)
        if workspace is None or workspace.reduce_motion:
            self.set_glow(end)
            return
        self.hover_animation.setStartValue(self.glow)
        self.hover_animation.setEndValue(end)
        self.hover_animation.setDuration(motion_duration(self, 185))
        self.hover_animation.start()

    def enterEvent(self, event):
        self.pointer = event.position()
        self.animate_hover(1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.animate_hover(0.0)
        super().leaveEvent(event)

    def mouseMoveEvent(self, event):
        self.pointer = event.position()
        if self.glow:
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event):
        workspace = glass_workspace(self)
        if workspace is None:
            super().paintEvent(event)
            return
        painter = QPainter(self)
        role = self.property("role")
        active = self.isEnabled() and (self.isChecked() or role in {"primary", "record", "clarifyMic", "confirmMic"})
        motion = 0.0 if workspace.reduce_motion else self.press_amount
        painter.save()
        center = QRectF(self.rect()).center()
        painter.translate(center)
        painter.scale(1 + .055 * motion, 1 - .22 * motion)
        painter.translate(-center)
        paint_glass(self, painter, workspace, 13, active=active, pressed=self.isDown(),
                    glow=self.glow if self.isEnabled() else 0.0, point=self.pointer,
                    bounds=QRectF(self.rect()).adjusted(2, 3, -2, -3))
        option = QStyleOptionButton()
        self.initStyleOption(option)
        if self.hasFocus():
            focus = QColor("#234960" if workspace.light else palette_colors(workspace.palette_name)[1])
            painter.setPen(QPen(focus, 1.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 11, 11)
        text_color = QColor("#172535" if workspace.light else "#f3f6fc")
        if not self.isEnabled():
            text_color.setAlpha(145)
        painter.setPen(text_color)
        contents = self.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, self)
        if contents.isEmpty():
            contents = self.rect()
        contents = contents.adjusted(2, 0, -2, 0)
        font = self.font()
        font.setWeight(font.Weight.DemiBold)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        caption = metrics.elidedText(self.text(), Qt.TextElideMode.ElideRight,
                                    max(1, contents.width() - (self.iconSize().width() + 8 if not self.icon().isNull() else 0)))
        width = metrics.horizontalAdvance(caption)
        if not self.icon().isNull():
            width += self.iconSize().width() + 8
        x = contents.left() if role in {"nav", "shortcut"} else contents.center().x() - width // 2
        if not self.icon().isNull():
            icon = self.icon().pixmap(self.iconSize(), QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled)
            icon_y = contents.center().y() - self.iconSize().height() // 2
            painter.save()
            center = QPointF(x + self.iconSize().width() / 2, icon_y + self.iconSize().height() / 2)
            painter.translate(center)
            painter.scale(1 + motion * .045, 1 - motion * .055)
            painter.translate(-center)
            painter.drawPixmap(x, icon_y, icon)
            painter.restore()
            x += self.iconSize().width() + 8
        painter.drawText(x, contents.center().y() + (metrics.ascent() - metrics.descent()) // 2, caption)
        painter.restore()


class GlassComboBox(QComboBox):
    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        area = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option,
            QStyle.SubControl.SC_ComboBoxArrow, self)
        center = QRectF(area).center()
        workspace = glass_workspace(self)
        color = "#345463" if workspace and workspace.light else palette_colors(workspace.palette_name if workspace else "ocean")[1]
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(color), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            direction = -1 if self.view().isVisible() else 1
            arrow = QPainterPath(center + QPointF(-4, -2 * direction))
            arrow.lineTo(center + QPointF(0, 2 * direction))
            arrow.lineTo(center + QPointF(4, -2 * direction))
            painter.drawPath(arrow)


class GlassTabBar(QTabBar):
    def __init__(self):
        super().__init__()
        self.setExpanding(False)
        self.pill = QRectF()
        self.motion = QVariantAnimation(self)
        self.motion.setDuration(230)
        self.motion.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.motion.valueChanged.connect(self.move_pill)
        self.currentChanged.connect(self.slide_to_tab)

    def move_pill(self, value):
        self.pill = value
        self.update()

    def slide_to_tab(self, index):
        self.motion.stop()
        target = QRectF(self.tabRect(index))
        workspace = glass_workspace(self)
        if self.pill.isEmpty() or workspace is None or workspace.reduce_motion:
            self.move_pill(target)
        else:
            self.motion.setStartValue(self.pill)
            self.motion.setEndValue(target)
            self.motion.setDuration(motion_duration(self, 230))
            self.motion.start()

    def paintEvent(self, event):
        workspace = glass_workspace(self)
        if workspace is None:
            super().paintEvent(event)
            return
        with QPainter(self) as painter:
            for index in range(self.count()):
                bounds = QRectF(self.tabRect(index)).adjusted(1, 1, -4, -3)
                paint_glass(self, painter, workspace, 13, bounds=bounds)
            target = QRectF(self.tabRect(self.currentIndex()))
            if self.motion.state() != QVariantAnimation.State.Running or workspace.reduce_motion:
                self.pill = target
            if not self.pill.isEmpty():
                paint_glass(self, painter, workspace, 13, active=True,
                            bounds=self.pill.adjusted(1, 1, -4, -3))
            for index in range(self.count()):
                option = QStyleOptionTab()
                self.initStyleOption(option, index)
                self.style().drawControl(QStyle.ControlElement.CE_TabBarTabLabel, option, painter, self)


class GlassTabs(QTabWidget):
    def __init__(self):
        super().__init__(objectName="permissionTabs")
        self.setTabBar(GlassTabBar())


def panel(role="panel", *, spacing=12, margin=20):
    frame = GlassPanel()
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
        self.animation.setDuration(motion_duration(self, 175))
        self.animation.start()

    def paintEvent(self, event):
        track = QRectF(2, 3, 59, 25)
        position = self.position
        workspace = glass_workspace(self)
        light = workspace is not None and workspace.light
        accent = QColor(palette_colors(workspace.palette_name if workspace else "ocean")[1])
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if workspace is not None:
                paint_glass(self, painter, workspace, 12.5, bounds=track,
                            active=self.hasFocus(), glow=.4 if self.underMouse() else 0)
            else:
                painter.setPen(QPen(QColor("#7d8794"), 1))
                painter.setBrush(QColor("#343b45"))
                painter.drawRoundedRect(track, 12.5, 12.5)

            accent.setAlpha(int(position * 155))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawRoundedRect(track.adjusted(1, 1, -1, -1), 12, 12)
            stretch = 3 * math.sin(math.pi * position) if not self.reduce_motion() else 0
            thumb = QRectF(6 + 30 * position - stretch / 2, 7, 20 + stretch, 17)
            lens = QLinearGradient(thumb.topLeft(), thumb.bottomRight())
            lens.setColorAt(0, QColor(255, 255, 255, 247))
            lens.setColorAt(.55, QColor(239, 248, 255, 205))
            lens.setColorAt(1, QColor(160, 183, 204, 170))
            painter.setBrush(lens)
            painter.setPen(QPen(QColor(255, 255, 255, 180), 1))
            painter.drawRoundedRect(thumb, 8, 8)
            painter.setPen(QColor("#243143" if light else "#f4f7fb"))
            area = QRectF(7 if self.isChecked() else 29, 4, 25, 23)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self.toolTip())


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

    def __init__(self, *, compact=False):
        super().__init__()
        self.level = 0.0
        self.phase = 0.0
        self.active = False
        self.busy = False
        self.animation_timer = QTimer(self)
        self.animation_timer.setInterval(33)
        self.animation_timer.timeout.connect(self.advance)
        self.reduce_motion = False
        self.setMinimumSize(176, 168)
        self.setMaximumWidth(300)
        if compact:
            self.setFixedSize(58, 48)

    def sizeHint(self):
        return QSize(275, 216)

    def set_busy(self, busy):
        self.busy = busy
        if busy and not self.reduce_motion and self.isVisible():
            self.animation_timer.start()
        else:
            self.animation_timer.stop()
        self.update()

    def advance(self):
        if self.reduce_motion or not self.isVisible():
            self.animation_timer.stop()
            return
        workspace = glass_workspace(self)
        self.phase = (self.phase + .095 * (workspace.motion_speed if workspace else 1)) % (2 * math.pi)
        self.update()

    def set_meter(self, active, level=0.0):
        self.active = active
        self.level = level
        if active and not self.reduce_motion:
            self.phase += 0.18
        elif not active:
            self.phase = 0
        self.update()

    def paintEvent(self, event):
        workspace = glass_workspace(self)
        color = QColor(palette_colors(workspace.palette_name if workspace else "ocean")[1])

        def accent(alpha):
            result = QColor(color)
            result.setAlpha(alpha)
            return result

        center = QPointF(self.width() * 0.52, self.height() * 0.50)
        radius = min(self.width(), self.height()) * 0.43
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            halo = QRadialGradient(center, radius * 1.45)
            halo.setColorAt(0.0, accent(46 if self.active else 22))
            halo.setColorAt(1.0, accent(0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(halo)
            painter.drawEllipse(center, radius * 1.45, radius * 1.45)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for scale, alpha in ((1.0, 38), (0.82, 32), (0.65, 44)):
                painter.setPen(QPen(accent(alpha), 1.0))
                painter.drawEllipse(center, radius * scale, radius * scale)
            painter.setPen(QPen(accent(190 if self.active else 105), 1.7))
            angle = math.degrees(self.phase) if self.busy and not self.reduce_motion else (36 * math.sin(self.phase) if self.active and not self.reduce_motion else 0)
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
                painter.setPen(QPen(accent(opacity), 2.6,
                                    Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(x, center.y() - height), QPointF(x, center.y() + height))

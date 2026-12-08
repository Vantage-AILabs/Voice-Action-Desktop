"""Customer-facing Qt window. All command authority stays in DesktopService."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
from time import monotonic

from PySide6.QtCore import (
    QEasingCurve, QEvent, QLockFile, QPropertyAnimation, QSize, Qt, QTimer, QUrl, Signal, Slot,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtGui import QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QKeySequenceEdit, QLineEdit,
    QMainWindow, QMenu, QPlainTextEdit, QScrollArea, QSizePolicy, QStackedWidget, QSystemTrayIcon, QVBoxLayout, QWidget,
)

from src.integration.windows_apps import build_registry, save_registry
from src.nlu.unified_runtime import normalize_v3_daily_mode
from .customer_audio import VoiceCapture, transcribe_capture
from .customer_pages import ModelsPage, PermissionsPage, SettingsPage, USER_ROLE, add_item, choice_list, row
from .customer_speech import SpokenPrompts
from .customer_style import ORANGE, GlassPanel, GlassWorkspace, VoiceVisual, appearance_style, button, glyph, label, motion_duration, palette_colors, panel, voice_action_icon
from .models import Models
from .service import DesktopService
from .workspace import safe_name


class CustomerWindow(QMainWindow):
    progress_stage = Signal(str)
    job_completed = Signal(object, object)

    def __init__(self, settings_path, *, capture_factory=VoiceCapture, autoload=True):
        super().__init__()
        self.settings_path = settings_path
        self.secondary_instance = False
        if autoload:
            self.setup_single_instance()
            if self.secondary_instance:
                QTimer.singleShot(0, QApplication.instance().quit)
                return
        self.config = {"apps": build_registry([]), "roots": [], "models": {}}
        if settings_path.is_file():
            self.config.update(json.loads(settings_path.read_text(encoding="utf-8-sig")))
        for key, value in (("theme", "dark"), ("glass_texture", "realistic"), ("color_palette", "ember")):
            self.config.setdefault(key, value)
        self.config["nlu_mode"] = normalize_v3_daily_mode(self.config.get("nlu_mode", "distilbert_only"))
        shortcut = self.config.get("microphone_shortcut", "F8")
        self.microphone_shortcut = QKeySequence.fromString(
            shortcut if isinstance(shortcut, str) else "F8", QKeySequence.SequenceFormat.PortableText)
        if not self.valid_microphone_shortcut(self.microphone_shortcut):
            self.microphone_shortcut = QKeySequence("F8")
        self.capture_factory = capture_factory
        self.capture = None
        self.confirmation_prompt_deadline = None
        self.voice_confirmation_started = None
        self.voice_confirmation_last_speech = None
        self.command_recording_started = None
        self.command_last_speech = None
        self.speech = SpokenPrompts()
        self.voice_prompt = None
        self.ptt_held = False
        self.recording_purpose = "command"
        self.focus_generation = 0
        self.daily, self.lab = Models(), Models()
        self.qwen_failed = False
        self.service = DesktopService(self.daily, self.config, progress=self.progress_stage.emit)
        self.progress_stage.connect(self.set_job_stage, Qt.ConnectionType.QueuedConnection)
        self.job_completed.connect(self.job_finished, Qt.ConnectionType.QueuedConnection)
        # Keep model loading and inference on one Python-managed thread.
        # Qt pool threads use transient Python thread state between runnables.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-models")
        self.working = False
        self.review = None
        self.last_details = {}
        self.animation = None
        self.animation_view = None
        self._close_when_idle = False
        self.reset_pending = False
        self.setWindowTitle("Voice Action - 1.0.5")
        self.resize(1220, 830)
        self.setMinimumSize(860, 620)
        self.apply_appearance()
        self.setWindowIcon(voice_action_icon())
        self._build()
        self.meter = QTimer(self)
        self.meter.setInterval(40)
        self.meter.timeout.connect(self.update_meter)
        self.progress_timer = QTimer(self)
        self.progress_timer.setInterval(250)
        self.progress_timer.timeout.connect(self.render_job_progress)
        self.update_availability()
        self.update_microphone_control()
        QApplication.instance().installEventFilter(self)
        self.quit_requested = False
        self.model_tray = self.create_model_tray()
        if autoload and any(spec.get("path") for spec in self.config["models"].values()):
            QTimer.singleShot(0, lambda: self.load_models(startup=True))

    def _build(self):
        shell = self.glass_workspace = GlassWorkspace()
        self.apply_appearance()
        self.setCentralWidget(shell)
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)
        navigation = GlassPanel()
        navigation.setProperty("role", "panel")
        navigation.setFixedWidth(207)
        sidebar = QVBoxLayout(navigation)
        sidebar.setContentsMargins(16, 26, 16, 18)
        sidebar.setSpacing(6)
        mark = self.brand_mark = label()
        mark.setPixmap(glyph("brand", self.accent_color()).pixmap(21, 21))
        sidebar.addLayout(row(mark, label("Voice Action", "brand")))
        sidebar.addSpacing(30)
        self.nav = QButtonGroup(self)
        labels = ("Assistant", "Permissions", "Models", "Settings", "About")
        for i, (title, icon) in enumerate(zip(labels, ("voice", "permissions", "models", "settings", "about"))):
            control = button(title, "nav")
            control.setCheckable(True)
            if icon != "about":
                control.setIcon(glyph(icon))
            control.setIconSize(QSize(19, 19))
            self.nav.addButton(control, i)
            sidebar.addWidget(control)
        self.nav.button(0).setChecked(True)
        self.nav.idClicked.connect(self.navigate)
        sidebar.addStretch(1)
        self.ready_label = label("", "caption", wrap=True)
        sidebar.addWidget(self.ready_label)
        self.qwen_switch = button("Switch to DistilBERT")
        self.qwen_switch.clicked.connect(self.switch_to_distilbert)
        sidebar.addWidget(self.qwen_switch)
        layout.addWidget(navigation)
        workspace = QWidget(objectName="assistantContent")
        column = QVBoxLayout(workspace)
        column.setContentsMargins(11, 12, 11, 8)
        column.setSpacing(13)
        header = QHBoxLayout()
        self.title = label("Assistant", "title")
        status_glass = GlassPanel()
        status_row = QHBoxLayout(status_glass)
        status_row.setContentsMargins(12, 4, 12, 4)
        dot = label("●")
        dot.setStyleSheet("color: #63c9a2; font-size: 11px;")
        status_row.addWidget(dot)
        self.state = label("On-device", "caption")
        status_row.addWidget(self.state)
        header.addWidget(self.title)
        header.addStretch()
        self.reset_button = button("↻")
        self.reset_button.setAccessibleName("Start over")
        self.reset_button.setToolTip("Clear the current command and start over")
        self.reset_button.clicked.connect(self.reset_session)
        self.reset_button.setFixedWidth(54)
        header.addWidget(self.reset_button)
        header.addWidget(status_glass, alignment=Qt.AlignmentFlag.AlignVCenter)
        column.addLayout(header)
        self.reply_guide = label("", "caption", wrap=True)
        self.reply_guide.setAccessibleName("What to say next")
        self.reply_guide.hide()
        column.addWidget(self.reply_guide, alignment=Qt.AlignmentFlag.AlignRight)
        self.stack = QStackedWidget()
        self.assistant = self._assistant_page()
        self.permissions = PermissionsPage(self)
        self.models_page = ModelsPage(self)
        self.preferences = SettingsPage(self)
        self.pages = (self.assistant, self.permissions, self.models_page, self.preferences, self.about_page())
        for i, page in enumerate(self.pages):
            scroll = QScrollArea(widgetResizable=True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page.setObjectName("body")
            scroll.setWidget(page)
            scroll.verticalScrollBar().valueChanged.connect(lambda _, page=page: page.update())
            self.stack.addWidget(scroll)
        self.titles = labels
        column.addWidget(self.stack, 1)
        self.review_bar, self.review_controls = panel(margin=8)
        self.review_bar_ready = False
        self.review_bar.hide()
        column.addWidget(self.review_bar)
        self.status_card, _ = panel(margin=0)
        footer = QHBoxLayout()
        footer.setContentsMargins(10, 4, 15, 4)
        self.status_visual = VoiceVisual(compact=True)
        self.status_visual.reduce_motion = self.config.get("reduce_motion") is True
        footer.addWidget(self.status_visual)
        self.status = label("", wrap=True)
        self.status.setAccessibleName("Local processing status")
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        footer.addWidget(self.status, 1)
        self.status_card.layout().addLayout(footer)
        column.addWidget(self.status_card)
        self.status_card.hide()
        layout.addWidget(workspace, 1)

    def about_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        card, content = panel(margin=18)
        layout.addWidget(card)
        layout.addStretch(1)
        content.addWidget(label("Voice Action", "heading"))
        content.addWidget(label(
            "Voice Action helps you use Windows with spoken or typed English commands. "
            "You can find files, open approved apps, and review file actions before they run.",
            wrap=True))
        guide_toggle = button("How to use Voice Action")
        guide_toggle.setCheckable(True)
        content.addWidget(guide_toggle)
        guide = QWidget()
        steps = QVBoxLayout(guide)
        for title, explanation in (
            ("1. Check your setup", "In Models, check that the models needed for your command show Loaded. "
             "If they do not, choose Load saved models and wait for the status."),
            ("2. Choose what Voice Action can access", "In Permissions, use Applications to discover and approve "
             "individual apps. Use Workspace folders to approve a folder before searching or working with its files."),
            ("3. Give an English command", "In Assistant, type Find report.txt and choose Review command. "
             f"For voice, hold {self.shortcut_text()} while the window is focused, speak, and release. "
             "You can also choose Start recording. Quick commands put editable examples in the command field."),
            ("4. Review the action", "Check the app name, file, or destination before running the action. "
             "If a confirmation code appears, copy it to the confirmation field. Choose Run reviewed action to "
             "continue or Cancel to stop. Use Speak confirmation when you want to answer aloud."),
            ("5. Read the result or start again", "In search results, select a file to copy its path or open its "
             "folder. If nothing matches, edit the search text and try again. Use Start over to clear the current command."),
            ("6. Dock the window or exit", "The window close button can hide Voice Action in the Windows notification "
             "area. Use the shortcut or tray icon to return. Use Quit and unload models in the tray menu to fully exit."),
            ("7. Adjust the appearance", "In Settings, use Appearance for colors and Reduce motion. Use Developer "
             "options to change animation speed and try the preview button."),
        ):
            steps.addWidget(label(title, "heading"))
            steps.addWidget(label(explanation, wrap=True))
        guide.hide()
        content.addWidget(guide)
        def toggle_guide(expanded):
            guide.setVisible(expanded)
            guide_toggle.setText("Hide guide" if expanded else "How to use Voice Action")
        guide_toggle.toggled.connect(toggle_guide)
        version = label("1.0.5  ·  Windows desktop", "caption")
        content.addWidget(version)
        diagnostics = button("Local diagnostics")
        diagnostics.clicked.connect(self.show_local_diagnostics)
        content.addWidget(diagnostics, alignment=Qt.AlignmentFlag.AlignLeft)
        return page

    def show_local_diagnostics(self):
        from PySide6.QtWidgets import QDialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Local diagnostics")
        dialog.resize(460, 270)
        layout = QVBoxLayout(dialog)
        lines = ["Voice Action | 1.0.5"]
        for name in ("whisper", "distilbert", "qwen", "verifier"):
            state = ("Loaded" if name in self.daily.loaded else
                     "Load failed" if name in self.daily.errors else "Not loaded")
            lines.append(f"{name}: {state}")
        report = QPlainTextEdit()
        report.setPlainText(chr(10).join(lines))
        report.setReadOnly(True)
        layout.addWidget(report)
        close = button("Close")
        close.clicked.connect(dialog.accept)
        layout.addLayout(row(close))
        dialog.exec()

    def _assistant_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        hero, hero_outer = panel("hero", margin=16)
        hero.setMinimumHeight(176)
        hero_line = QHBoxLayout()
        hero_line.setSpacing(12)
        hero_outer.addLayout(hero_line)
        content = QVBoxLayout()
        content.setSpacing(10)
        content.addStretch()
        self.voice_title = label("Speak a command", "heroTitle", wrap=True)
        self.voice_hint = label("Hold F8 to talk, or click Start and speak.", "muted", wrap=True)
        content.addWidget(self.voice_title)
        content.addWidget(self.voice_hint)
        content.addSpacing(4)
        self.record_button = button("Start recording", "record")
        self.record_button.setIcon(glyph("mic", self.accent_color()))
        self.record_button.setMinimumHeight(45)
        self.record_button.clicked.connect(self.toggle_recording)
        self.clock_label = label("", "clock")
        self.clock_label.setVisible(False)
        self.discard_button = button("Discard")
        self.discard_button.clicked.connect(lambda: self.stop_recording(discard=True))
        self.discard_button.hide()
        content.addLayout(row(self.record_button, self.clock_label, self.discard_button))
        content.addStretch()
        hero_line.addLayout(content, 1)
        self.visual = VoiceVisual()
        self.visual.reduce_motion = self.config.get("reduce_motion") is True
        hero_line.addWidget(self.visual)
        composer_box = hero_outer
        composer_box.addWidget(label("Type a command", "heading"))
        field_row = QHBoxLayout()
        self.command = QLineEdit(placeholderText="Enter a command in English")
        self.command.setAccessibleName("Command text")
        self.command.returnPressed.connect(self.prepare_command)
        self.command.textEdited.connect(self.invalidate_active_command)
        self.command.textChanged.connect(self.update_command_button)
        self.prepare_button = button("Review command", "primary")
        self.prepare_button.clicked.connect(self.prepare_command)
        field_row.addWidget(self.command, 1)
        field_row.addWidget(self.prepare_button)
        composer_box.addLayout(field_row)
        layout.addWidget(hero)
        self.examples, examples_box = panel()
        examples_box.addWidget(label("Quick commands", "heading"))
        examples = QGridLayout()
        examples.setSpacing(10)
        self.example_buttons = []
        for index, (title, template, icon) in enumerate((
            ("Find a file", "Find report.txt", "file"),
            ("Open an application", "Open Calculator", "apps"),
            ("Create a folder", "Create a folder Archive in Reports", "folder"),
            ("Copy a file", "Copy report.txt to Inbox", "file"),
            ("Move a file", "Move report.txt to Inbox", "folder"),
            ("Rename a file", "Rename report.txt to summary.txt", "file"),
        )):
            shortcut = button(title, "shortcut")
            shortcut.setToolTip(template)
            shortcut.setProperty("glyph_name", icon)
            shortcut.setIcon(glyph(icon, self.accent_color()))
            shortcut.setIconSize(QSize(19, 19))
            shortcut.clicked.connect(lambda _, text=template: self.fill_example(text))
            self.example_buttons.append(shortcut)
            examples.addWidget(shortcut, index // 3, index % 3)
            examples.setColumnStretch(index % 3, 1)
        examples_box.addLayout(examples)
        self.action_panel, self.action_box = panel()
        self.action_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.action_panel)
        layout.addWidget(self.examples)
        self.action_panel.hide()
        layout.addStretch(1)
        return page

    def fill_example(self, text):
        self.invalidate_active_command()
        self.command.setText(text)
        self.command.setFocus()
        self.command.selectAll()

    def navigate(self, index):
        self.title.setText(self.titles[index])
        self.nav.button(index).setChecked(True)
        self.stack.setCurrentIndex(index)
        self.reset_button.setVisible(index == 0)
        self.reply_guide.setVisible(index == 0 and bool(self.reply_guide.text()))
        self.review_bar.setVisible(index == 0 and self.review_bar_ready)
        if not self.working and self.capture is None:
            self.notice("Ready for a command." if index == 0 else "")
        self.visual.set_busy(self.working)
        self.animate_surface(self.stack.currentWidget().viewport())

    def animate_surface(self, widget):
        if self.animation is not None:
            self.animation.stop()
            self.finish_transition()
        if self.config.get("reduce_motion") is True:
            return
        self.animation_view = widget
        fade = QGraphicsOpacityEffect(self.animation_view)
        self.animation_view.setGraphicsEffect(fade)
        self.animation = QPropertyAnimation(fade, b"opacity", self)
        self.animation.setDuration(motion_duration(widget, 160))
        self.animation.setStartValue(0.72)
        self.animation.setEndValue(1.0)
        self.animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.animation.finished.connect(self.finish_transition)
        self.animation.start()

    def finish_transition(self):
        animation, self.animation = self.animation, None
        if animation is not None:
            self.animation_view.setGraphicsEffect(None)
            animation.deleteLater()

    def notice(self, text, *, error=False):
        light = self.config.get("theme") == "light"
        error_color = "#8b2520" if light else "#ffc09b"
        self.status.setStyleSheet(f"color: {error_color};" if error else "")
        if error:
            text = f"Error: {text}"
        self.status.setText(text)
        self.status_card.setVisible(bool(text))

    def accent_color(self):
        return palette_colors(self.config.get("color_palette", "ember"))[1]

    def apply_appearance(self):
        theme = self.config.get("theme")
        texture = self.config.get("glass_texture")
        palette = self.config.get("color_palette", "ember")
        self.setStyleSheet(appearance_style(theme, texture, palette))
        if hasattr(self, "glass_workspace"):
            self.glass_workspace.set_appearance(
                theme, texture, palette, self.config.get("reduce_motion") is True,
                self.config.get("motion_speed", 1.0))
        if hasattr(self, "brand_mark"):
            self.brand_mark.setPixmap(glyph("brand", self.accent_color()).pixmap(21, 21))
        for shortcut in getattr(self, "example_buttons", ()):
            shortcut.setIcon(glyph(shortcut.property("glyph_name"), self.accent_color()))
        if hasattr(self, "record_button"):
            self.record_button.setIcon(glyph("stop" if self.capture is not None else "mic",
                                             self.accent_color()))

    def update_settings(self, **changes):
        updated = {**self.config, **changes}
        save_registry(updated, self.settings_path)
        if set(changes) - {"reduce_motion", "theme", "glass_texture", "color_palette", "motion_speed"}:
            self.invalidate_active_command()
        self.config.update(changes)
        if {"reduce_motion", "theme", "glass_texture", "color_palette", "motion_speed"} & changes.keys():
            self.apply_appearance()
        self.visual.reduce_motion = self.config.get("reduce_motion") is True
        self.visual.update()
        self.status_visual.reduce_motion = self.visual.reduce_motion
        self.status_visual.set_busy(self.working)
        self.update_availability()

    def commands_ready(self):
        nlu = {"qwen_only": "qwen", "distilbert_only": "distilbert"}.get(self.config["nlu_mode"])
        if nlu is None:
            ready = any(name in self.daily.loaded for name in ("qwen", "distilbert"))
        else:
            configured_qwen = nlu == "qwen" and not self.qwen_failed and self.config["models"].get("qwen", {}).get("path")
            ready = bool(nlu in self.daily.loaded or configured_qwen) and "verifier" in self.daily.loaded
        return ready

    def update_availability(self):
        ready = self.commands_ready()
        microphone = "whisper" in self.daily.loaded
        qwen = self.config["nlu_mode"] == "qwen_only"
        self.qwen_switch.setVisible(qwen and ("qwen" not in self.daily.loaded or self.qwen_failed))
        self.qwen_switch.setEnabled(not self.working and self.capture is None)
        message = "Models ready" if ready else "Configure local models in Models"
        self.ready_label.setText("Qwen loads on the first command" if ready and qwen and "qwen" not in self.daily.loaded else message)
        self.update_command_button()
        self.command.setEnabled(not self.working and self.capture is None)
        for control in self.example_buttons:
            control.setEnabled(not self.working and self.capture is None)
        self.record_button.setEnabled(not self.working)
        self.record_button.setToolTip("" if microphone else "Load the Whisper release in Models.")
        self.action_panel.setEnabled(not self.working and self.capture is None)
        self.review_bar.setEnabled(not self.working and self.capture is None)
        for index, page in enumerate(self.pages[1:], 1):
            self.nav.button(index).setEnabled(self.capture is None)
            page.setEnabled(not self.working and self.capture is None)
        self.models_page.refresh_status()

    def update_command_button(self, *_):
        ready = self.commands_ready()
        self.prepare_button.setEnabled(ready and bool(self.command.text().strip()) and
                                       not self.working and self.capture is None)
        self.prepare_button.setToolTip("" if ready else "Load the required models in Models.")

    def run_job(self, message, operation, on_success):
        if self.quit_requested or self.working or self.capture is not None:
            return
        self.working = True
        self.job_started_at = monotonic()
        self.set_job_stage(message)
        self.status_visual.set_busy(True)
        self.progress_timer.start()
        self.visual.set_busy(True)
        self.state.setText("Working locally")
        self.update_availability()
        self.on_success = on_success
        try:
            self.pool.submit(self.run_in_background, operation)
        except RuntimeError:
            self.job_finished(None, "Could not start processing. Restart Voice Action and try again.")

    def run_in_background(self, operation):
        try:
            result = operation()
        except Exception as exc:
            self.job_completed.emit(None, str(exc) or type(exc).__name__)
        else:
            self.job_completed.emit(result, None)

    @Slot(str)
    def set_job_stage(self, message):
        if self.working:
            self.job_stage = message.rstrip("…")
            self.render_job_progress()

    def render_job_progress(self):
        elapsed = int(monotonic() - self.job_started_at)
        self.notice(f"{self.job_stage}…  {elapsed}s")

    @Slot(object, object)
    def job_finished(self, data, error):
        self.working = False
        self.progress_timer.stop()
        self.visual.set_busy(False)
        self.status_visual.set_busy(False)
        self.state.setText("On-device")
        self.update_availability()
        if self._close_when_idle:
            self.close()
            return
        callback, self.on_success = self.on_success, None
        if self.reset_pending:
            self.finish_reset()
            return
        if error:
            self.notice(error, error=True)
            return
        self.notice("Ready.")
        try:
            callback(data)
        except (OSError, ValueError) as exc:
            self.notice(str(exc), error=True)

    def load_models(self, component=None, *, startup=False):
        self.invalidate_active_command()
        specs = deepcopy(self.config["models"])

        def load():
            self.lab.unload()
            results = {}
            for name in ("whisper", "qwen", "distilbert", "verifier"):
                if (startup and name == "qwen") or (component is not None and name != component):
                    continue
                desired = specs.get(name, {})
                current = {k: v for k, v in self.daily.specs.get(name, {}).items() if k != "export_metadata"}
                if not desired.get("path"):
                    if name in self.daily.loaded:
                        self.daily.unload(name)
                    continue
                if component == name or name not in self.daily.loaded or current != desired:
                    self.progress_stage.emit(f"Loading {name} model")
                    try:
                        results[name] = self.daily.load(name, specs[name])
                    except Exception as exc:
                        results[name] = {"status": "failed", "detail": str(exc)}
            return results

        def done(results):
            if "qwen" in results:
                self.qwen_failed = results["qwen"]["status"] == "failed"
                self.update_availability()
            self.models_page.show_output(results)
            loaded = len(self.daily.loaded)
            failed = sum(item.get("status") == "failed" for item in results.values())
            if failed:
                self.notice(f"{loaded} models loaded, {failed} failed. See Models for details.", error=True)
            elif loaded:
                self.notice(f"{loaded} local models loaded.")
            else:
                self.notice("Choose local releases in Models to get started.")

        self.run_job("Loading configured local models…", load, done)

    def invalidate_active_command(self, *_):
        if self.working or self.capture is not None:
            return
        self.service.cancel()
        self.review = None
        self.set_voice_prompt(None)
        self.action_panel.hide()
        self.clear_review_controls()
        self.examples.show()

    def reset_session(self):
        self.reset_pending = True
        if self.capture is not None:
            self.stop_recording(discard=True)
        if self.working:
            self.notice("The current operation is finishing. Starting over next.")
        else:
            self.finish_reset()

    def finish_reset(self):
        self.reset_pending = False
        self.invalidate_active_command()
        self.confirmation_prompt_deadline = None
        self.last_details = {}
        self.command.clear()
        self.navigate(0)
        self.stack.currentWidget().verticalScrollBar().setValue(0)
        self.command.setFocus()
        self.notice("Ready for a new command.")

    def switch_to_distilbert(self):
        self.preferences.mode.setCurrentIndex(self.preferences.mode.findData("distilbert_only"))
        if self.config["nlu_mode"] == "distilbert_only" and "distilbert" not in self.daily.loaded:
            self.load_models("distilbert")

    def prepare_with_selected_model(self, **command):
        if self.config["nlu_mode"] == "qwen_only" and "qwen" not in self.daily.loaded:
            spec = self.config["models"].get("qwen", {})
            if not spec.get("path"):
                return {"qwen_unavailable": True, "reason": "Qwen weights are not configured."}
            self.progress_stage.emit("Loading Qwen")
            try:
                self.daily.load("qwen", spec)
            except Exception:
                return {"qwen_unavailable": True, "reason": self.daily.errors["qwen"]}
        return self.service.prepare(**command)

    def prepare_command(self):
        if not self.commands_ready():
            self.notice("Load the required models in Models.", error=True)
            return
        command = self.command.text().strip()
        if command and not self.working and self.capture is None:
            self.invalidate_active_command()
            self.run_job("Interpreting command…", lambda: self.prepare_with_selected_model(text=command), self.show_response)

    @staticmethod
    def valid_microphone_shortcut(sequence):
        if sequence.count() != 1:
            return False
        combo = sequence[0]
        key, modifiers = combo.key(), combo.keyboardModifiers()
        if key in {Qt.Key.Key_unknown, Qt.Key.Key_Control, Qt.Key.Key_Shift,
                   Qt.Key.Key_Alt, Qt.Key.Key_Meta, Qt.Key.Key_Escape, Qt.Key.Key_Tab}:
            return False
        if key == Qt.Key.Key_F4 and modifiers & Qt.KeyboardModifier.AltModifier:
            return False
        function = Qt.Key.Key_F2 <= key <= Qt.Key.Key_F12
        modifier = modifiers & (Qt.KeyboardModifier.ControlModifier |
                                Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)
        return bool(function or modifier)

    def save_microphone_shortcut(self, sequence):
        if not self.valid_microphone_shortcut(sequence):
            raise ValueError("Choose one F2-F12 key or a key combination with Ctrl, Alt, or Win.")
        self.update_settings(microphone_shortcut=sequence.toString(QKeySequence.SequenceFormat.PortableText))
        self.microphone_shortcut = sequence
        self.update_microphone_control()

    def shortcut_text(self):
        return self.microphone_shortcut.toString(QKeySequence.SequenceFormat.NativeText)

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched is self and kind == QEvent.Type.WindowDeactivate:
            self.focus_generation += 1
        if (watched is self and kind == QEvent.Type.WindowDeactivate
                and (self.ptt_held or self.voice_confirmation_started is not None
                     or self.command_recording_started is not None)):
            self.stop_recording(discard=True)
        elif (kind in {QEvent.Type.KeyPress, QEvent.Type.KeyRelease}
              and isinstance(watched, QWidget) and QWidget.window(watched) is self):
            if isinstance(watched, QKeySequenceEdit) or isinstance(watched.parentWidget(), QKeySequenceEdit):
                return super().eventFilter(watched, event)
            combo = self.microphone_shortcut[0]
            if kind == QEvent.Type.KeyPress and event.keyCombination() == combo:
                if not event.isAutoRepeat() and self.capture is None:
                    self.start_recording()
                    self.ptt_held = self.capture is not None
                    if self.ptt_held and self.stack.currentIndex() != 0:
                        self.navigate(0)
                return True
            if kind == QEvent.Type.KeyRelease and self.ptt_held:
                modifier = {Qt.Key.Key_Control: Qt.KeyboardModifier.ControlModifier,
                            Qt.Key.Key_Shift: Qt.KeyboardModifier.ShiftModifier,
                            Qt.Key.Key_Alt: Qt.KeyboardModifier.AltModifier,
                            Qt.Key.Key_Meta: Qt.KeyboardModifier.MetaModifier}.get(
                                event.key(), Qt.KeyboardModifier.NoModifier)
                if event.key() == combo.key() or modifier & combo.keyboardModifiers():
                    if not event.isAutoRepeat():
                        self.stop_recording()
                    return True
        return super().eventFilter(watched, event)

    def stop_prompt(self):
        try:
            self.speech.stop()
            return True
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.notice(f"Could not stop spoken guidance. {exc}", error=True)
            return False

    def set_voice_prompt(self, purpose):
        self.confirmation_prompt_deadline = None
        self.set_reply_guide("")
        self.stop_prompt()
        self.voice_prompt = purpose
        self.update_microphone_control()

    def set_reply_guide(self, text):
        self.reply_guide.setText(text)
        self.reply_guide.setVisible(bool(text) and self.stack.currentIndex() == 0)

    def speak_prompt(self, text, *, manual=False):
        if not manual and self.config.get("spoken_prompts", True) is not True:
            return
        try:
            self.speech.speak(text)
        except (OSError, subprocess.TimeoutExpired):
            # The text prompt remains available if Windows speech is unavailable.
            pass

    def update_microphone_control(self):
        purpose = self.voice_prompt
        self.record_button.setProperty("role", {"answer": "clarifyMic", "confirm": "confirmMic"}.get(purpose, "record"))
        self.record_button.style().unpolish(self.record_button)
        self.record_button.style().polish(self.record_button)
        key = self.shortcut_text()
        title, hint, caption = {
            "answer": ("Waiting for your choice", f"Hold {key} and say an option number or the exact name.", "Speak your choice"),
            "conflict": ("Waiting for a new name", "Say the new name.", "Speak new name"),
            "confirm": ("Waiting for confirmation", f'Hold {key} and say “Yes” or “No”.', "Speak confirmation"),
        }.get(purpose, ("Speak a command", f"Hold {key} to talk, or click Start and speak.", "Start recording"))
        self.voice_title.setText(title)
        self.voice_hint.setText(hint)
        self.record_button.setText(caption)
        self.record_button.setIcon(glyph("mic", self.accent_color()))

    def toggle_recording(self):
        if self.capture is not None:
            self.stop_recording()
        else:
            self.start_recording(hands_free=True)

    def start_recording(self, *, answer=False, lab_check=False, hands_free=False):
        if self.working or self.capture is not None:
            return
        models = self.lab if lab_check else self.daily
        if "whisper" not in models.loaded:
            self.notice("Load Whisper in Models to use the microphone. You can also type a command.", error=True)
            return
        purpose = "lab" if lab_check else "answer" if answer else self.voice_prompt or "command"
        if purpose in {"command", "lab"}:
            self.invalidate_active_command()
        if not self.stop_prompt():
            return
        try:
            self.capture = self.capture_factory()
        except (OSError, RuntimeError) as exc:
            self.notice(str(exc), error=True)
            return
        self.recording_purpose = purpose
        self.endpoint_noise = 0.015
        self.endpoint_speech_started = None
        if hands_free and purpose == "command":
            self.command_recording_started = monotonic()
            self.command_last_speech = None
        if lab_check:
            self.navigate(0)
        self.state.setText("Microphone starting")
        titles = {"lab": "Microphone check", "answer": "Listening for your answer",
                  "confirm": "Listening for confirmation", "command": "Recording…"}
        self.voice_title.setText(titles[self.recording_purpose])
        self.voice_hint.setText(f"Release {self.shortcut_text()} or click Stop to finish this recording.")
        if self.command_recording_started is not None:
            self.voice_hint.setText("Speak your command. Recording stops automatically when you pause.")
        self.record_button.setText("Stop recording")
        self.record_button.setIcon(glyph("stop", self.accent_color()))
        self.clock_label.setText("00:00")
        self.clock_label.show()
        self.discard_button.show()
        self.meter.start()
        self.notice("Starting microphone…")
        self.update_availability()

    def speech_present(self, level, now, minimum):
        cutoff = min(.25, max(minimum, self.endpoint_noise * 2.6 + .012))
        if level < cutoff:
            self.endpoint_noise = .92 * self.endpoint_noise + .08 * level
            self.endpoint_speech_started = None
            return False
        if self.endpoint_speech_started is None:
            self.endpoint_speech_started = now
        return now - self.endpoint_speech_started >= .055

    def update_meter(self):
        capture = self.capture
        if capture is None:
            return
        if self.command_recording_started is not None and not capture.error:
            now = monotonic()
            started = capture.started_at if capture.started_at is not None else self.command_recording_started
            if capture.started_at is not None and self.speech_present(capture.level, now, .04):
                self.command_last_speech = now
            heard = self.command_last_speech
            if heard is None and now - started >= 10:
                self.stop_recording(discard=True)
                return
            if heard is not None and (now - heard >= 1.1 or now - started >= 30):
                self.stop_recording()
                return
        if self.voice_confirmation_started is not None and not capture.error:
            now = monotonic()
            if capture.started_at is None:
                if now - self.voice_confirmation_started >= 5:
                    self.stop_recording(discard=True)
                    return
            else:
                if self.speech_present(capture.level, now, .055):
                    self.voice_confirmation_last_speech = now
                heard = self.voice_confirmation_last_speech
                limit, pause = (5, 0.4) if self.recording_purpose == "confirm" else (10, 0.9)
                if now - capture.started_at >= limit or (heard is not None and now - heard >= pause):
                    self.stop_recording(discard=heard is None)
                    return
        if capture.error:
            self.stop_recording()
        elif capture.started_at is not None:
            seconds = max(0, int(monotonic() - capture.started_at))
            mins, seconds = divmod(seconds, 60)
            if self.state.text() != "Recording":
                self.state.setText("Recording")
                self.notice("Microphone is active.")
            clock = f"{mins:02d}:{seconds:02d}"
            if self.clock_label.text() != clock:
                self.clock_label.setText(clock)
            self.visual.set_meter(True, capture.level)

    def stop_recording(self, *, discard=False):
        capture, self.capture = self.capture, None
        if capture is None:
            return
        capture.request_stop()
        purpose = self.recording_purpose
        timed_confirmation = self.voice_confirmation_started is not None
        hands_free_command = self.command_recording_started is not None
        self.command_recording_started = None
        self.command_last_speech = None
        self.voice_confirmation_started = None
        self.voice_confirmation_last_speech = None
        self.ptt_held = False
        review_token = (self.review or {}).get("token")
        focus_generation = self.focus_generation
        self.meter.stop()
        self.visual.set_meter(False)
        self.update_microphone_control()
        self.clock_label.hide()
        self.discard_button.hide()

        def process():
            if discard:
                with capture.finish():
                    return None
            models = self.lab if purpose == "lab" else self.daily
            asr = transcribe_capture(capture, models)
            if asr.status != "ok" or purpose != "command":
                return asr, None
            return asr, self.prepare_with_selected_model(asr=asr)

        def done(result):
            if purpose == "lab":
                self.navigate(2)
            if discard:
                if timed_confirmation:
                    self.invalidate_active_command()
                    self.notice("Voice reply stopped. Start the command again.")
                elif hands_free_command:
                    self.notice("Recording stopped. Start again or type a command.")
                else:
                    self.notice("Recording discarded.")
                return
            asr, response = result
            if purpose == "lab":
                self.models_page.show_output({"status": asr.status, "transcript": asr.recognized_text,
                                              "duration_s": asr.audio_duration_s})
                self.notice("Microphone check complete.")
                return
            if purpose in {"confirm", "answer", "conflict"}:
                if focus_generation != self.focus_generation or (timed_confirmation and not self.isActiveWindow()):
                    self.invalidate_active_command()
                    self.notice("Voice reply cancelled when the window lost focus.")
                    return
                if asr.status != "ok":
                    self.notice("No answer detected. Try again or use the controls.")
                    return
                answer = asr.recognized_text.strip()
                if answer.casefold().rstrip(".!?") in {"no", "cancel"}:
                    self.invalidate_active_command()
                    self.notice("Action cancelled.")
                    return
                if purpose == "confirm":
                    if timed_confirmation and (asr.avg_logprob is None or asr.avg_logprob < -.65
                                               or asr.no_speech_prob is None or asr.no_speech_prob > .35):
                        self.notice("Voice confirmation was unclear. Try again or use the code.", error=True)
                    else:
                        self.confirm_from_voice(answer, review_token)
                    return
                if purpose == "answer":
                    self.run_job("Checking the answer…", lambda: self.service.answer_clarification(answer),
                                 lambda result: self.show_response(result, from_voice=True))
                    return
                name = answer
                try:
                    safe_name(name)
                except ValueError as exc:
                    self.notice(str(exc), error=True)
                    return
                self.run_job("Checking the revised destination.",
                             lambda: self.service.resolve_conflict(name),
                             lambda result: self.show_response(result, from_voice=True))
                return
            if not response:
                self.notice("No speech detected. Record again or type a command.", error=True)
                return
            if purpose == "command":
                self.command.setText(asr.recognized_text)
            if focus_generation != self.focus_generation:
                self.invalidate_active_command()
                return
            self.show_response(response, from_voice=True)

        self.run_job("Discarding recording…" if discard else "Transcribing locally…", process, done)

    def clear_review_controls(self):
        self.review_bar_ready = False
        self.review_bar.hide()
        while self.review_controls.count():
            self._dispose_item(self.review_controls.takeAt(0))

    def clear_action(self, heading):
        self.clear_review_controls()
        self.set_voice_prompt(None)
        while self.action_box.count():
            item = self.action_box.takeAt(0)
            self._dispose_item(item)
        self.action_panel.show()
        if self.stack.currentIndex() == 0:
            QTimer.singleShot(0, self.reveal_action)
        self.action_box.addWidget(label(heading, "heading"))

    def reveal_action(self):
        if self.stack.currentIndex() == 0 and self.action_panel.isVisible():
            self.stack.currentWidget().ensureWidgetVisible(self.action_panel, 12, 12)
            self.animate_surface(self.action_panel)

    def _dispose_item(self, item):
        widget = item.widget()
        if widget:
            widget.hide()
            widget.deleteLater()
        elif child := item.layout():
            while child.count():
                self._dispose_item(child.takeAt(0))
            child.deleteLater()

    def add_detail(self, text):
        widget = label(str(text), "muted", wrap=True)
        widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.action_box.addWidget(widget)

    def show_response(self, response, *, from_voice=False):
        if self.config["nlu_mode"] == "qwen_only":
            observed = response.get("observation") or {}
            self.qwen_failed = bool(response.get("qwen_unavailable"))
            if observed.get("pipeline_status") == "nlu_unavailable":
                self.qwen_failed = True
                response = {**response, "reason": "Qwen inference failed. Check technical details or switch to DistilBERT."}
            self.update_availability()
        self.review = response.get("review")
        self.last_details = {key: value for key, value in response.items() if key != "workspace_choices"}
        dialogue = response.get("dialogue") or {}
        if dialogue.get("status") == "awaiting_reply":
            self.show_clarification(response, dialogue, from_voice=from_voice)
        elif conflict := response.get("conflict"):
            self.show_conflict(conflict, from_voice=from_voice)
        elif self.review:
            if response.get("automatic_intent") == "OPEN_APP" and self.config.get("automatic_open") is True:
                self.execute_review("", automatic_open=True)
                return
            if response.get("automatic_intent") == "FIND_FILE" and self.config.get("automatic_search") is True:
                self.execute_review("", automatic=True)
                return
            self.show_review(self.review)
            self.notice("Review the action before running it.")
            if from_voice and self.isActiveWindow() and self.voice_prompt == "confirm":
                self.ask_voice_confirmation(self.review["token"])
            return
        else:
            observed = response.get("observation") or {}
            proposal = observed.get("action_proposal") or {}
            intent = proposal.get("intent") if isinstance(proposal, dict) else None
            if not response.get("reason") and not response.get("clarification") and intent in {"NO_ACTION", "OOS"}:
                message = "Command cancelled. No action taken." if intent == "NO_ACTION" else "This request is outside the supported desktop commands. No action taken."
                self.clear_action("No action taken")
                self.add_detail(message)
                self.add_action_footer()
                self.notice(message)
                return
            self.clear_action("Command needs attention")
            reason = response.get("reason") or response.get("clarification")
            if not reason:
                observed = response.get("observation") or {}
                if observed.get("pipeline_status") == "observed_comparison_no_execution":
                    reason = "Model comparison completed. Open the details to see both model outputs."
                else:
                    reason = "No action is ready. Check the local models or try rephrasing the command."
            self.add_detail(str(reason).replace("_", " "))
        self.add_action_footer()
        self.notice("Review the command details below.")

    def show_clarification(self, response, dialogue, *, from_voice=False):
        self.clear_action("Choose the exact item")
        if response.get("reason") == "answer_must_identify_one_approved_entity":
            self.add_detail("That answer matched more than one item or no approved item. Choose a path or enter its exact name.")
        else:
            self.add_detail(dialogue.get("question") or "Enter the missing detail.")
        candidates = response.get("candidates", [])
        workspace = response.get("workspace_choices", [])
        if candidates or workspace:
            query = QLineEdit(placeholderText="Filter by name or full path")
            choices = choice_list()
            choices.setAccessibleName("Approved choices")
            choices.setFixedHeight(min(325, max(148, len(candidates) * 40 + 16)))
            browse = button("Browse all approved items")
            browse.setCheckable(True)
            browse.setVisible(bool(workspace))
            if not candidates:
                self.add_detail("No close names found. Browse approved items or enter the exact name.")
            else:
                self.add_detail(f"{len(candidates)} suggested options")

            def populate():
                text = query.text().strip().casefold()
                items = {item["entity_id"]: item for item in candidates}
                if browse.isChecked() or text:
                    for item in workspace:
                        items.setdefault(item["entity_id"], {**item, "number": None})
                choices.clear()
                for item in items.values():
                    detail = item.get("detail") or ""
                    if text in (item["name"] + " " + detail).casefold():
                        number = item.get("number")
                        prefix = f"{number}. " if number else ""
                        add_item(choices, f"{prefix}{item['name']}  |  {detail}".strip(" |"), item["entity_id"])

            def choose():
                if item := choices.currentItem():
                    self.submit_answer(entity_id=item.data(USER_ROLE))

            query.textChanged.connect(populate)
            browse.toggled.connect(populate)
            choices.itemDoubleClicked.connect(lambda _: choose())
            populate()
            self.action_box.addLayout(row(browse))
            self.action_box.addWidget(query)
            self.action_box.addWidget(choices)
            select = button("Use selected path", "primary")
            select.setEnabled(False)
            choices.currentItemChanged.connect(lambda current, _: select.setEnabled(current is not None))
            select.clicked.connect(choose)
            self.action_box.addWidget(select, alignment=Qt.AlignmentFlag.AlignLeft)
        self.set_voice_prompt("answer")
        question = dialogue.get("question") or "Please provide the missing detail."
        counts = Counter(item["name"].casefold() for item in candidates)
        spoken_options = []
        for item in candidates:
            caption = item["name"]
            if counts[caption.casefold()] > 1 and item.get("detail"):
                caption += f" in {Path(item['detail']).parent.name}"
            spoken_options.append(f"Option {item['number']}, {caption}")
        options = ". ".join(spoken_options)
        speech = f"{question} {options}".strip()
        example = next((item.get("number") for item in candidates if item.get("number")), None)
        hint = f'Say "Option {example}" or the exact name.' if example else "Say the exact name or missing detail."
        self.set_reply_guide(hint)
        if from_voice:
            self.ask_voice_reply(speech, "answer")
        else:
            self.speak_prompt(speech)
        exact = QLineEdit(placeholderText="Enter exact name, path, or option number")
        send = button("Submit answer")
        send.clicked.connect(lambda: self.submit_answer(text=exact.text()))
        exact.returnPressed.connect(lambda: self.submit_answer(text=exact.text()))
        voice = button("Say answer")
        voice.clicked.connect(lambda: self.start_recording(answer=True))
        replay = button("Read options aloud")
        replay.clicked.connect(lambda: self.speak_prompt(speech, manual=True))
        self.action_box.addLayout(row(send, voice, replay))

    def submit_answer(self, *, text="", entity_id=None):
        if text.strip() or entity_id is not None:
            self.stop_prompt()
            self.run_job("Checking the answer…",
                         lambda: self.service.answer_clarification(text, selected_entity_id=entity_id),
                         self.show_response)

    def show_conflict(self, conflict, *, from_voice=False):
        self.clear_action("Destination name already exists")
        if conflict.get("source"):
            self.add_detail(f"Source  {conflict['source']}")
        self.add_detail(f"Destination  {conflict['target']}")
        self.add_detail("Choose a different name to review the revised action. Replacing existing items is disabled.")
        self.set_voice_prompt("conflict")
        self.set_reply_guide("Say the new name.")
        if from_voice:
            self.ask_voice_reply("That name already exists. Say the new name.", "conflict")
        edit = QLineEdit(placeholderText="Enter a new name")
        save = button("Review new name", "primary")

        def retry():
            name = edit.text().strip()
            try:
                safe_name(name)
            except ValueError as exc:
                self.notice(str(exc), error=True)
                return
            self.run_job("Checking the revised destination…",
                         lambda: self.service.resolve_conflict(name), self.show_response)

        edit.returnPressed.connect(retry)
        save.clicked.connect(retry)
        self.action_box.addWidget(edit)
        self.action_box.addWidget(save, alignment=Qt.AlignmentFlag.AlignLeft)

    def show_review(self, review):
        self.clear_action(review["intent"].replace("_", " ").title())
        for key, description in (("source", "Source"), ("target", "Destination"),
                                 ("app_name", "Application"), ("query", "Search")):
            if review.get(key):
                self.add_detail(f"{description}  {review[key]}")
        voice_enabled = self.config.get("voice_confirmation", True) is True
        if voice_enabled:
            self.set_voice_prompt("confirm")
            self.set_reply_guide('Say "Yes" to run or "No" to cancel.')
        if voice_enabled and "whisper" in self.daily.loaded:
            self.add_detail("Choose Speak confirmation or hold the microphone shortcut to answer by voice.")
        phrase = review["phrase"]
        self.add_detail(f"Confirmation code   {phrase}")
        exact = QLineEdit(placeholderText="Enter the exact confirmation code")
        exact.setAccessibleName("Confirmation code")
        copy = button("Copy code")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(phrase))
        proceed = button("Run reviewed action", "primary")
        proceed.setEnabled(False)
        exact.textChanged.connect(lambda text: proceed.setEnabled(text == phrase))
        proceed.clicked.connect(lambda: self.execute_review(exact.text()))
        exact.returnPressed.connect(lambda: proceed.click() if proceed.isEnabled() else None)
        controls = []
        if voice_enabled:
            voice = button("Speak confirmation")
            voice.clicked.connect(lambda: self.ask_voice_confirmation(review["token"]))
            controls.append(voice)
        details = button("Technical details")
        details.clicked.connect(self.show_details)
        controls.append(details)
        self.action_box.addLayout(row(*controls))
        cancel = button("Cancel")
        cancel.clicked.connect(self.invalidate_active_command)
        code_row = QHBoxLayout()
        code_row.addWidget(exact, 1)
        code_row.addWidget(copy)
        self.review_controls.addLayout(code_row)
        self.review_controls.addLayout(row(cancel, proceed))
        self.review_bar_ready = True
        self.review_bar.setVisible(self.stack.currentIndex() == 0)

    def ask_voice_confirmation(self, token):
        if (not self.isActiveWindow() or self.working or self.capture is not None
                or not self.review or self.review["token"] != token
                or self.config.get("voice_confirmation", True) is not True
                or "whisper" not in self.daily.loaded):
            return
        self.ask_voice_reply("Do you confirm this action? Say yes or no.", "confirm", token=token)

    def ask_voice_reply(self, message, purpose, *, token=None):
        if not self.isActiveWindow() or self.stack.currentIndex() != 0 or self.working or self.capture is not None:
            return
        if "whisper" not in self.daily.loaded or self.voice_prompt != purpose:
            return
        self.speak_prompt(message)
        deadline = monotonic() + (30 if purpose == "answer" else 15)
        self.confirmation_prompt_deadline = deadline
        self.wait_for_voice_reply(purpose, token, deadline)

    def wait_for_voice_reply(self, purpose, token, deadline):
        if deadline != self.confirmation_prompt_deadline:
            return
        if (not self.isActiveWindow() or self.stack.currentIndex() != 0 or self.working
                or self.capture is not None or self.voice_prompt != purpose
                or (token is not None and (self.review or {}).get("token") != token)):
            self.confirmation_prompt_deadline = None
            return
        process = self.speech.process
        if process is not None and process.poll() is None:
            if monotonic() < deadline:
                QTimer.singleShot(75, lambda: self.wait_for_voice_reply(purpose, token, deadline))
            else:
                self.confirmation_prompt_deadline = None
                self.stop_prompt()
                self.notice("Try speaking again or reply using the controls.")
            return
        self.confirmation_prompt_deadline = None
        self.start_recording()
        if self.capture is not None:
            self.voice_confirmation_started = monotonic()
            self.voice_hint.setText(self.reply_guide.text())

    def confirm_from_voice(self, transcript, token):
        if self.config.get("voice_confirmation", True) is not True:
            self.notice("Spoken confirmation is disabled.", error=True)
            return
        if not self.review or not token or self.review["token"] != token:
            self.notice("The review is no longer active.", error=True)
            return
        answer = re.sub(r'\s+', ' ', transcript.casefold().strip().rstrip(".!?"))
        if answer in {"no", "cancel"}:
            self.invalidate_active_command()
            self.notice("Action cancelled.")
        elif answer in {"yes", "confirm action"}:
            self.execute_review(self.review["phrase"])
        else:
            self.notice('Say “Yes” or “No”, or enter the confirmation code.', error=True)

    def execute_review(self, phrase, *, automatic=False, automatic_open=False):
        if not self.review or self.working or self.capture is not None:
            return
        token = self.review["token"]
        self.review = None
        self.set_voice_prompt(None)
        options = {"automatic_open": True} if automatic_open else {"automatic_search": automatic}
        message = ("Opening approved application…" if automatic_open else
                   "Searching approved folders…" if automatic else "Running the reviewed action…")
        self.run_job(message, lambda: self.service.execute(token, phrase, **options),
                     self.show_result)

    def show_result(self, result):
        self.last_details = result
        if result.get("operation") == "FIND_FILE" and result.get("status") == "success":
            self.clear_action("File search results")
            choices = choice_list()
            choices.setMinimumHeight(140)
            for path in result["matches"]:
                add_item(choices, f"{Path(path).name}\n{Path(path).parent}", path)
            for item in result["suggestions"]:
                path = Path(item["path"])
                add_item(choices, f"Similar: {path.name}\n{path.parent}", item["path"])
            count = len(result["matches"])
            suggested = len(result["suggestions"])
            self.add_detail(f"{count} matches · {suggested} similar names" + (" · Results limited" if result["truncated"] else ""))
            if not choices.count():
                self.add_detail("No files matched in the approved folders. Edit the file name and try again.")
                retry = button("Edit search")
                retry.clicked.connect(self.edit_search)
                self.action_box.addWidget(retry, alignment=Qt.AlignmentFlag.AlignLeft)
            if choices.count():
                self.action_box.addWidget(choices)
                copy = button("Copy selected path")

                def copy_path():
                    if item := choices.currentItem():
                        QApplication.clipboard().setText(item.data(USER_ROLE))
                        self.notice("Path copied.")

                copy.clicked.connect(copy_path)
                choices.itemDoubleClicked.connect(lambda _: copy_path())
                open_folder = button("Open containing folder")
                def show_folder():
                    if item := choices.currentItem():
                        folder = Path(item.data(USER_ROLE)).parent
                        if not folder.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
                            self.notice("The containing folder could not be opened.", error=True)
                open_folder.clicked.connect(show_folder)
                choices.setCurrentRow(0)
                self.action_box.addLayout(row(copy, open_folder))
        else:
            self.clear_action("Action completed" if result.get("status") == "success" else "Action needs attention")
            self.add_detail(result.get("target") or result.get("reason") or result.get("reason_code") or result["status"])
        self.add_action_footer(dismiss=True)
        self.notice("Finished.")

    def edit_search(self):
        self.invalidate_active_command()
        self.stack.currentWidget().verticalScrollBar().setValue(0)
        self.command.setFocus()
        self.command.selectAll()
        self.notice("Edit the search and review it again.")

    def add_action_footer(self, *, dismiss=False):
        cancel = button("Dismiss" if dismiss else "Cancel")
        cancel.clicked.connect(self.invalidate_active_command)
        details = button("Technical details")
        details.clicked.connect(self.show_details)
        self.action_box.addLayout(row(cancel, details))

    def show_details(self):
        from PySide6.QtWidgets import QDialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Technical details")
        dialog.resize(770, 540)
        layout = QVBoxLayout(dialog)
        tree = QPlainTextEdit(readOnly=True)
        tree.setPlainText(json.dumps(self.last_details, ensure_ascii=False, indent=2, default=str))
        layout.addWidget(tree)
        close = button("Close")
        close.clicked.connect(dialog.accept)
        layout.addLayout(row(close))
        dialog.exec()

    def setup_single_instance(self):
        identity = sha256(str(self.settings_path.resolve()).casefold().encode()).hexdigest()[:20]
        name = "voice-action-" + identity
        self.instance_lock = QLockFile(str(self.settings_path.parent / (name + ".lock")))
        if not self.instance_lock.tryLock(0):
            peer = QLocalSocket(self)
            peer.connectToServer(name)
            if peer.waitForConnected(850):
                peer.disconnectFromServer()
            self.secondary_instance = True
            return
        QLocalServer.removeServer(name)
        self.instance_server = QLocalServer(self)
        self.instance_server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if self.instance_server.listen(name):
            self.instance_server.newConnection.connect(self.receive_activation)

    def receive_activation(self):
        while self.instance_server.hasPendingConnections():
            connection = self.instance_server.nextPendingConnection()
            connection.disconnectFromServer()
            connection.deleteLater()
        self.restore_from_tray()

    def show(self):
        if not self.secondary_instance:
            super().show()

    def create_model_tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return None

        tray = QSystemTrayIcon(voice_action_icon(), self)
        tray.setToolTip("Voice Action Assistant")
        self.tray_menu = QMenu(self)
        self.tray_menu.addAction("Open Voice Action Assistant", self.restore_from_tray)
        self.tray_menu.addAction("Quit and unload models", self.quit_from_tray)
        tray.setContextMenu(self.tray_menu)
        tray.activated.connect(self.activate_tray)
        tray.show()
        return tray

    def activate_tray(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            self.restore_from_tray()

    def restore_from_tray(self):
        if self.quit_requested:
            return
        if self.isMinimized():
            self.showNormal()
        else:
            self.show()
        self.raise_()
        self.activateWindow()
        self.status_visual.set_busy(self.working)
        self.visual.set_busy(self.working)

    def quit_from_tray(self):
        if self.quit_requested:
            return
        self.quit_requested = True
        self.close()

    def closeEvent(self, event):
        if self.secondary_instance:
            event.accept()
            return
        if self.model_tray is not None and not self.quit_requested:
            if self.capture is not None:
                self.reset_pending = True
                self.stop_recording(discard=True)
            self.hide()
            event.ignore()
        elif self.capture is not None:
            self._close_when_idle = True
            self.stop_recording(discard=True)
            event.ignore()
        elif self.working:
            self._close_when_idle = True
            self.notice("Closing when the current operation finishes…")
            event.ignore()
        else:
            self.quit_requested = True
            if self.model_tray is not None:
                self.model_tray.hide()
            QApplication.instance().removeEventFilter(self)
            self.stop_prompt()
            self.service.cancel()
            self.pool.shutdown(wait=False)
            event.accept()
            QTimer.singleShot(0, QApplication.instance().quit)

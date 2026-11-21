"""Customer-facing Qt window. All command authority stays in DesktopService."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from copy import deepcopy
from pathlib import Path
import json
import re
import subprocess
from time import monotonic

from PySide6.QtCore import (
    QEasingCurve, QEvent, QPropertyAnimation, QSize, Qt, QTimer, Signal, Slot,
)
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QKeySequenceEdit, QLineEdit,
    QMainWindow, QPlainTextEdit, QProgressBar, QScrollArea, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from src.integration.windows_apps import build_registry, save_registry
from src.nlu.unified_runtime import normalize_v3_daily_mode
from .customer_audio import VoiceCapture, transcribe_capture
from .customer_pages import ModelsPage, PermissionsPage, SettingsPage, USER_ROLE, add_item, choice_list, row
from .customer_speech import SpokenPrompts
from .customer_style import ORANGE, STYLE, VoiceVisual, button, glyph, label, panel
from .models import Models
from .service import DesktopService
from .workspace import safe_name


class CustomerWindow(QMainWindow):
    progress_stage = Signal(str)
    job_completed = Signal(object, object)

    def __init__(self, settings_path, *, capture_factory=VoiceCapture, autoload=True):
        super().__init__()
        self.settings_path = settings_path
        self.config = {"apps": build_registry([]), "roots": [], "models": {}}
        if settings_path.is_file():
            self.config.update(json.loads(settings_path.read_text(encoding="utf-8-sig")))
        self.config["nlu_mode"] = normalize_v3_daily_mode(self.config.get("nlu_mode"))
        shortcut = self.config.get("microphone_shortcut", "F8")
        self.microphone_shortcut = QKeySequence.fromString(
            shortcut if isinstance(shortcut, str) else "F8", QKeySequence.SequenceFormat.PortableText)
        if not self.valid_microphone_shortcut(self.microphone_shortcut):
            self.microphone_shortcut = QKeySequence("F8")
        self.capture_factory = capture_factory
        self.capture = None
        self.speech = SpokenPrompts()
        self.voice_prompt = None
        self.ptt_held = False
        self.recording_purpose = "command"
        self.daily, self.lab = Models(), Models()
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
        self.setWindowTitle("Voice Action")
        self.resize(1220, 830)
        self.setMinimumSize(860, 620)
        self.setStyleSheet(STYLE)
        self.setWindowIcon(glyph("brand", ORANGE))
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
        if autoload and any(spec.get("path") for spec in self.config["models"].values()):
            QTimer.singleShot(0, self.load_models)

    def _build(self):
        shell = QWidget(objectName="shell")
        self.setCentralWidget(shell)
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        navigation = QWidget(objectName="sidebar")
        navigation.setFixedWidth(207)
        sidebar = QVBoxLayout(navigation)
        sidebar.setContentsMargins(16, 26, 16, 18)
        sidebar.setSpacing(6)
        mark = label()
        mark.setPixmap(glyph("brand", ORANGE).pixmap(21, 21))
        sidebar.addLayout(row(mark, label("Voice Action", "brand")))
        sidebar.addSpacing(30)
        self.nav = QButtonGroup(self)
        labels = ("Assistant", "Permissions", "Models", "Settings")
        for i, (title, icon) in enumerate(zip(labels, ("voice", "permissions", "models", "settings"))):
            control = button(title, "nav")
            control.setCheckable(True)
            control.setIcon(glyph(icon))
            control.setIconSize(QSize(19, 19))
            self.nav.addButton(control, i)
            sidebar.addWidget(control)
        self.nav.button(0).setChecked(True)
        self.nav.idClicked.connect(self.navigate)
        sidebar.addStretch(1)
        self.ready_label = label("", "caption", wrap=True)
        sidebar.addWidget(self.ready_label)
        layout.addWidget(navigation)
        workspace = QWidget(objectName="workspace")
        column = QVBoxLayout(workspace)
        column.setContentsMargins(30, 23, 30, 16)
        column.setSpacing(13)
        header = QHBoxLayout()
        self.title = label("Assistant", "title")
        self.state = label("On-device", "pill")
        header.addWidget(self.title)
        header.addStretch()
        header.addWidget(self.state, alignment=Qt.AlignmentFlag.AlignVCenter)
        column.addLayout(header)
        self.stack = QStackedWidget()
        self.assistant = self._assistant_page()
        self.permissions = PermissionsPage(self)
        self.models_page = ModelsPage(self)
        self.preferences = SettingsPage(self)
        self.pages = (self.assistant, self.permissions, self.models_page, self.preferences)
        for i, page in enumerate(self.pages):
            scroll = QScrollArea(widgetResizable=True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            page.setObjectName("body")
            scroll.setWidget(page)
            self.stack.addWidget(scroll)
        self.titles = labels
        column.addWidget(self.stack, 1)
        self.status = label("", "caption", wrap=True)
        self.status.setMinimumHeight(27)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(5)
        self.progress_bar.hide()
        column.addWidget(self.progress_bar)
        column.addWidget(self.status)
        layout.addWidget(workspace, 1)

    def _assistant_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        hero, hero_outer = panel("hero", margin=24)
        hero.setMinimumHeight(236)
        hero_line = QHBoxLayout()
        hero_line.setSpacing(12)
        hero_outer.addLayout(hero_line)
        content = QVBoxLayout()
        content.setSpacing(10)
        content.addStretch()
        self.voice_title = label("Speak a command", "heroTitle", wrap=True)
        self.voice_hint = label("Hold F8 to talk, or click Start and Stop to record.", "muted", wrap=True)
        content.addWidget(self.voice_title)
        content.addWidget(self.voice_hint)
        content.addSpacing(10)
        self.record_button = button("Start recording", "record")
        self.record_button.setIcon(glyph("mic", "#25190f"))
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
        layout.addWidget(hero)
        composer, composer_box = panel()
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
        layout.addWidget(composer)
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
            shortcut.setIcon(glyph(icon, "#f2a275"))
            shortcut.setIconSize(QSize(19, 19))
            shortcut.clicked.connect(lambda _, text=template: self.fill_example(text))
            self.example_buttons.append(shortcut)
            examples.addWidget(shortcut, index // 3, index % 3)
            examples.setColumnStretch(index % 3, 1)
        examples_box.addLayout(examples)
        layout.addWidget(self.examples)
        self.action_panel, self.action_box = panel()
        self.action_panel.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.action_panel)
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
        if self.animation is not None:
            self.animation.stop()
            self.finish_transition()
        if self.config.get("reduce_motion") is True:
            return
        self.animation_view = self.stack.currentWidget().viewport()
        fade = QGraphicsOpacityEffect(self.animation_view)
        self.animation_view.setGraphicsEffect(fade)
        self.animation = QPropertyAnimation(fade, b"opacity", self)
        self.animation.setDuration(160)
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
        self.status.setStyleSheet("color: #ffc09b;" if error else "")
        self.status.setText(text)

    def update_settings(self, **changes):
        updated = {**self.config, **changes}
        save_registry(updated, self.settings_path)
        if set(changes) != {"reduce_motion"}:
            self.invalidate_active_command()
        self.config.update(changes)
        self.visual.reduce_motion = self.config.get("reduce_motion") is True
        self.visual.update()
        self.update_availability()

    def update_availability(self):
        nlu = {"qwen_only": "qwen", "distilbert_only": "distilbert"}.get(self.config["nlu_mode"])
        if nlu is None:
            ready = any(name in self.daily.loaded for name in ("qwen", "distilbert"))
        else:
            ready = nlu in self.daily.loaded and "verifier" in self.daily.loaded
        microphone = "whisper" in self.daily.loaded
        self.ready_label.setText("Models ready" if ready else "Configure local models in Models")
        self.update_command_button()
        self.command.setEnabled(not self.working and self.capture is None)
        for control in self.example_buttons:
            control.setEnabled(not self.working and self.capture is None)
        self.record_button.setEnabled(not self.working)
        self.record_button.setToolTip("" if microphone else "Load the Whisper release in Models.")
        self.action_panel.setEnabled(not self.working and self.capture is None)
        for index, page in enumerate((self.permissions, self.models_page, self.preferences), 1):
            self.nav.button(index).setEnabled(self.capture is None)
            page.setEnabled(not self.working and self.capture is None)
        self.models_page.refresh_status()

    def update_command_button(self, *_):
        self.prepare_button.setEnabled(bool(self.command.text().strip()) and
                                       not self.working and self.capture is None)

    def run_job(self, message, operation, on_success):
        if self.working or self.capture is not None:
            return
        self.working = True
        self.job_started_at = monotonic()
        self.set_job_stage(message)
        self.progress_bar.show()
        self.progress_timer.start()
        self.state.setText("Working locally")
        self.update_availability()
        self.on_success = on_success
        self.pool.submit(self.run_in_background, operation)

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
        self.progress_bar.hide()
        self.state.setText("On-device")
        self.update_availability()
        if self._close_when_idle:
            self.close()
            return
        callback, self.on_success = self.on_success, None
        if error:
            self.notice(error, error=True)
            return
        self.notice("Ready.")
        try:
            callback(data)
        except (OSError, ValueError) as exc:
            self.notice(str(exc), error=True)

    def load_models(self):
        self.invalidate_active_command()
        specs = deepcopy(self.config["models"])

        def load():
            self.lab.unload()
            self.daily.unload()
            self.daily.errors.clear()
            results = {}
            for name in ("whisper", "qwen", "distilbert", "verifier"):
                if specs.get(name, {}).get("path"):
                    self.progress_stage.emit(f"Loading {name} model")
                    try:
                        results[name] = self.daily.load(name, specs[name])
                    except Exception as exc:
                        results[name] = {"status": "failed", "detail": str(exc)}
            return results

        def done(results):
            self.models_page.show_output(results)
            loaded = len(self.daily.loaded)
            failed = len(results) - loaded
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
        self.examples.show()

    def prepare_command(self):
        command = self.command.text().strip()
        if command and not self.working and self.capture is None:
            self.invalidate_active_command()
            self.run_job("Interpreting command…", lambda: self.service.prepare(text=command), self.show_response)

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
        if watched is self and kind == QEvent.Type.WindowDeactivate and self.ptt_held:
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
        self.stop_prompt()
        self.voice_prompt = purpose
        self.update_microphone_control()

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
            "confirm": ("Waiting for confirmation", f'Hold {key} and say “Confirm action” or “Cancel”.', "Speak confirmation"),
        }.get(purpose, ("Speak a command", f"Hold {key} to talk, or click Start and Stop to record.", "Start recording"))
        self.voice_title.setText(title)
        self.voice_hint.setText(hint)
        self.record_button.setText(caption)
        self.record_button.setIcon(glyph("mic", "#25190f"))

    def toggle_recording(self):
        if self.capture is not None:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self, *, answer=False, lab_check=False):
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
        if lab_check:
            self.navigate(0)
        self.state.setText("Microphone starting")
        titles = {"lab": "Microphone check", "answer": "Listening for your answer",
                  "confirm": "Listening for confirmation", "command": "Recording…"}
        self.voice_title.setText(titles[self.recording_purpose])
        self.voice_hint.setText(f"Release {self.shortcut_text()} or click Stop to finish this recording.")
        self.record_button.setText("Stop recording")
        self.record_button.setIcon(glyph("stop", "#25190f"))
        self.clock_label.setText("00:00")
        self.clock_label.show()
        self.discard_button.show()
        self.meter.start()
        self.notice("Starting microphone…")
        self.update_availability()

    def update_meter(self):
        capture = self.capture
        if capture is None:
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
        self.ptt_held = False
        review_token = (self.review or {}).get("token")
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
            if asr.status != "ok" or purpose in {"lab", "confirm"}:
                return asr, None
            response = (self.service.answer_clarification(asr.recognized_text) if purpose == "answer"
                        else self.service.prepare(asr=asr))
            return asr, response

        def done(result):
            if purpose == "lab":
                self.navigate(2)
            if discard:
                self.notice("Recording discarded.")
                return
            asr, response = result
            if purpose == "lab":
                self.models_page.show_output({"status": asr.status, "transcript": asr.recognized_text,
                                              "duration_s": asr.audio_duration_s})
                self.notice("Microphone check complete.")
                return
            if purpose == "confirm" and asr.status == "ok":
                self.confirm_from_voice(asr.recognized_text, review_token)
                return
            if not response:
                self.notice("No speech detected. Record again or type a command.", error=True)
                return
            if purpose == "command":
                self.command.setText(asr.recognized_text)
            self.show_response(response)

        self.run_job("Discarding recording…" if discard else "Transcribing locally…", process, done)

    def clear_action(self, heading):
        self.set_voice_prompt(None)
        while self.action_box.count():
            item = self.action_box.takeAt(0)
            self._dispose_item(item)
        self.examples.hide()
        self.action_panel.show()
        if self.stack.currentIndex() == 0:
            QTimer.singleShot(0, self.reveal_action)
        self.action_box.addWidget(label(heading, "heading"))

    def reveal_action(self):
        if self.stack.currentIndex() == 0 and self.action_panel.isVisible():
            self.stack.currentWidget().ensureWidgetVisible(self.action_panel, 12, 12)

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

    def show_response(self, response):
        self.review = response.get("review")
        self.last_details = {key: value for key, value in response.items() if key != "workspace_choices"}
        dialogue = response.get("dialogue") or {}
        if dialogue.get("status") == "awaiting_reply":
            self.show_clarification(response, dialogue)
        elif conflict := response.get("conflict"):
            self.show_conflict(conflict)
        elif self.review:
            if (self.review["intent"] == "OPEN_APP" and self.config.get("automatic_open") is True
                    and not response.get("clarified_proposal")):
                self.execute_review("", automatic_open=True)
                return
            if self.review["intent"] == "FIND_FILE" and self.config.get("automatic_search") is True:
                self.execute_review("", automatic=True)
                return
            self.show_review(self.review)
        else:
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

    def show_clarification(self, response, dialogue):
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
        self.speak_prompt(speech)
        exact = QLineEdit(placeholderText="Enter exact name, path, or option number")
        send = button("Submit answer")
        send.clicked.connect(lambda: self.submit_answer(text=exact.text()))
        exact.returnPressed.connect(lambda: self.submit_answer(text=exact.text()))
        voice = button("Say answer")
        voice.clicked.connect(lambda: self.start_recording(answer=True))
        replay = button("Read options aloud")
        replay.clicked.connect(lambda: self.speak_prompt(speech, manual=True))
        self.action_box.addWidget(exact)
        self.action_box.addLayout(row(send, voice, replay))

    def submit_answer(self, *, text="", entity_id=None):
        if text.strip() or entity_id is not None:
            self.stop_prompt()
            self.run_job("Checking the answer…",
                         lambda: self.service.answer_clarification(text, selected_entity_id=entity_id),
                         self.show_response)

    def show_conflict(self, conflict):
        self.clear_action("Destination name already exists")
        if conflict.get("source"):
            self.add_detail(f"Source  {conflict['source']}")
        self.add_detail(f"Destination  {conflict['target']}")
        self.add_detail("Choose a different name to review the revised action. Replacing existing items is disabled.")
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
        targets = [str(review[key]) for key in ("app_name", "source", "target", "query") if review.get(key)]
        prompt = f"{review['intent'].replace('_', ' ').title()}. " + ". ".join(targets)
        self.speak_prompt(prompt + ". Please review and confirm or cancel.")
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
        self.action_box.addWidget(exact)
        controls = [copy, proceed]
        if voice_enabled:
            voice = button("Say confirmation")
            voice.clicked.connect(self.start_recording)
            controls.append(voice)
        self.action_box.addLayout(row(*controls))

    def confirm_from_voice(self, transcript, token):
        if self.config.get("voice_confirmation", True) is not True:
            self.notice("Spoken confirmation is disabled.", error=True)
            return
        if not self.review or not token or self.review["token"] != token:
            self.notice("The review is no longer active.", error=True)
            return
        answer = re.sub(r'\s+', ' ', transcript.casefold().strip().rstrip(".!?"))
        if answer == "cancel":
            self.invalidate_active_command()
            self.notice("Action cancelled.")
        elif answer == "confirm action":
            self.execute_review(self.review["phrase"])
        else:
            self.notice('Say “Confirm action” or “Cancel”, or enter the confirmation code.', error=True)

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
                add_item(choices, path, path)
            for item in result["suggestions"]:
                add_item(choices, f"Similar   |   {item['path']}", item["path"])
            count = len(result["matches"])
            suggested = len(result["suggestions"])
            self.add_detail(f"{count} matches · {suggested} similar names" + (" · Results limited" if result["truncated"] else ""))
            if choices.count():
                self.action_box.addWidget(choices)
                copy = button("Copy selected path")

                def copy_path():
                    if item := choices.currentItem():
                        QApplication.clipboard().setText(item.data(USER_ROLE))
                        self.notice("Path copied.")

                copy.clicked.connect(copy_path)
                choices.itemDoubleClicked.connect(lambda _: copy_path())
                self.action_box.addWidget(copy, alignment=Qt.AlignmentFlag.AlignLeft)
        else:
            self.clear_action("Action completed" if result.get("status") == "success" else "Action needs attention")
            self.add_detail(result.get("target") or result.get("reason") or result.get("reason_code") or result["status"])
        self.add_action_footer(dismiss=True)
        self.notice("Finished.")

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

    def closeEvent(self, event):
        if self.capture is not None:
            self._close_when_idle = True
            self.stop_recording(discard=True)
            event.ignore()
        elif self.working:
            self._close_when_idle = True
            self.notice("Closing when the current operation finishes…")
            event.ignore()
        else:
            QApplication.instance().removeEventFilter(self)
            self.stop_prompt()
            self.service.cancel()
            self.pool.shutdown(wait=False)
            event.accept()

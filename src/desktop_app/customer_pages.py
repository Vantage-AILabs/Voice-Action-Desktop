"""Permissions, model configuration, and preferences for the Qt application."""
from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFormLayout,
    QHBoxLayout, QKeySequenceEdit, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from src.integration.windows_apps import build_registry, discover_start_apps
from src.nlu.unified_runtime import V3_DAILY_MODES
from src.shared.contracts import ASRResult
from .model_setup import MANIFEST, find_release, prepare_models, safe_extract
from .models import COMPONENTS, DEVICE_OPTIONS, inspect_release, validate_spec
from .service import observe
from .workspace import Workspace, approved_root
from .customer_style import AppSwitch, CheckBox, button, label, panel

USER_ROLE = Qt.ItemDataRole.UserRole
MODEL_LABELS = {"whisper": "Whisper", "qwen": "Qwen", "distilbert": "DistilBERT T36",
                "verifier": "Research Verifier"}
MODE_LABELS = ("Qwen (CUDA)", "DistilBERT T36", "Compare models (diagnostics only)")


def choice_list(*, multiple=False):
    widget = QListWidget()
    widget.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    if multiple:
        widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    return widget


def add_item(widget, text, value):
    item = QListWidgetItem(text)
    item.setToolTip(text)
    item.setData(USER_ROLE, value)
    widget.addItem(item)
    return item


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for widget in widgets:
        layout.addWidget(widget)
    layout.addStretch()
    return layout


def approve(parent, title, details):
    return QMessageBox.question(parent, title, details,
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                                QMessageBox.StandardButton.Cancel) == QMessageBox.StandardButton.Yes


class PermissionsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.owner = window
        self.inventory = None
        self.picked = set()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget(objectName="permissionTabs")
        outer.addWidget(tabs)
        apps, app_layout = panel()
        tabs.addTab(apps, "Applications")
        self.app_query = QLineEdit(placeholderText="Search installed applications")
        self.installed = choice_list(multiple=True)
        self.installed.setObjectName("installedApps")
        self.installed.setMinimumHeight(140)
        self.installed.setAccessibleName("Installed applications")
        self.approved = choice_list(multiple=True)
        self.approved.setAccessibleName("Approved applications")
        self.app_query.textChanged.connect(self.refresh_apps)
        self.installed.itemSelectionChanged.connect(self.remember_apps)
        self.discover_button = button("Discover installed apps")
        self.discover_button.clicked.connect(self.discover)
        self.add_apps = button("Approve selected", "primary")
        self.add_apps.clicked.connect(self.approve_apps)
        revoke = button("Revoke selected")
        revoke.setEnabled(False)
        self.approved.itemSelectionChanged.connect(lambda: revoke.setEnabled(bool(self.approved.selectedItems())))
        revoke.clicked.connect(self.revoke_apps)
        app_layout.addLayout(row(self.discover_button))
        app_layout.addWidget(self.app_query)
        app_layout.addWidget(self.installed, 2)
        self.count = label("0 selected", "caption")
        app_layout.addLayout(row(self.add_apps, self.count))
        app_layout.addWidget(label("Approved applications", "heading"))
        app_layout.addWidget(self.approved, 1)
        app_layout.addLayout(row(revoke))
        folders, folder_layout = panel()
        tabs.addTab(folders, "Workspace folders")
        self.root_query = QLineEdit(placeholderText="Search full folder paths")
        self.folders = choice_list(multiple=True)
        self.folders.setAccessibleName("Approved workspace folders")
        self.root_query.textChanged.connect(self.refresh_folders)
        folder_layout.addWidget(label("Approved workspace folders", "heading"))
        folder_layout.addWidget(label("File commands are scoped to these folders.", "muted"))
        folder_layout.addWidget(self.root_query)
        folder_layout.addWidget(self.folders, 1)
        add_root = button("Approve a folder", "primary")
        add_root.clicked.connect(self.add_folder)
        remove_root = button("Revoke selected")
        remove_root.setEnabled(False)
        self.folders.itemSelectionChanged.connect(lambda: remove_root.setEnabled(bool(self.folders.selectedItems())))
        remove_root.clicked.connect(self.revoke_folders)
        folder_layout.addLayout(row(add_root, remove_root))
        self.refresh_apps()
        self.refresh_folders()

    @property
    def config(self):
        return self.owner.config

    def remember_apps(self):
        self.picked.difference_update(self.installed.item(i).data(USER_ROLE)
                                      for i in range(self.installed.count()))
        active = {item["windows_app_id"] for item in self.config["apps"]["entities"]}
        self.picked.update(item.data(USER_ROLE) for item in self.installed.selectedItems()
                           if item.data(USER_ROLE) not in active)
        self.count.setText(f"{len(self.picked)} selected across filters")
        self.add_apps.setEnabled(bool(self.picked))

    def refresh_apps(self):
        active = {item["windows_app_id"] for item in self.config["apps"]["entities"]}
        self.installed.blockSignals(True)
        self.installed.clear()
        query = self.app_query.text().strip().casefold()
        current_ids = set()
        for app in self.inventory or ():
            name, app_id = app["Name"], app["AppID"]
            current_ids.add(app_id)
            text = f"{name}  |  {app_id}"
            if query in text.casefold():
                # The row widget owns all drawing. The item's text stays
                # empty so Qt cannot paint it again underneath the labels.
                item = add_item(self.installed, "", app_id)
                item.setData(Qt.ItemDataRole.AccessibleTextRole, text)
                item.setToolTip(text)
                item.setSizeHint(QSize(0, 57))
                item.setSelected(app_id in self.picked)
                entry = QWidget()
                content = QHBoxLayout(entry)
                content.setContentsMargins(10, 4, 10, 4)
                labels = QVBoxLayout()
                labels.setSpacing(1)
                for value, role in ((name, None), (app_id, "caption")):
                    title = label(value, role)
                    title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                    title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                    labels.addWidget(title)
                content.addLayout(labels, 1)
                toggle = AppSwitch(checked=app_id in active,
                                   reduce_motion=lambda: self.config.get("reduce_motion") is True)
                toggle.setAccessibleName(f"Approve {name} ({app_id})")
                toggle.clicked.connect(lambda _, key=app_id, caption=name, control=toggle:
                                       self.toggle_app(key, caption, control))
                content.addWidget(toggle)
                self.installed.setItemWidget(item, entry)
        self.installed.blockSignals(False)
        self.refresh_approved(current_ids)
        self.count.setText(f"{len(self.picked)} selected across filters")
        self.add_apps.setEnabled(bool(self.picked))

    def refresh_approved(self, current_ids=None):
        if current_ids is None:
            current_ids = {app["AppID"] for app in self.inventory or ()}
        self.approved.clear()
        for app in self.config["apps"]["entities"]:
            app_id = app["windows_app_id"]
            missing = "  (unavailable)" if self.inventory is not None and app_id not in current_ids else ""
            add_item(self.approved, f"{app['name']}  |  {app_id}{missing}", app_id)

    def discover(self):
        def done(apps):
            self.inventory = apps
            self.picked.intersection_update(item["AppID"] for item in apps)
            self.refresh_apps()
            self.owner.notice(f"{len(apps)} installed applications found.")
        self.owner.run_job("Discovering installed applications...", discover_start_apps, done)

    def toggle_app(self, app_id, name, control):
        enabled = not control.isChecked()
        title = "Approve this application?" if enabled else "Revoke this app permission?"
        if not approve(self, title, f"{name}  |  {app_id}"):
            return
        changes = {"approve_ids": [app_id]} if enabled else {"revoke_ids": [app_id]}
        if self.change_apps(**changes):
            self.picked.discard(app_id)
            control.setChecked(enabled)
            self.remember_apps()
            self.refresh_approved()

    def approve_apps(self):
        chosen = [item for item in self.inventory or () if item["AppID"] in self.picked]
        names = "\n".join(f"{item['Name']}  |  {item['AppID']}" for item in chosen)
        if chosen and approve(self, "Approve these applications?", names):
            self.change_apps(approve_ids=[item["AppID"] for item in chosen])
            self.picked.clear()
            self.refresh_apps()

    def revoke_apps(self):
        chosen = self.approved.selectedItems()
        if chosen and approve(self, "Revoke these app permissions?", "\n".join(x.text() for x in chosen)):
            self.change_apps(revoke_ids=[x.data(USER_ROLE) for x in chosen])
            self.refresh_apps()

    def change_apps(self, **changes):
        try:
            updated = build_registry(self.inventory or [], previous=self.config["apps"],
                                     preserve_unavailable=True, **changes)
            self.owner.update_settings(apps=updated)
        except (OSError, ValueError) as exc:
            self.owner.notice(str(exc), error=True)
            return False
        return True

    def refresh_folders(self):
        self.folders.clear()
        query = self.root_query.text().strip().casefold()
        for path in self.config["roots"]:
            if query in path.casefold():
                add_item(self.folders, path, path)

    def add_folder(self):
        selected = QFileDialog.getExistingDirectory(self, "Choose a workspace folder")
        if not selected:
            return
        try:
            path = str(approved_root(selected))
            if path not in self.config["roots"] and approve(self, "Approve this workspace?", path):
                self.owner.update_settings(roots=[*self.config["roots"], path])
                self.refresh_folders()
        except (OSError, ValueError) as exc:
            self.owner.notice(str(exc), error=True)

    def revoke_folders(self):
        values = {item.data(USER_ROLE) for item in self.folders.selectedItems()}
        if values and approve(self, "Revoke these workspace permissions?", "\n".join(sorted(values))):
            self.owner.update_settings(roots=[x for x in self.config["roots"] if x not in values])
            self.refresh_folders()


class ModelsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.owner = window
        self.drafts = {}
        self.active_component = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)
        profile, layout = panel()
        outer.addWidget(profile)
        layout.addWidget(label("Assistant models", "heading"))
        self.summary = label("", "muted", wrap=True)
        layout.addWidget(self.summary)
        load = button("Load saved models", "primary")
        load.clicked.connect(lambda: window.load_models())
        download = button("Find or download releases")
        download.clicked.connect(self.prepare_releases)
        layout.addLayout(row(load, download))
        lab, box = panel()
        outer.addWidget(lab, 1)
        box.addWidget(label("Model Lab", "heading"))
        box.addWidget(label("Configure local releases or test them in an isolated session.", "muted"))
        self.component = QComboBox()
        for component in COMPONENTS:
            self.component.addItem(MODEL_LABELS[component], component)
        box.addWidget(self.component)
        self.form = form = QFormLayout()
        self.fields = {}
        self.field_rows = {}
        for key, title in (("path", "Release folder"), ("base_path", "Qwen base folder"),
                           ("overlay", "Verifier overlay"), ("calibration", "Calibration file")):
            field = QLineEdit()
            field.setAccessibleName(title)
            browse = button("Browse")
            browse.clicked.connect(lambda _, k=key: self.browse(k))
            line = QWidget()
            line.setLayout(row(field, browse))
            line.layout().setContentsMargins(0, 0, 0, 0)
            line.layout().setStretch(0, 1)
            form.addRow(title, line)
            self.fields[key] = field
            self.field_rows[key] = line
        self.device = QComboBox()
        form.addRow("Device", self.device)
        box.addLayout(form)
        save = button("Save model settings", "primary")
        save.clicked.connect(self.save_spec)
        inspect = button("Inspect release")
        inspect.clicked.connect(self.inspect)
        import_zip = button("Import ZIP...")
        import_zip.clicked.connect(self.import_archive)
        source = button("Release source")
        source.clicked.connect(self.open_source)
        box.addLayout(row(save, inspect, import_zip, source))
        self.test_text = QLineEdit(placeholderText="Enter a sample command for Model Lab")
        box.addWidget(self.test_text)
        self.test_button = button("Run isolated test")
        self.test_button.clicked.connect(self.test_model)
        unload = button("Unload lab model")
        unload.clicked.connect(self.unload_model)
        box.addLayout(row(self.test_button, unload))
        self.output = QPlainTextEdit(readOnly=True)
        self.output.setAccessibleName("Model Lab results")
        self.output.setMinimumHeight(110)
        box.addWidget(self.output, 1)
        self.component.currentIndexChanged.connect(self.change_component)
        self.refresh_spec()
        self.refresh_status()

    def refresh_status(self):
        state = []
        for name in COMPONENTS:
            if name in self.owner.daily.loaded:
                status = "Loaded"
            elif name in self.owner.daily.errors:
                status = "Load failed"
            else:
                status = "Configured" if self.owner.config["models"].get(name, {}).get("path") else "Not configured"
            state.append(f"{MODEL_LABELS[name]}  {status}")
        self.summary.setText("    -    ".join(state))

    def change_component(self):
        if self.active_component is not None:
            self.drafts[self.active_component] = self.field_values()
        self.refresh_spec()

    def refresh_spec(self):
        component = self.component.currentData()
        self.active_component = component
        spec = self.drafts.get(component, self.owner.config["models"].get(component, {}))
        for key, field in self.fields.items():
            field.setText(spec.get(key, ""))
            visible = key == "path" or key == "base_path" and component == "qwen" or (
                key in {"overlay", "calibration"} and component == "verifier")
            line = self.field_rows[key]
            line.setVisible(visible)
            self.form.labelForField(line).setVisible(visible)
        self.device.clear()
        self.device.addItems(DEVICE_OPTIONS[component])
        self.device.setCurrentText(spec.get("device", self.device.itemText(0)))
        self.test_text.setEnabled(component != "whisper")
        self.test_button.setText("Record microphone check" if component == "whisper" else "Run isolated test")

    def field_values(self):
        values = {key: field.text().strip() for key, field in self.fields.items()
                  if not self.field_rows[key].isHidden() and field.text().strip()}
        values["device"] = self.device.currentText()
        return values

    def spec(self):
        return self.active_component, self.field_values()

    def browse(self, key):
        if key in {"path", "base_path"}:
            path = QFileDialog.getExistingDirectory(self, "Choose model folder")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Choose model file")
        if path:
            self.fields[key].setText(path)

    def save_spec(self):
        component, spec = self.spec()
        try:
            validate_spec(component, spec)
            self.owner.update_settings(models={**self.owner.config["models"], component: spec})
            self.refresh_status()
            self.owner.notice(f"{MODEL_LABELS[component]} settings saved. Load saved models to apply them.")
        except (OSError, ValueError) as exc:
            self.owner.notice(str(exc), error=True)

    def show_output(self, result):
        self.output.setPlainText(json.dumps(result, ensure_ascii=False, indent=2, default=str))

    def inspect(self):
        component, spec = self.spec()
        self.owner.run_job("Inspecting release...", lambda: inspect_release(component, spec), self.show_output)

    def open_source(self):
        entry = json.loads(MANIFEST.read_text(encoding="utf-8"))["components"][self.active_component]
        QDesktopServices.openUrl(QUrl(entry["source_url"]))

    def prepare_releases(self):
        if not approve(self, "Prepare models?", "Reuse local models first. Missing releases may download several GiB."):
            return
        models = {**self.owner.config["models"], **self.drafts, self.active_component: self.field_values()}
        roots = [Path(__file__).resolve().parents[2] / "models",
                 self.owner.settings_path.parent / "models", Path.home() / "Downloads"]
        roots.extend(Path(spec["path"]).parent for spec in models.values() if spec.get("path"))

        def done(result):
            self.owner.update_settings(models=result["models"])
            self.drafts.clear()
            self.refresh_spec()
            self.refresh_status()
            self.show_output(result["components"])

        self.owner.run_job("Preparing model releases...",
                            lambda: prepare_models(models, search_roots=roots), done)

    def import_archive(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose model archive", filter="ZIP archives (*.zip)")
        if not path:
            return
        component, _ = self.spec()
        target = self.owner.settings_path.parent / "imports" / f"{component}-{uuid4().hex[:8]}"

        def import_release():
            safe_extract(Path(path), target)
            selected = find_release(component, [target])
            if len(selected) != 1:
                raise ValueError("Choose the extracted release manually. The archive must contain exactly one matching release.")
            return selected[0]

        self.owner.run_job("Validating and extracting archive...", import_release,
                            lambda result: self.fields["path"].setText(str(result)))

    def unload_model(self):
        self.owner.run_job("Unloading Model Lab...", self.owner.lab.unload,
                            lambda _: self.show_output({"status": "unloaded"}))

    def test_model(self):
        component, spec = self.spec()
        command = self.test_text.text().strip()

        def test():
            lab = self.owner.lab
            loaded = lab.load(component, spec)
            if component == "whisper" or not command:
                return loaded
            if component == "verifier":
                mode = self.owner.config["nlu_mode"]
                if mode == "compare_no_execute":
                    raise ValueError("Select a single command model in Settings to test the verifier.")
                nlu = "qwen" if mode == "qwen_only" else "distilbert"
                lab.load(nlu, self.owner.config["models"].get(nlu, {}))
                workspace = Workspace(self.owner.config["roots"], self.owner.config["apps"])
                asr = ASRResult("0.1", uuid4().hex, command, "ok", "model-lab-text", 0.0)
                return observe(lab, workspace, asr, nlu_mode=mode)
            return lab.check(component, command)

        def done(result):
            self.show_output(result)
            if component == "whisper":
                self.owner.start_recording(lab_check=True)

        self.owner.run_job("Testing in Model Lab...", test, done)


class SettingsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card, layout = panel()
        outer.addWidget(card)
        outer.addStretch(1)
        layout.addWidget(label("Command interpretation", "heading"))
        self.mode = QComboBox()
        for display, mode in zip(MODE_LABELS, V3_DAILY_MODES):
            self.mode.addItem(display, mode)
        self.mode.setCurrentIndex(self.mode.findData(window.config["nlu_mode"]))
        self.mode.currentIndexChanged.connect(
            lambda _: self.save_choice(window, "nlu_mode", self.mode.currentData(), self.mode,
                                       lambda current: self.mode.setCurrentIndex(self.mode.findData(current))))
        layout.addWidget(self.mode)
        layout.addSpacing(12)
        layout.addWidget(label("Confirmation", "heading"))
        auto = CheckBox("Run read-only file searches automatically")
        auto.setChecked(window.config.get("automatic_search") is True)
        auto.toggled.connect(lambda state: self.save_choice(window, "automatic_search", state, auto,
                                                           lambda current: auto.setChecked(current is True)))
        layout.addWidget(auto)
        app_open = CheckBox("Open approved applications without asking")
        app_open.setChecked(window.config.get("automatic_open") is True)
        app_open.toggled.connect(lambda state: self.save_choice(window, "automatic_open", state, app_open,
                                                                lambda current: app_open.setChecked(current is True)))
        layout.addWidget(app_open)
        layout.addWidget(label("File changes always need explicit voice or typed confirmation.", "muted"))
        layout.addSpacing(12)
        layout.addWidget(label("Voice interaction", "heading"))
        spoken = CheckBox("Read clarification and confirmation prompts aloud")
        spoken.setChecked(window.config.get("spoken_prompts", True) is True)
        spoken.toggled.connect(lambda state: self.save_choice(window, "spoken_prompts", state, spoken,
                                                               lambda current: spoken.setChecked(current is not False)))
        layout.addWidget(spoken)
        voice_confirmation = CheckBox("Allow spoken confirmation of reviewed actions")
        voice_confirmation.setChecked(window.config.get("voice_confirmation", True) is True)
        voice_confirmation.toggled.connect(
            lambda state: self.save_choice(window, "voice_confirmation", state, voice_confirmation,
                                           lambda current: voice_confirmation.setChecked(current is not False)))
        layout.addWidget(voice_confirmation)
        layout.addWidget(label("Push-to-talk shortcut", "heading"))
        self.shortcut_editor = QKeySequenceEdit(window.microphone_shortcut)
        self.shortcut_editor.setMaximumSequenceLength(1)
        self.shortcut_editor.setAccessibleName("Push-to-talk shortcut")
        save_shortcut = button("Save shortcut")
        save_shortcut.clicked.connect(lambda: self.save_shortcut(window))
        layout.addLayout(row(self.shortcut_editor, save_shortcut))
        self.shortcut_help = label(self.shortcut_instruction(window), "muted", wrap=True)
        layout.addWidget(self.shortcut_help)
        layout.addSpacing(12)
        layout.addWidget(label("Appearance", "heading"))
        motion = CheckBox("Reduce motion")
        motion.setChecked(window.config.get("reduce_motion") is True)
        motion.toggled.connect(lambda state: self.save_choice(window, "reduce_motion", state, motion,
                                                             lambda current: motion.setChecked(current is True)))
        layout.addWidget(motion)

    @staticmethod
    def shortcut_instruction(window):
        return f"Hold {window.shortcut_text()} while Voice Action is focused. Release to finish."

    def save_shortcut(self, window):
        try:
            window.save_microphone_shortcut(self.shortcut_editor.keySequence())
        except (OSError, ValueError) as exc:
            self.shortcut_editor.setKeySequence(window.microphone_shortcut)
            window.notice(str(exc), error=True)
            return
        self.shortcut_help.setText(self.shortcut_instruction(window))
        window.notice(f"Microphone shortcut saved: {window.shortcut_text()}.")

    @staticmethod
    def save_choice(window, key, value, widget, restore):
        try:
            window.update_settings(**{key: value})
        except OSError as exc:
            with QSignalBlocker(widget):
                restore(window.config.get(key))
            window.notice(f"Settings could not be saved. {exc}", error=True)

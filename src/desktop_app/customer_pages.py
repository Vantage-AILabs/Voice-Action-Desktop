"""Permissions, model configuration, and preferences for the Qt application."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QKeySequenceEdit, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
    QPlainTextEdit, QSizePolicy, QVBoxLayout, QWidget,
)

from src.integration.windows_apps import build_registry, discover_start_apps
from src.nlu.unified_runtime import V3_DAILY_MODES
from src.shared.contracts import ASRResult
from .model_setup import MANIFEST, find_release, prepare_models, safe_extract
from .models import COMPONENTS, DEVICE_OPTIONS, inspect_release, validate_spec
from .service import observe
from .workspace import Workspace, approved_root
from .customer_style import PALETTES, AppSwitch, CheckBox, GlassComboBox, GlassTabs, GlassWorkspace, appearance_style, button, label, panel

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


def permission_dialog(parent, title, width=540, height=0):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(width)
    if height:
        dialog.resize(width, height)
    config = parent.owner.config
    theme = config.get("theme")
    texture = config.get("glass_texture")
    palette = config.get("color_palette", "ember")
    backdrop = GlassWorkspace()
    backdrop.setStyleSheet(appearance_style(theme, texture, palette))
    backdrop.set_appearance(theme, texture, palette, config.get("reduce_motion") is True,
                            config.get("motion_speed", 1.0))
    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.addWidget(backdrop)
    container = QVBoxLayout(backdrop)
    container.setContentsMargins(14, 14, 14, 14)
    card, fields = panel()
    container.addWidget(card)
    return dialog, fields


def approve(parent, title, details):
    dialog, fields = permission_dialog(parent, title)
    fields.addWidget(label(title, "heading", wrap=True))
    fields.addWidget(label(details, wrap=True))
    accept = button("Confirm", "primary")
    cancel = button("Cancel")
    accept.clicked.connect(dialog.accept)
    cancel.clicked.connect(dialog.reject)
    cancel.setFocus()
    fields.addLayout(row(accept, cancel))
    return dialog.exec() == QDialog.DialogCode.Accepted


class PermissionsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.owner = window
        self.inventory = None
        self.picked = set()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        tabs = GlassTabs()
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
        self.approve_all = button("Approve all discovered apps")
        self.approve_all.clicked.connect(self.approve_discovered_apps)
        app_layout.addLayout(row(self.discover_button, self.approve_all))
        self.permission_bar, controls = panel(margin=10)
        self.permission_message = label("", wrap=True)
        self.permission_apply = button("Approve", "primary")
        self.permission_apply.clicked.connect(self.apply_permission_action)
        cancel_permission = button("Dismiss")
        cancel_permission.clicked.connect(self.permission_bar.hide)
        controls.addWidget(self.permission_message)
        controls.addLayout(row(self.permission_apply, cancel_permission))
        self.permission_bar.hide()
        app_layout.addWidget(self.permission_bar)
        app_layout.addWidget(self.app_query)
        self.discovery_hint = label("Choose Discover installed apps to populate this list.", "muted", wrap=True)
        app_layout.addWidget(self.discovery_hint)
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
        add_selected = button("Approve multiple folders")
        add_selected.clicked.connect(self.add_folders)
        folder_layout.addLayout(row(add_root, add_selected, remove_root))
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
                for value, role in ((name, None),):
                    title = label(value, role)
                    title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                    title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                    labels.addWidget(title)
                content.addLayout(labels, 1)
                toggle = AppSwitch(checked=app_id in active,
                                   reduce_motion=lambda: self.config.get("reduce_motion") is True)
                toggle.setAccessibleName(f"Allow Voice Action to open {name}")
                toggle.clicked.connect(lambda _, key=app_id, caption=name, control=toggle:
                                       self.toggle_app(key, caption, control))
                content.addWidget(toggle)
                self.installed.setItemWidget(item, entry)
        self.installed.blockSignals(False)
        if self.inventory is not None:
            self.discovery_hint.setText("No installed apps match this search." if query else "No installed apps were found.")
        self.discovery_hint.setVisible(self.installed.count() == 0)
        self.refresh_approved(current_ids)
        self.approve_all.setEnabled(bool(current_ids - active))
        self.count.setText(f"{len(self.picked)} selected across filters")
        self.add_apps.setEnabled(bool(self.picked))

    def refresh_approved(self, current_ids=None):
        if current_ids is None:
            current_ids = {app["AppID"] for app in self.inventory or ()}
        self.approved.clear()
        for app in self.config["apps"]["entities"]:
            app_id = app["windows_app_id"]
            missing = "  (unavailable)" if self.inventory is not None and app_id not in current_ids else ""
            add_item(self.approved, f"{app['name']}{missing}", app_id)

    def discover(self):
        def done(apps):
            self.inventory = apps
            self.picked.intersection_update(item["AppID"] for item in apps)
            self.refresh_apps()
            self.owner.notice(f"{len(apps)} installed applications found.")
        self.owner.run_job("Discovering installed applications...", discover_start_apps, done)

    def permission_prompt(self, message, caption, action):
        self.permission_message.setText(message)
        self.permission_apply.setText(caption)
        self.permission_action = action
        self.permission_bar.show()
        self.owner.animate_surface(self.permission_bar)

    def apply_permission_action(self):
        if self.permission_action():
            self.permission_bar.hide()

    def toggle_app(self, app_id, name, control):
        enabled = not control.isChecked()
        before = deepcopy(self.config["apps"])
        if self.save_switch(app_id, enabled):
            after = deepcopy(self.config["apps"])

            def undo():
                if self.config["apps"] != after:
                    self.owner.notice("Permissions changed. Approve the app again from its row.")
                    return True
                try:
                    self.owner.update_settings(apps=before)
                except (OSError, ValueError) as exc:
                    self.owner.notice(str(exc), error=True)
                    return False
                self.sync_switch(app_id, not enabled)
                return True

            verb = "granted to" if enabled else "revoked for"
            self.permission_prompt(f"Permission {verb} {name}.", "Undo", undo)

    def save_switch(self, app_id, enabled):
        changes = {"approve_ids": [app_id]} if enabled else {"revoke_ids": [app_id]}
        if not self.change_apps(**changes):
            return False
        self.sync_switch(app_id, enabled)
        return True

    def sync_switch(self, app_id, enabled):
        self.picked.discard(app_id)
        for index in range(self.installed.count()):
            item = self.installed.item(index)
            if item.data(USER_ROLE) == app_id:
                entry = self.installed.itemWidget(item)
                control = entry.findChild(AppSwitch) if entry else None
                if control is not None:
                    control.setChecked(enabled)
                break
        self.remember_apps()
        self.refresh_approved()
        active = {item["windows_app_id"] for item in self.config["apps"]["entities"]}
        self.approve_all.setEnabled(any(item["AppID"] not in active for item in self.inventory or ()))

    def approve_apps(self):
        chosen = [item for item in self.inventory or () if item["AppID"] in self.picked]
        self.review_app_batch(chosen)

    def approve_discovered_apps(self):
        active = {item["windows_app_id"] for item in self.config["apps"]["entities"]}
        self.review_app_batch([item for item in self.inventory or () if item["AppID"] not in active])

    def review_app_batch(self, chosen):
        if not chosen:
            return
        dialog, layout = permission_dialog(self, "Review applications", 560, 440)
        layout.addWidget(label("Uncheck any apps you do not want to approve.", wrap=True))
        choices = choice_list()
        for app in chosen:
            item = add_item(choices, f"{app['Name']}  |  {app['AppID']}", app["AppID"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
        layout.addWidget(choices)
        save = button("Approve checked", "primary")
        cancel = button("Cancel")
        cancel.clicked.connect(dialog.reject)

        def commit():
            ids = [choices.item(i).data(USER_ROLE) for i in range(choices.count())
                   if choices.item(i).checkState() == Qt.CheckState.Checked]
            if ids and self.change_apps(approve_ids=ids):
                self.picked.difference_update(ids)
                self.refresh_apps()
                dialog.accept()

        save.clicked.connect(commit)
        layout.addLayout(row(save, cancel))
        dialog.exec()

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

    def add_folders(self):
        dialog, box = permission_dialog(self, "Review workspace folders", 560, 360)
        selected = choice_list(multiple=True)
        box.addWidget(selected)
        add = button("Add folder")
        remove = button("Remove selected")
        approve_all = button("Approve folders", "primary")
        cancel = button("Cancel")

        def pick():
            folder = QFileDialog.getExistingDirectory(dialog, "Choose a workspace folder")
            if not folder:
                return
            try:
                path = str(approved_root(folder))
                if path not in self.config["roots"] and all(
                        selected.item(i).text() != path for i in range(selected.count())):
                    add_item(selected, path, path)
            except (OSError, ValueError) as exc:
                self.owner.notice(str(exc), error=True)

        def remove_picked():
            for item in selected.selectedItems():
                selected.takeItem(selected.row(item))

        def commit():
            if selected.count():
                try:
                    additions = [str(approved_root(selected.item(i).text())) for i in range(selected.count())]
                    self.owner.update_settings(roots=[*self.config["roots"], *additions])
                except (OSError, ValueError) as exc:
                    self.owner.notice(str(exc), error=True)
                    return
                self.refresh_folders()
                dialog.accept()

        add.clicked.connect(pick)
        remove.clicked.connect(remove_picked)
        approve_all.clicked.connect(commit)
        cancel.clicked.connect(dialog.reject)
        box.addLayout(row(add, remove, approve_all, cancel))
        dialog.exec()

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
        self.model_status_rows = QVBoxLayout()
        layout.addLayout(self.model_status_rows)
        load = button("Load saved models", "primary")
        load.clicked.connect(lambda: window.load_models())
        download = button("Find or download releases")
        download.clicked.connect(self.prepare_releases)
        layout.addLayout(row(load, download))
        lab, box = panel()
        advanced = button("Advanced model settings")
        advanced.setCheckable(True)
        def show_advanced(visible):
            lab.setVisible(visible)
            if visible:
                window.animate_surface(lab)

        advanced.toggled.connect(show_advanced)
        outer.addWidget(advanced, alignment=Qt.AlignmentFlag.AlignLeft)
        outer.addWidget(lab, 1)
        lab.hide()
        outer.addStretch(1)
        box.addWidget(label("Model Lab", "heading"))
        box.addWidget(label("Configure local releases or test them in an isolated session.", "muted"))
        self.component = GlassComboBox()
        for component in COMPONENTS:
            if component == "qwen" and os.environ.get("VAA_RELEASE_CUDA") == "0":
                continue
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
        self.device = GlassComboBox()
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
        retry = button("Reload this model")
        retry.clicked.connect(lambda: window.load_models(self.component.currentData()))
        box.addLayout(row(save, inspect, import_zip, source))
        box.addWidget(retry, alignment=Qt.AlignmentFlag.AlignLeft)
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
        while self.model_status_rows.count():
            self.owner._dispose_item(self.model_status_rows.takeAt(0))
        roles = {
            "whisper": "Speech to text", "distilbert": "Command interpretation",
            "qwen": "Command interpretation", "verifier": "Action verification",
        }
        for name in COMPONENTS:
            if name == "qwen" and not self.owner.config["models"].get(name, {}).get("path"):
                continue
            if name in self.owner.daily.loaded:
                status = "Loaded"
            elif name in self.owner.daily.errors:
                status = f"Load failed: {self.owner.daily.errors[name]}"
            else:
                status = "Configured" if self.owner.config["models"].get(name, {}).get("path") else "Not configured"
            device = self.owner.config["models"].get(name, {}).get("device")
            device_label = f" | {device}" if device else ""
            message = label(f"{MODEL_LABELS[name]} | {roles[name]} | {status}{device_label}", wrap=True)
            status_row = QHBoxLayout()
            status_row.addWidget(message, 1)
            if name in self.owner.daily.errors:
                retry = button("Retry")
                retry.setAccessibleName(f"Retry {MODEL_LABELS[name]}")
                retry.clicked.connect(lambda _, component=name: self.owner.load_models(component))
                status_row.addWidget(retry)
            self.model_status_rows.addLayout(status_row)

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
        source_url = entry["source_url"]
        if source_url:
            QDesktopServices.openUrl(QUrl(source_url))
        else:
            self.owner.notice("Select a compatible local release in Model Settings.")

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
        tabs = GlassTabs()
        tabs.setAccessibleName("Settings categories")
        outer.addWidget(tabs)

        def section(title):
            page = QWidget(objectName="body")
            column = QVBoxLayout(page)
            column.setContentsMargins(0, 0, 0, 0)
            card, fields = panel()
            column.addWidget(card)
            column.addStretch(1)
            tabs.addTab(page, title)
            return fields

        layout = section("Commands")
        layout.addWidget(label("Command interpretation", "heading"))
        self.mode = GlassComboBox()
        for display, mode in zip(MODE_LABELS, V3_DAILY_MODES):
            if os.environ.get("VAA_RELEASE_CUDA") == "0" and mode != "distilbert_only":
                continue
            self.mode.addItem(display, mode)
        self.mode.setCurrentIndex(self.mode.findData(window.config["nlu_mode"]))
        self.mode.currentIndexChanged.connect(
            lambda _: self.save_choice(window, "nlu_mode", self.mode.currentData(), self.mode,
                                       lambda current: self.mode.setCurrentIndex(self.mode.findData(current))))
        layout.addWidget(self.mode)
        layout = section("Confirmation")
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
        layout = section("Voice")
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
        layout = section("Appearance")
        layout.addWidget(label("Appearance", "heading"))
        appearance = QFormLayout()
        for key, caption, values, default in (
            ("theme", "Theme", ("Dark", "Light"), "dark"),
            ("glass_texture", "Glass texture", ("Realistic", "Natural", "Soft"), "realistic"),
        ):
            selector = GlassComboBox()
            selector.setAccessibleName(caption)
            for value in values:
                selector.addItem(value, value.lower())
            index = selector.findData(window.config.get(key, default))
            selector.setCurrentIndex(index if index >= 0 else selector.findData(default))
            selector.currentIndexChanged.connect(
                lambda _, setting=key, control=selector, fallback=default: self.save_choice(
                    window, setting, control.currentData(), control,
                    lambda current: control.setCurrentIndex(control.findData(current or fallback))))
            appearance.addRow(caption, selector)
        palette = GlassComboBox()
        palette.setAccessibleName("Color palette")
        palette.setIconSize(QSize(74, 18))
        for key, (display, accent, glow_a, glow_b, base, paper) in PALETTES.items():
            swatch = QPixmap(148, 36)
            swatch.setDevicePixelRatio(2)
            swatch.fill(Qt.GlobalColor.transparent)
            with QPainter(swatch) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setPen(QColor("#808892"))
                for index, color in enumerate((base, glow_b, glow_a, accent, paper)):
                    painter.setBrush(QColor(color))
                    painter.drawRoundedRect(1 + index * 15, 2, 12, 14, 3, 3)
            palette.addItem(QIcon(swatch), display, key)
        index = palette.findData(window.config.get("color_palette", "ember"))
        palette.setCurrentIndex(index if index >= 0 else palette.findData("ember"))
        palette.currentIndexChanged.connect(
            lambda _: self.save_choice(window, "color_palette", palette.currentData(), palette,
                                       lambda current: palette.setCurrentIndex(palette.findData(current or "ember"))))
        appearance.addRow("Color palette", palette)
        layout.addLayout(appearance)
        layout.addWidget(label("Palette gallery", "heading"))
        gallery = QGridLayout()
        gallery.setSpacing(8)
        cards = []
        for index, (key, (display, accent, glow_a, _, base, paper)) in enumerate(PALETTES.items()):
            sample = QPixmap(112, 36)
            sample.fill(QColor(base))
            with QPainter(sample) as painter:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                tint = QColor(glow_a)
                tint.setAlpha(110)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(tint)
                painter.drawRoundedRect(6, 5, 100, 26, 7, 7)
                painter.setBrush(QColor(accent))
                painter.drawRoundedRect(76, 12, 23, 12, 5, 5)
                painter.setPen(QColor(paper))
                painter.drawText(13, 22, "Aa")
            card = button(display)
            card.setIcon(QIcon(sample))
            card.setIconSize(QSize(96, 31))
            card.setCheckable(True)
            card.setAccessibleName(f"{display} palette")
            cards.append(card)
            gallery.addWidget(card, index // 3, index % 3)

        pending = None
        apply_palette = button("Apply palette", "primary")
        discard_palette = button("Discard preview")
        preview_note = label("", "caption", wrap=True)

        def sync_palette_cards():
            nonlocal pending
            pending = None
            for index, card in enumerate(cards):
                card.setChecked(index == palette.currentIndex())
            apply_palette.setEnabled(False)
            discard_palette.setEnabled(False)
            preview_note.setText(f"Current palette: {palette.currentText()}")

        def choose_palette(index):
            nonlocal pending
            pending = index
            for position, card in enumerate(cards):
                card.setChecked(position == index)
            changed = index != palette.currentIndex()
            apply_palette.setEnabled(changed)
            discard_palette.setEnabled(changed)
            preview_note.setText(f"Selected: {palette.itemText(index)} | Current: {palette.currentText()}")

        def commit_palette():
            if pending is not None:
                palette.setCurrentIndex(pending)
                sync_palette_cards()

        for index, card in enumerate(cards):
            card.clicked.connect(lambda _, index=index: choose_palette(index))
        palette.currentIndexChanged.connect(sync_palette_cards)
        apply_palette.clicked.connect(commit_palette)
        discard_palette.clicked.connect(sync_palette_cards)
        sync_palette_cards()
        layout.addWidget(preview_note)
        layout.addLayout(row(apply_palette, discard_palette))
        layout.addLayout(gallery)
        motion = CheckBox("Reduce motion")
        motion.setChecked(window.config.get("reduce_motion") is True)
        motion.toggled.connect(lambda state: self.save_choice(window, "reduce_motion", state, motion,
                                                             lambda current: motion.setChecked(current is True)))
        layout.addWidget(motion)
        layout = section("Developer options")
        layout.addWidget(label("Animation speed", "heading"))
        speed = GlassComboBox()
        speed.setAccessibleName("Animation speed")
        for rate in (.5, .75, 1., 1.25, 1.5):
            speed.addItem(f"{rate:g}×", rate)
        index = speed.findData(window.config.get("motion_speed", 1.0))
        speed.setCurrentIndex(index if index >= 0 else speed.findData(1.0))
        speed.currentIndexChanged.connect(
            lambda _: self.save_choice(window, "motion_speed", speed.currentData(), speed,
                                       lambda value: speed.setCurrentIndex(speed.findData(value or 1.0))))
        layout.addWidget(speed)
        sample = button("Preview motion", "primary")
        layout.addWidget(sample, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(label("Changes visual animation speed only. Reduce motion takes priority.", "muted", wrap=True))
        tabs.currentChanged.connect(lambda index: window.animate_surface(tabs.widget(index)))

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

"""Exercise the real Qt widgets with isolated settings and synthetic commands/audio."""
import os
from threading import Thread, current_thread
from time import monotonic, sleep

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QListWidget, QPushButton
from src.desktop_app.customer_style import AppSwitch
from src.desktop_app.customer_window import CustomerWindow
from src.shared.contracts import ASRResult


@pytest.fixture(scope="module")
def qt():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt, tmp_path):
    app = CustomerWindow(tmp_path / "settings.json", autoload=False)
    app.config["spoken_prompts"] = False
    app.show()
    qt.processEvents()
    yield app
    app.close()
    qt.processEvents()


def wait_job(qt, app):
    end = monotonic() + 5
    while app.working and monotonic() < end:
        qt.processEvents()
        sleep(0.01)
    assert not app.working


def test_navigation_and_independent_model_pages(window):
    for index, title in enumerate(("Assistant", "Permissions", "Models", "Settings", "About")):
        window.nav.button(index).click()
        assert window.title.text() == title
        assert window.stack.currentIndex() == index
    assert window.config.get("automatic_search") is not True
    window.models_page.component.setCurrentIndex(window.models_page.component.findData("qwen"))
    assert not window.models_page.field_rows["base_path"].isHidden()
    assert window.models_page.field_rows["calibration"].isHidden()
    window.models_page.fields["base_path"].setText("D:/Model base")
    window.models_page.component.setCurrentIndex(window.models_page.component.findData("whisper"))
    window.models_page.component.setCurrentIndex(window.models_page.component.findData("qwen"))
    assert window.models_page.fields["base_path"].text() == "D:/Model base"


def test_record_button_uses_explicit_stop_and_same_review_path(window, qt, monkeypatch):
    window.config["voice_confirmation"] = False
    events = []

    class Capture:
        error = None
        started_at = monotonic() - 2
        level = 0.7

        def __init__(self):
            events.append("started")

        def request_stop(self):
            events.append("stopped")

    asr = ASRResult("0.1", "req", "find report dot txt", "ok", "test", 90)
    window.capture_factory = Capture
    window.daily.loaded["whisper"] = object()
    monkeypatch.setattr("src.desktop_app.customer_window.transcribe_capture", lambda *_: asr)

    def prepare(**kwargs):
        assert events[-1] == "stopped"
        assert kwargs["asr"] == asr
        events.append("prepared")
        return {"review": {"intent": "FIND_FILE", "query": "report dot txt",
                           "phrase": "CONFIRM AA", "token": "review"}}

    monkeypatch.setattr(window.service, "prepare", prepare)
    window.record_button.click()
    window.update_meter()
    assert window.record_button.text() == "Stop recording"
    assert window.clock_label.text() == "00:02"
    assert events == ["started"]
    window.record_button.click()
    wait_job(qt, window)
    assert events == ["started", "stopped", "prepared"]
    assert window.command.text() == "find report dot txt"
    assert window.review["token"] == "review"


def test_mutation_requires_exact_confirmation_even_when_auto_search_enabled(window, qt, monkeypatch):
    sent = []
    window.config["automatic_search"] = True
    monkeypatch.setattr(window.service, "execute", lambda token, phrase, **kw:
                        sent.append((token, phrase, kw)) or {"status": "success", "target": r"C:\Approved\Moved.txt"})
    window.show_response({"review": {"intent": "MOVE_FILE", "token": "move-1",
                                     "phrase": "CONFIRM AB", "target": r"C:\Approved\Moved.txt"}})
    run = next(x for x in window.review_bar.findChildren(QPushButton) if x.text() == "Run reviewed action")
    exact = next(x for x in window.review_bar.findChildren(QLineEdit) if x.accessibleName() == "Confirmation code")
    exact.setText("yes")
    assert not run.isEnabled()
    assert sent == []
    exact.setText("CONFIRM AB")
    run.click()
    wait_job(qt, window)
    assert sent == [("move-1", "CONFIRM AB", {"automatic_search": False})]


def test_filtered_apps_preserve_selected_ids(window):
    page = window.permissions
    page.inventory = [{"Name": "Reader", "AppID": "Alpha.Reader"},
                      {"Name": "Reader", "AppID": "Beta.Reader"}]
    page.refresh_apps()
    page.installed.item(0).setSelected(True)
    page.app_query.setText("Beta")
    page.installed.item(0).setSelected(True)
    page.app_query.setText("Alpha")
    assert page.picked == {"Alpha.Reader", "Beta.Reader"}
    assert page.installed.selectedItems()[0].data(Qt.ItemDataRole.UserRole) == "Alpha.Reader"


def test_lab_microphone_result_never_prepares_an_action(window, qt, monkeypatch):
    class Capture:
        error = None
        started_at = monotonic()

        def request_stop(self):
            pass

    window.capture_factory = Capture
    window.lab.loaded["whisper"] = object()
    asr = ASRResult("0.1", "lab", "move notes to Reports", "ok", "test", 2)

    def transcribe(_, models):
        assert models is window.lab
        return asr

    monkeypatch.setattr("src.desktop_app.customer_window.transcribe_capture", transcribe)
    monkeypatch.setattr(window.service, "prepare", lambda **_: pytest.fail("Lab prepared a desktop action"))
    window.start_recording(lab_check=True)
    assert window.voice_title.text() == "Microphone check"
    window.stop_recording()
    wait_job(qt, window)
    assert window.stack.currentIndex() == 2
    assert asr.recognized_text in window.models_page.output.toPlainText()
    assert window.review is None


def test_preference_persistence_failure_restores_checkbox_state(window, monkeypatch):
    def fail(*_):
        raise OSError("disk unavailable")

    monkeypatch.setattr("src.desktop_app.customer_window.save_registry", fail)
    auto = window.preferences.findChildren(QCheckBox)[0]
    auto.click()
    assert not auto.isChecked()
    assert window.config.get("automatic_search") is not True
    assert "could not be saved" in window.status.text()


def test_local_jobs_reuse_a_python_worker_and_report_progress(window, qt):
    workers = []
    main_thread = current_thread()

    def operation():
        workers.append(current_thread())
        window.progress_stage.emit("Checking Windows targets")
        return "ok"

    results = []
    for _ in range(2):
        window.run_job("Interpreting command", operation, results.append)
        assert window.working
        assert window.progress_timer.isActive() and window.state.text() == "Working locally"
        wait_job(qt, window)
        assert not window.progress_timer.isActive() and window.state.text() == "On-device"
    assert results == ["ok", "ok"]
    assert type(workers[0]) is Thread
    assert workers[0] is workers[1] and workers[0] is not main_thread


def test_push_to_talk_binds_spoken_choice_then_separate_confirmation(window, qt, monkeypatch):
    calls = []
    lines = []

    class Capture:
        error = None
        started_at = monotonic()
        level = 0.1

        def request_stop(self):
            calls.append("stop")

    window.daily.loaded["whisper"] = object()
    window.capture_factory = Capture
    window.config["spoken_prompts"] = True
    monkeypatch.setattr(window, "ask_voice_reply", lambda *_a, **_kw: None)
    monkeypatch.setattr(window.speech, "speak", lines.append)
    texts = iter(["Option two.", "Confirm action."])
    monkeypatch.setattr("src.desktop_app.customer_window.transcribe_capture",
                        lambda *_: ASRResult("0.1", "voice", next(texts), "ok", "test", 1))
    review = {"intent": "MOVE_FILE", "source": "report final.txt", "target": "Inbox/report final.txt",
              "token": "move", "phrase": "CONFIRM ID"}

    def answer(text):
        calls.append(text)
        return {"review": review, "clarified_proposal": {"intent": "MOVE_FILE"}}

    def execute(token, phrase, **options):
        calls.append((token, phrase, options))
        return {"status": "success", "target": "Inbox/report final.txt"}

    monkeypatch.setattr(window.service, "answer_clarification", answer)
    monkeypatch.setattr(window.service, "execute", execute)
    candidates = [{"number": n, "name": name, "detail": f"C:/{name}", "entity_id": name}
                  for n, name in enumerate(("report.txt", "report final.txt"), 1)]
    window.show_response({"dialogue": {"status": "awaiting_reply", "question": "Which file?"},
                          "candidates": candidates, "workspace_choices": candidates + [
                              {"number": 3, "name": "random.mp4", "entity_id": "other", "detail": "C:/random.mp4"}]})
    qt.processEvents()
    choices = next(x for x in window.action_panel.findChildren(QListWidget) if x.isVisible())
    assert choices.count() == 2
    assert "Option 2, report final.txt" in lines[-1]
    assert window.record_button.property("role") == "clarifyMic"
    QTest.keyPress(window.command, Qt.Key.Key_F8)
    assert window.capture is not None and calls == []
    QTest.keyRelease(window.command, Qt.Key.Key_F8)
    wait_job(qt, window)
    assert calls == ["stop", "Option two."]
    assert window.record_button.property("role") == "confirmMic"
    window.confirm_from_voice("confirm action", "stale")
    assert calls == ["stop", "Option two."]

    QTest.keyPress(window, Qt.Key.Key_F8)
    QTest.keyRelease(window, Qt.Key.Key_F8)
    wait_job(qt, window)
    assert calls[-1] == ("move", "CONFIRM ID", {"automatic_search": False})


def test_app_switch_remains_searchable_after_approval(window, monkeypatch):
    page = window.permissions
    page.inventory = [{"Name": "Calculator", "AppID": "Calc.App"},
                      {"Name": "Reader", "AppID": "Reader.App"}]
    page.refresh_apps()
    page.app_query.setText("calc.app")
    monkeypatch.setattr("src.desktop_app.customer_pages.approve", lambda *_: True)
    item = page.installed.item(0)
    assert item.text() == ""
    toggle = page.installed.itemWidget(item).findChild(AppSwitch)
    assert not toggle.isChecked()
    toggle.click()
    assert page.app_query.text() == "calc.app"
    assert page.installed.count() == 1
    assert toggle.isChecked()
    assert toggle.position == 0.0
    deadline = monotonic() + 2.0
    while toggle.position != 1.0 and monotonic() < deadline:
        QTest.qWait(10)
    assert toggle.position == 1.0
    assert window.config["apps"]["entities"][0]["windows_app_id"] == "Calc.App"


def test_typing_in_permissions_does_not_break_keyboard_dispatch(window, qt):
    page = window.permissions
    assert page.window() is window
    page.inventory = [{"Name": "Spotify", "AppID": "Spotify.App"},
                      {"Name": "Calculator", "AppID": "Calc.App"}]
    page.refresh_apps()
    window.navigate(1)
    page.app_query.setFocus()
    QTest.keyClick(page, Qt.Key.Key_S)
    QTest.keyClicks(page.app_query, "sp")
    qt.processEvents()
    assert page.app_query.text() == "sp"
    assert page.installed.count() == 1
    assert page.installed.item(0).toolTip() == "Spotify  |  Spotify.App"
    assert page.discover_button.isVisible()


def test_custom_microphone_shortcut_updates_hint_and_persists(window, qt, monkeypatch):
    press = []

    class Capture:
        error = None
        started_at = monotonic()

        def request_stop(self):
            press.append("stop")

    window.daily.loaded["whisper"] = object()
    window.capture_factory = Capture
    monkeypatch.setattr("src.desktop_app.customer_window.transcribe_capture",
                        lambda *_: ASRResult("0.1", "test", "", "no_speech", "test", 0))
    page = window.preferences
    page.shortcut_editor.setKeySequence(QKeySequence("Ctrl+F9"))
    page.save_shortcut(window)
    assert window.config["microphone_shortcut"] == "Ctrl+F9"
    assert "Ctrl+F9" in window.voice_hint.text()
    QTest.keyClick(window, Qt.Key.Key_F8)
    assert window.capture is None
    QTest.keyPress(window, Qt.Key.Key_F9, Qt.KeyboardModifier.ControlModifier)
    assert window.capture is not None
    QTest.keyRelease(window, Qt.Key.Key_F9, Qt.KeyboardModifier.ControlModifier)
    wait_job(qt, window)
    assert press == ["stop"]
    again = CustomerWindow(window.settings_path, autoload=False)
    assert again.shortcut_text() == "Ctrl+F9"
    again.close()



@pytest.mark.parametrize("purpose", ["confirm", "answer", "conflict"])
def test_hands_free_reply_without_spoken_guidance(window, monkeypatch, purpose):
    window.daily.loaded["whisper"] = object()
    capture = object()
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    monkeypatch.setattr(window.speech, "speak", lambda *_: pytest.fail("Unexpected spoken guidance"))
    monkeypatch.setattr(window, "start_recording", lambda: setattr(window, "capture", capture))
    window.set_voice_prompt(purpose)
    try:
        window.ask_voice_reply("Prompt", purpose)
        assert window.capture is capture
        assert window.voice_confirmation_started is not None
    finally:
        window.capture = None


def test_stale_yes_and_current_no_cannot_execute(window, monkeypatch):
    monkeypatch.setattr(window, "execute_review", lambda *_: pytest.fail("Action executed"))
    window.review = {"token": "active", "phrase": "CONFIRM AA"}
    window.confirm_from_voice("Yes", "stale")
    assert window.review is not None
    window.confirm_from_voice("No.", "active")
    assert window.review is None


@pytest.mark.parametrize("intent,setting", [("OPEN_APP", "automatic_open"), ("FIND_FILE", "automatic_search")])
def test_ui_needs_service_automatic_permission(window, monkeypatch, intent, setting):
    window.config[setting] = True
    monkeypatch.setattr(window, "execute_review", lambda *_a, **_k: pytest.fail("Automatic execution"))
    window.show_response({"review": {"intent": intent, "token": "r", "phrase": "CONFIRM AA"}})
    assert window.review["token"] == "r"


def test_qwen_failure_keeps_backend_selected_until_explicit_switch(window):
    window.preferences.mode.setCurrentIndex(window.preferences.mode.findData("qwen_only"))
    window.daily.loaded["distilbert"] = object()
    window.show_response({"qwen_unavailable": True, "reason": "unavailable_hardware"})
    assert window.qwen_switch.isVisible() and window.config["nlu_mode"] == "qwen_only"
    window.qwen_switch.click()
    assert window.config["nlu_mode"] == "distilbert_only"

"""Test the staged or installed Windows payload using disposable fixtures."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import TemporaryDirectory
import wave

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_inputs import verify_manifest

CASES = {
    "OPEN_APP": "Open Notepad",
    "FIND_FILE": "Find report.pdf",
    "CREATE_FOLDER": "Create a folder called Drafts in Documents",
    "COPY_FILE": "Copy report.pdf to Archive",
    "MOVE_FILE": "Move budget.xlsx to Backup",
    "RENAME_FILE": "Rename report.pdf to final.pdf",
    "NO_ACTION": "Do not move report.pdf",
    "OOS": "What is the weather tomorrow?",
}
PAYLOAD_MODULES = (
    "src.desktop_app.entrypoint", "src.desktop_app.models", "src.desktop_app.service",
    "src.desktop_app.executor", "src.desktop_app.app_verification", "src.integration.windows_apps",
    "src.nlu.unified_runtime", "src.nlu.model_backends", "src.integration.v33.pipeline",
)


def require(condition, detail):
    if not condition:
        raise RuntimeError(str(detail))


def payload_imports(root):
    sys.path.insert(0, str(root))
    locations = {}
    for name in PAYLOAD_MODULES:
        module = import_module(name)
        found = Path(module.__file__).resolve()
        expected = root.joinpath(*name.split(".")).with_suffix(".py")
        require(found == expected, f"{name} imported from {found}, expected {expected}")
        locations[name] = str(found)
    return locations


def workspace_state(root):
    state = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        attributes = getattr(path.lstat(), "st_file_attributes", 0)
        require(not path.is_symlink() and not attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                f"Unexpected link in fixtures: {key}")
        state[key] = ("file", sha256(path.read_bytes()).hexdigest()) if path.is_file() else ("directory",)
    return state


def expected_state(before, intent):
    after = before.copy()
    if intent == "CREATE_FOLDER":
        after["Documents/Drafts"] = ("directory",)
    elif intent == "COPY_FILE":
        after["Archive/report.pdf"] = before["report.pdf"]
    elif intent == "MOVE_FILE":
        after["Backup/budget.xlsx"] = after.pop("budget.xlsx")
    elif intent == "RENAME_FILE":
        after["final.pdf"] = after.pop("report.pdf")
    return after


def check_workspace(root, expected):
    actual = workspace_state(root)
    require(actual == expected, {"missing": sorted(expected.keys() - actual.keys()),
                                 "unexpected": sorted(actual.keys() - expected.keys()),
                                 "content_or_type_changed": sorted(k for k in actual.keys() & expected.keys()
                                                                   if actual[k] != expected[k])})


def run(args, report):
    import numpy as np
    import torch
    from src.desktop_app.entrypoint import configure_bundled_models
    from src.desktop_app.models import Models, R2_SHA
    from src.desktop_app.service import DesktopService
    from src.desktop_app.app_verification import visible_app_ids, visible_app_windows
    from src.integration.windows_apps import build_registry, discover_start_apps

    qwen = args.qwen_root is not None
    backend = "qwen" if qwen else "distilbert"
    expected = "2.10.0+cu128" if qwen else "2.10.0+cpu"
    require(torch.__version__ == expected and torch.cuda.is_available() == qwen, "Wrong acceptance runtime")
    models = Models()
    report.update(backend=backend, torch=torch.__version__, cuda=torch.version.cuda, cases={})
    inventory = discover_start_apps()
    matches = [item for item in inventory if item["Name"].casefold() == "notepad"]
    require(len(matches) == 1, "Acceptance requires exactly one installed Notepad entry")
    app_id = matches[0]["AppID"]
    require(app_id not in visible_app_ids(), "Close Notepad before acceptance so a new window can be observed")
    apps = build_registry(inventory, approve_ids=[app_id])

    with TemporaryDirectory(prefix="voice-action-acceptance-") as temp:
        folder = Path(temp)
        settings = folder / "settings.json"
        configure_bundled_models(settings, args.app_root / "models",
                                 qwen_models_root=args.qwen_root / "models" if qwen else None)
        spec = json.loads(settings.read_text(encoding="utf-8"))["models"]
        for component in ("whisper", "verifier", backend):
            models.load(component, spec[component])
        require(models.loaded["verifier"].model_id == "sha256:" + R2_SHA, "Wrong Verifier identity")
        if qwen:
            from bitsandbytes.nn import Linear4bit
            count = sum(isinstance(x, Linear4bit) for x in models.loaded["qwen"].model.modules())
            require(count == 252, f"Expected 252 NF4 layers, found {count}")
            report["nf4_layers"] = count
        with wave.open(str(args.wav), "rb") as wav:
            require((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (16000, 1, 2), "Invalid WAV format")
            require(0 < wav.getnframes() <= 16000 * 15, "Invalid WAV duration")
            pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
        asr = models.transcribe(pcm, duration=len(pcm) / 16000)
        require(asr.status == "ok" and re.findall(r"\w+", asr.recognized_text.casefold()) == ["open", "notepad"], asr)
        report["whisper"] = "Control750 WAV transcription passed"
        scored = 0
        for intent in (*[name for name in CASES if name != "OPEN_APP"], "REJECTED", "CANCELLED", "OPEN_APP"):
            print(f"Native acceptance: {backend} / {intent}", flush=True)
            root = folder / intent
            root.mkdir()
            for name in ("Documents", "Archive", "Backup"):
                (root / name).mkdir()
            (root / "report.pdf").write_bytes(b"report fixture")
            (root / "budget.xlsx").write_bytes(b"budget fixture")
            if intent == "REJECTED":
                (root / "Archive/report.pdf").write_bytes(b"protected existing file")
            before = workspace_state(root)
            config = {"roots": [str(root)], "apps": apps, "nlu_mode": backend + "_only",
                      "automatic_open": True, "automatic_search": True}
            service = DesktopService(models, config)
            expected_intent = {"REJECTED": "COPY_FILE", "CANCELLED": "OPEN_APP"}.get(intent, intent)
            before_apps = visible_app_ids()
            before_windows = visible_app_windows()
            if intent == "REJECTED":
                out = service.prepare(text=CASES[expected_intent])
            else:
                out = service.prepare(asr=asr) if expected_intent == "OPEN_APP" else service.prepare(text=CASES[intent])
            proposal = out["observation"].get("action_proposal")
            require(proposal and proposal["intent"] == expected_intent, out["trace"]["nlu"])
            check_workspace(root, before)
            require(app_id not in visible_app_ids() - before_apps, "Prepare opened an application")
            score = out["observation"].get("verifier_result") or {}
            if isinstance(score.get("q_sem"), float):
                require(score["model_id"] == "sha256:" + R2_SHA, "Unexpected scorer")
                scored += 1
            review = out["review"]
            if intent in {"NO_ACTION", "OOS", "REJECTED"}:
                require(review is None and service.executor is None, "Unexpected executable proposal")
                require(service.execute("invalid", None)["status"] == "blocked", "Unexpected execution")
            elif intent == "CANCELLED":
                require(review and review["app_id"] == app_id, "Wrong app in the review")
                service.cancel()
                for flags in ({}, {"automatic_open": True}):
                    require(service.execute(review["token"], review["phrase"], **flags)["status"] == "blocked",
                            "Cancelled command replayed")
            else:
                require(review, out.get("clarification", out["trace"]))
                if intent == "OPEN_APP":
                    require(review["app_id"] == app_id, "Wrong app in the review")
                result = service.execute(review["token"], review["phrase"])
                require(result["status"] == "success", result)
                if intent == "FIND_FILE":
                    require(result["matches"] == [str(root / "report.pdf")] and not result["suggestions"],
                            "Search output differs from the expected fixture")
                if intent == "OPEN_APP":
                    require(app_id in visible_app_ids() - before_apps, "Expected a new visible Notepad AppUserModelID")
                    report["observed_app_id"] = app_id
                    new_windows = [hwnd for hwnd, ids in visible_app_windows().items()
                                   if hwnd not in before_windows and app_id in ids]
                    require(len(new_windows) == 1, "Could not isolate the new Notepad window for cleanup")
                    import ctypes
                    from ctypes import wintypes
                    import time
                    post = ctypes.windll.user32.PostMessageW
                    post.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
                    require(post(new_windows[0], 0x0010, 0, 0), "Could not close the Notepad acceptance window")
                    for _ in range(30):
                        if app_id not in visible_app_ids():
                            break
                        time.sleep(.1)
                    require(app_id not in visible_app_ids(), "Acceptance Notepad window is still open")
                require(service.execute(review["token"], review["phrase"])["status"] == "blocked", "Review replayed")
            check_workspace(root, expected_state(before, intent))
            if intent != "OPEN_APP":
                require(app_id not in visible_app_ids() - before_apps, "Unexpected Notepad launch")
            report["cases"][intent] = "passed"
        require(scored, "Verifier did not emit a semantic score")
        report["verifier"] = {"model_id": models.loaded["verifier"].model_id, "scored": scored}
    models.unload()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", type=Path, required=True)
    parser.add_argument("--qwen-root", type=Path)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--audio-kind", choices=("synthetic-wav", "recorded-wav"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.error("This gate requires Windows")
    args.app_root = args.app_root.resolve()
    args.qwen_root = args.qwen_root.resolve() if args.qwen_root else None
    report = {"status": "failed", "audio_kind": args.audio_kind, "payload": str(args.app_root),
              "wav_sha256": sha256(args.wav.read_bytes()).hexdigest()}
    try:
        report["manifests"] = [verify_manifest(args.app_root, "cpu-payload-manifest.json")]
        runtime = args.app_root / "runtime"
        if args.qwen_root:
            report["manifests"].append(verify_manifest(args.qwen_root, "qwen-payload-manifest.json"))
            runtime = args.qwen_root / "gpu-runtime"
        require(Path(sys.executable).resolve().parent == runtime, "Interpreter is outside the requested payload")
        report["module_locations"] = payload_imports(args.app_root)
        run(args, report)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

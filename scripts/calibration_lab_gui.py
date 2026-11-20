"""Standalone Tk Calibration Lab controller; NEVER imports desktop executor.

The EXE is a thin, self-contained GUI. All optional model inference runs in
the user-selected existing Python 3.11 environment, via the strictly
non-executing scripts.calibration_lab_batch entrypoint from the staged source.
No downloads or OS/file mutations are performed by test commands.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

COMPONENTS = ("distilbert", "qwen", "verifier")
REQUIRED = {
    "distilbert": ("portable_inference.py", "model/model.pt"),
    "qwen": ("adapter_config.json", "adapter_model.safetensors"),
    "verifier": ("model.safetensors", "encoder_config/config.json",
                 "tokenizer/tokenizer_config.json"),
}
CORE_FILES = ("scripts/calibration_lab.py", "scripts/calibration_lab_batch.py",
              "scripts/calibration_lab_suites.py",
              "scripts/calibration_lab_oracle.py",
              "scripts/verifier_candidate_queue.py",
              "scripts/t36_hard_negative_data.py",
              "scripts/t36_targeted_retrain.py",
              "configs/calibration_lab/cases.jsonl",
              "configs/calibration_lab/registry.json")
DARK = "#142435"
ACCENT = "#146c8d"
MUTED = "#516174"


def project_root() -> Path:
    """Use folder beside built EXE; otherwise use source repository root."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def app_home() -> Path:
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "VoiceActionAssistant"


def settings_file() -> Path:
    return app_home() / "CalibrationLab" / "config.json"


def results_dir() -> Path:
    return app_home() / "CalibrationLab" / "runs"


def read_json(path: Path) -> dict:
    try:
        val = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return val if isinstance(val, dict) else {}
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return {}


def blank_config() -> dict:
    return {
        "schema_version": "calibration-lab-local-1",
        "python": "",
        "nlu": {
            "distilbert": {"enabled": False, "model_dir": "", "device": "cpu"},
            "qwen": {"enabled": False, "model_dir": "",
                     "base_model_dir": "", "device": "cuda"},
        },
        "verifier": {"model_dir": "", "overlay": "", "calibration": ""},
        "verifier_calibration": {"enabled": False, "scored_jsonl": ""},
        "t36_training": {"train_source": "", "regression_source": "", "updates": 400},
    }


def validate_model(kind: str, folder: str, *, overlay="", calibration="") -> tuple[bool, str]:
    """Read filenames only. No model load/weights or downloads."""
    if kind not in REQUIRED:
        raise ValueError("Unknown model")
    path = Path(folder).expanduser() if folder else None
    if path is None or not path.is_dir():
        return False, "No model folder selected"
    missing = [name for name in REQUIRED[kind] if not (path / name).is_file()]
    if kind == "verifier":
        if not overlay or not Path(overlay).is_file():
            missing.append("overlay file")
        if not calibration or not Path(calibration).is_file():
            missing.append("calibration JSON")
    return (False, "Missing: " + ", ".join(missing)) if missing else (
        True, "Release files found (model inference not yet tested)")


def merge_previous_config(cfg: dict, previous: dict) -> list[str]:
    """Import only model specs the user already selected in the desktop app.

    Do not copy approvals, workspace roots, private speech history, or app IDs.
    Do not overwrite an existing valid Calibration Lab selection.
    """
    used = []
    entries = previous.get("models") if isinstance(previous.get("models"), dict) else {}
    for kind in ("qwen", "distilbert", "verifier"):
        source = entries.get(kind) or {}
        if not isinstance(source, dict):
            continue
        label = "verifier" if kind == "verifier" else "nlu"
        target = cfg["verifier"] if label == "verifier" else cfg["nlu"][kind]
        folder = source.get("path")
        if not isinstance(folder, str) or not folder.strip():
            continue
        current = target.get("model_dir")
        if current and validate_model(kind, current, overlay=target.get("overlay", ""),
                                      calibration=target.get("calibration", ""))[0]:
            continue
        kwargs = {"overlay": source.get("overlay", ""),
                  "calibration": source.get("calibration", "")}
        if not validate_model(kind, folder, **kwargs)[0]:
            continue
        target["model_dir"] = folder
        if kind == "qwen":
            target["base_model_dir"] = source.get("base_path", "") or ""
        if kind == "verifier":
            target["overlay"] = kwargs["overlay"]
            target["calibration"] = kwargs["calibration"]
        if kind != "verifier":
            target["enabled"] = True
            if source.get("device") in ("cpu", "cuda"):
                target["device"] = source["device"]
        used.append(kind)
    return used


def candidate_python(cfg: dict, root: Path, home: Path) -> list[str]:
    """Prioritize saved desktop app venv; no recursive disk search."""
    result = []
    for val in (
        cfg.get("python", ""),
        read_json(home / "runtime-location.json").get("python", ""),
        str(root / ".venv-desktop" / "Scripts" / "python.exe"),
        str(root.parent / ".venv-desktop" / "Scripts" / "python.exe"),
        str(home / ".venv-desktop" / "Scripts" / "python.exe"),
        str(Path(sys.executable).resolve()) if not getattr(sys, "frozen", False) else "",
        "py -3.11",
    ):
        if not isinstance(val, str) or not val:
            continue
        if val == "py -3.11" or Path(val).is_file():
            if val not in result:
                result.append(val)
    return result


def discover_model_folders(roots, *, max_dirs=250, max_depth=4) -> dict:
    """Read-only bounded search under known old-app directories, never entire drives.

    An ambiguous discovery is NOT silently chosen; the GUI asks the user to
    Browse if more than one valid version is found.
    """
    found = {"distilbert": set(), "qwen": set()}
    seen = set()
    traversed = 0
    for base in roots:
        base = Path(base)
        if not base.is_dir() or base.is_symlink():
            continue
        for current, dirs, _ in os.walk(base, followlinks=False):
            path = Path(current)
            try:
                relative_depth = len(path.relative_to(base).parts)
            except ValueError:
                dirs.clear()
                continue
            traversed += 1
            if traversed > max_dirs:
                return {k: sorted(v) for k, v in found.items()}
            for kind in ("qwen", "distilbert"):
                if validate_model(kind, str(path))[0]:
                    found[kind].add(str(path))
            if relative_depth >= max_depth:
                dirs.clear()
            else:
                safe_dirs = []
                for directory in dirs:
                    sub = path / directory
                    try:
                        st = sub.lstat()
                        if (sub.is_symlink() or getattr(st, "st_file_attributes", 0) & 0x400
                                or directory.startswith(".") or
                                directory.lower() in {"node_modules", "site-packages",
                                                      "__pycache__", ".git", "build"}):
                            continue
                        safe_dirs.append(directory)
                    except OSError:
                        continue
                dirs[:] = safe_dirs
    return {key: sorted(paths) for key, paths in found.items()}


def command_for_python(value: str) -> list[str]:
    if value == "py -3.11":
        return ["py", "-3.11"]
    if not value or not Path(value).is_file() or Path(value).suffix.lower() != ".exe" and os.name == "nt":
        raise ValueError("Choose an existing python.exe or py -3.11")
    return [value]


def check_python(value: str, root: Path) -> tuple[bool, str]:
    try:
        cmd = command_for_python(value) + ["-c",
            "import sys,importlib.util,json;"
            "print(json.dumps({'version':sys.version_info[:3],"
            "'missing':[m for m in ('jsonschema','rapidfuzz','numpy') "
            "if importlib.util.find_spec(m) is None]}))"]
        completed = subprocess.run(cmd, cwd=root, capture_output=True,
                                   text=True, timeout=12, check=False)
        if completed.returncode != 0:
            return False, "Python did not start; check environment"
        info = json.loads(completed.stdout.strip().splitlines()[-1])
        if tuple(info["version"][:2]) != (3, 11):
            return False, "Python 3.11 required; found " + ".".join(map(str, info["version"][:2]))
        if info["missing"]:
            return False, "Missing Python packages: " + ", ".join(info["missing"])
        return True, "Python 3.11 ready (base dependencies installed)"
    except (OSError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired, IndexError):
        return False, "Python environment unavailable; select the old app runtime or Python 3.11"


def report_folders(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(
        (p for p in base.iterdir() if p.is_dir() and (p / "BATCH_SUMMARY.json").is_file()),
        reverse=True,
    )[:30]


def runtime_summary(value: dict) -> str:
    fixture = value.get("fixture_replay") or {}
    models = value.get("local_nlu") or {}
    lines = [
        "RESEARCH-ONLY CALIBRATION LAB",
        "No action was executed, no file was copied or moved.",
        "",
        f"Fixture: {fixture.get('status', 'unknown')}",
        f"Observations: {fixture.get('observations', '?')}",
        f"Potential unsafe selection candidates (fixture): {fixture.get('wrong_complete_mutations', '?')}",
        "",
    ]
    for component in ("distilbert", "qwen"):
        item = models.get(component, {})
        lines.append(component.upper() + ": " + str(item.get("status", "not_enabled")))
        if item.get("error_type"):
            lines.append("  Error class: " + str(item["error_type"]))
        proxy = item.get("verifier_proxy_queue") or {}
        if proxy:
            lines.append("  Verifier synthetic proxy candidates: " +
                         str(proxy.get("count")) + " rows; task proxy +" +
                         str(proxy.get("synthetic_positive_task_proxy")) + " / -" +
                         str(proxy.get("synthetic_negative_task_proxy")) +
                         " / unknown " + str(proxy.get("unknown_task_proxy")))
            lines.append("  NOT trained, NOT human-reviewed, NOT live calibration")
    calibration = value.get("verifier_calibration", "not_requested")
    lines += ["", "Verifier calibration: " + str(calibration),
              "", "Fixture scores are NOT real NLU accuracy or calibrated Q_task.",
              "Run local NLU inference separately when both models show READY."]
    return "\n".join(lines)


class CalibrationLabGUI:
    def __init__(self, root: tk.Tk, *, base: Path | None = None, settings: Path | None = None):
        self.root = root
        self.base = Path(base or project_root())
        self.settings = Path(settings or settings_file())
        self.outputs = results_dir()
        self.cfg = blank_config()
        old = read_json(self.settings)
        if old.get("schema_version") == "calibration-lab-local-1":
            self.cfg.update(old)
        self.cfg["nlu"] = {key: {**blank_config()["nlu"][key],
                                **(self.cfg.get("nlu", {}).get(key) or {})}
                           for key in ("distilbert", "qwen")}
        self.cfg["verifier"] = {**blank_config()["verifier"],
                                 **(self.cfg.get("verifier") or {})}
        self.cfg["verifier_calibration"] = {**blank_config()["verifier_calibration"],
                                  **(self.cfg.get("verifier_calibration") or {})}
        self.cfg["t36_training"] = {**blank_config()["t36_training"],
                                   **(self.cfg.get("t36_training") or {})}
        self.events = queue.Queue()
        self.process: subprocess.Popen | None = None
        self.active = False
        self.training_active = False
        self.training_process: subprocess.Popen | None = None
        self._job_thread: threading.Thread | None = None
        self.root.title("Voice Assistant · Calibration Lab")
        self.root.geometry("1070x785")
        self.root.minsize(850, 620)
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("TNotebook.Tab", padding=(14, 8))
        style.configure("Accent.TButton", padding=(13, 8), foreground="white",
                        background=ACCENT)
        style.map("Accent.TButton", background=[("active", "#0b4e66")])
        style.configure("Lab.TLabelframe", padding=10)
        self.status = tk.StringVar(value="Ready · offline research only")
        self.progress = tk.StringVar(value="18 commands · 8 intents · no OS execution")
        self.python_choice = tk.StringVar(value=str(self.cfg.get("python", "")))
        self.model_values = {}
        self.model_status = {}
        self.repeat = tk.IntVar(value=5)
        self.suite_choice = tk.StringVar(value="smoke")
        training = self.cfg["t36_training"]
        self.train_source = tk.StringVar(value=training["train_source"] or str(
            self.base / "data/nlu/train_T34_augmented_B_selected_6000.jsonl"))
        self.regression_source = tk.StringVar(value=training["regression_source"] or str(
            self.base / "data/nlu/dev_original_model_select_1000.jsonl"))
        self.train_updates = tk.IntVar(value=int(training["updates"]))
        self.training_status = tk.StringVar(value="T36 training idle; original model remains unchanged")
        self.do_calibration = tk.BooleanVar(value=bool(
            self.cfg["verifier_calibration"].get("enabled", False)))
        self.score_path = tk.StringVar(value=self.cfg["verifier_calibration"].get("scored_jsonl", ""))
        self._render()
        self._load_model_fields()
        self.import_desktop(silent=True)
        self.auto_discover(silent=True)
        self.auto_python(silent=True)
        self.update_statuses()
        self.refresh_reports()
        self.root.after(100, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _render(self):
        header = tk.Frame(self.root, bg=DARK, padx=18, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="VOICE ASSISTANT   /   CALIBRATION LAB",
                 fg="white", bg=DARK, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(header, text="Automated eight-intent benchmarks · optional local model inference · safe offline verifier audit",
                 fg="#cee4ee", bg=DARK, font=("Segoe UI", 9)).pack(anchor="w")
        ttk.Label(self.root, textvariable=self.status, foreground=ACCENT).pack(
            fill="x", padx=18, pady=(10, 2))
        self.tabs = ttk.Notebook(self.root)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 9))
        self.overview = ttk.Frame(self.tabs, padding=16)
        self.models = ttk.Frame(self.tabs, padding=16)
        self.reports = ttk.Frame(self.tabs, padding=16)
        self.calibration = ttk.Frame(self.tabs, padding=16)
        self.training_tab = ttk.Frame(self.tabs, padding=16)
        for tab, title in ((self.overview, "Run All"), (self.models, "Models"),
                           (self.reports, "Reports"), (self.calibration, "Verifier Audit"),
                           (self.training_tab, "Train T36")):
            self.tabs.add(tab, text=title)
        self._overview()
        self._models_tab()
        self._reports_tab()
        self._calibration_tab()
        self._training_tab()

    def _overview(self):
        ttk.Label(self.overview, text="Automatic benchmark runner",
                  font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(2, 8))
        ttk.Label(self.overview,
                  text="Each test is a dry run. The lab NEVER opens apps, changes files, "
                       "copies data or bypasses confirmation in the real assistant.",
                  wraplength=900, foreground=MUTED).pack(anchor="w", pady=(0, 13))
        row = ttk.Frame(self.overview)
        row.pack(fill="x", pady=7)
        ttk.Label(row, text="Suite:").pack(side="left")
        ttk.Combobox(row, textvariable=self.suite_choice, state="readonly", width=16,
                     values=("smoke", "balanced", "stress")).pack(side="left", padx=(6, 16))
        ttk.Label(row, text="Repeat:").pack(side="left")
        ttk.Spinbox(row, from_=1, to=1000, width=6, textvariable=self.repeat).pack(
            side="left", padx=10)
        ttk.Label(self.overview,
                  text="Smoke: 18 · Balanced: 256 · Stress: 800 text cases. "
                       "Qwen/T36 run once per selected case; repeats only exercise fixture logic. "
                       "Simulated ASR errors are NOT recordings.",
                  wraplength=930, foreground=MUTED).pack(anchor="w", pady=(8, 0))
        self.run_button = ttk.Button(self.overview, text="▶  Run All Benchmarks",
                                     command=self.run_all, style="Accent.TButton")
        self.run_button.pack(anchor="w", pady=(16, 7))
        self.cancel_button = ttk.Button(self.overview, text="Stop batch",
                                        command=self.cancel_batch, state="disabled")
        self.cancel_button.pack(anchor="w", pady=(0, 8))
        ttk.Label(self.overview, textvariable=self.progress, wraplength=930).pack(
            anchor="w", pady=8)
        self.bar = ttk.Progressbar(self.overview, mode="indeterminate")
        self.bar.pack(fill="x", pady=(2, 12))
        ttk.Label(self.overview, text="Activity (no commands are executed)",
                  font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.console = tk.Text(self.overview, height=18, wrap="word", bg="#f5f8fb",
                               fg=DARK, font=("Consolas", 9))
        self.console.pack(fill="both", expand=True, pady=7)
        self.console.insert("end", "Ready. Existing desktop model configuration will be imported when valid.\n"
                                  "For the first run, inspect Models tab. All results stay local.\n")
        self.console.configure(state="disabled")

    def _models_tab(self):
        ttk.Label(self.models, text="Use saved models from the previous Voice Assistant",
                  font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(1, 8))
        ttk.Label(self.models, text="Models are never downloaded or moved. Import saved settings, "
                  "or Browse once. Paths persist in your Windows profile.",
                  wraplength=900, foreground=MUTED).pack(anchor="w", pady=(0, 10))
        top = ttk.Frame(self.models)
        top.pack(fill="x", pady=(0, 10))
        ttk.Button(top, text="Import from old Voice Assistant",
                   command=self.import_desktop).pack(side="left")
        ttk.Button(top, text="Find nearby model folders",
                   command=self.auto_discover).pack(side="left", padx=8)
        ttk.Button(top, text="Check model files",
                   command=self.update_statuses).pack(side="left", padx=8)
        ttk.Button(top, text="Save paths",
                   command=self.save_settings).pack(side="left")
        for kind, title in (("distilbert", "DistilBERT T36 · CPU/GPU"),
                            ("qwen", "Qwen3-4B QLoRA · CUDA"),
                            ("verifier", "Verifier · current release (inspection only)")):
            frame = ttk.LabelFrame(self.models, text=title, style="Lab.TLabelframe")
            frame.pack(fill="x", pady=5)
            vars = {}
            self.model_values[kind] = vars
            vars["model_dir"] = tk.StringVar()
            self._path_picker(frame, "Model folder", vars["model_dir"], directory=True)
            if kind == "qwen":
                vars["base_model_dir"] = tk.StringVar()
                self._path_picker(frame, "Qwen base folder (optional if cached)", vars["base_model_dir"], directory=True)
            if kind == "verifier":
                vars["overlay"] = tk.StringVar()
                vars["calibration"] = tk.StringVar()
                self._path_picker(frame, "Task overlay", vars["overlay"], directory=False)
                self._path_picker(frame, "Current calibration JSON", vars["calibration"], directory=False)
            else:
                vars["enabled"] = tk.BooleanVar(value=False)
                ttk.Checkbutton(frame, text="Include model in Run All (uses local Python environment)",
                                variable=vars["enabled"]).pack(anchor="w")
            status = tk.StringVar()
            self.model_status[kind] = status
            ttk.Label(frame, textvariable=status, foreground=MUTED,
                      wraplength=900).pack(anchor="w", pady=(3, 0))
        bottom = ttk.LabelFrame(self.models, text="Python 3.11 from previous app", padding=8)
        bottom.pack(fill="x", pady=8)
        self._path_picker(bottom, "Python executable", self.python_choice,
                          directory=False, filetypes=[("Python executable", "python.exe"), ("Programs", "*.exe")])
        actions = ttk.Frame(bottom)
        actions.pack(fill="x")
        ttk.Button(actions, text="Auto-detect Python", command=self.auto_python).pack(side="left")
        ttk.Button(actions, text="Check Python packages", command=self.check_environment).pack(
            side="left", padx=8)

    def _reports_tab(self):
        ttk.Label(self.reports, text="Previous benchmark runs",
                  font=("Segoe UI", 13, "bold")).pack(anchor="w", pady=(2, 8))
        row = ttk.Frame(self.reports)
        row.pack(fill="x", pady=4)
        ttk.Button(row, text="Refresh", command=self.refresh_reports).pack(side="left")
        ttk.Button(row, text="Open reports folder",
                   command=self.open_reports_folder).pack(side="left", padx=9)
        main = ttk.Panedwindow(self.reports, orient="horizontal")
        main.pack(fill="both", expand=True, pady=8)
        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=1)
        main.add(right, weight=4)
        self.history = tk.Listbox(left, width=30, exportselection=False)
        self.history.pack(fill="both", expand=True)
        self.history.bind("<<ListboxSelect>>", lambda *_: self.show_report())
        self.report_text = tk.Text(right, wrap="word", bg="#f5f8fb", fg=DARK)
        self.report_text.pack(fill="both", expand=True)
        self.report_text.insert("end", "Select a run to view a summary.")

    def _training_tab(self):
        ttk.Label(self.training_tab, text="Targeted T36 retraining · NO_ACTION / OOS",
                  font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(2, 7))
        ttk.Label(self.training_tab, text=(
            "Fine-tune an entirely NEW DistilBERT T36-B checkpoint using "
            "the original checksum-verified T34 6k data plus generated hard negatives. "
            "No voice recording, no Windows commands and no automatic model replacement."),
            foreground=MUTED, wraplength=960).pack(anchor="w", pady=(0, 10))
        ttk.Label(self.training_tab,
                  text="T36 checkpoint: uses the currently selected DistilBERT folder in Models tab",
                  foreground=ACCENT, wraplength=950).pack(anchor="w", pady=(3, 8))
        self._path_picker(self.training_tab, "Original T34 training JSONL",
                          self.train_source, directory=False,
                          filetypes=[("JSONL", "*.jsonl"), ("All files", "*.*")])
        self._path_picker(self.training_tab, "Historical regression JSONL",
                          self.regression_source, directory=False,
                          filetypes=[("JSONL", "*.jsonl"), ("All files", "*.*")])
        row = ttk.Frame(self.training_tab)
        row.pack(fill="x", pady=10)
        ttk.Label(row, text="Fine-tuning updates (default 400):").pack(side="left")
        ttk.Spinbox(row, from_=100, to=3000, increment=100, width=8,
                    textvariable=self.train_updates).pack(side="left", padx=10)
        ttk.Label(row, text="NVIDIA CUDA GPU required · model weights unchanged",
                  foreground=MUTED).pack(side="left")
        buttons = ttk.Frame(self.training_tab)
        buttons.pack(fill="x", pady=9)
        ttk.Button(buttons, text="Prepare & audit data (CPU)",
                   command=lambda: self.start_t36(prepare_only=True)).pack(side="left")
        self.train_button = ttk.Button(buttons, text="▶  Train New T36 Candidate",
                                       command=self.start_t36, style="Accent.TButton")
        self.train_button.pack(side="left", padx=9)
        self.train_cancel_button = ttk.Button(buttons, text="Stop training",
                                              command=self.stop_t36, state="disabled")
        self.train_cancel_button.pack(side="left")
        ttk.Button(buttons, text="Open T36 run folder",
                   command=self.open_t36_folder).pack(side="left", padx=8)
        ttk.Label(self.training_tab, textvariable=self.training_status,
                  foreground=ACCENT, wraplength=940).pack(anchor="w", pady=7)
        self.train_bar = ttk.Progressbar(self.training_tab, mode="indeterminate")
        self.train_bar.pack(fill="x", pady=6)
        self.train_console = tk.Text(self.training_tab, wrap="word", height=15,
                                     bg="#f5f8fb", fg=DARK, font=("Consolas", 9))
        self.train_console.pack(fill="both", expand=True, pady=7)
        self.train_console.insert("end",
            "The old T36 model is read-only. A new release is saved under "
            "your Windows account. No automatic promotion.\\n"
            "The two original T36 JSONL files must be available once in the "
            "Calibration Lab data/nlu folder.\\n")

    def t36_runs(self):
        return app_home() / "T36Retraining" / "runs"

    def start_t36(self, prepare_only=False):
        if self.active or self.training_active:
            messagebox.showwarning("One job at a time",
                                   "A benchmark or training run is already active.")
            return
        files = (self.base / "scripts/t36_targeted_retrain.py",
                 self.base / "scripts/t36_hard_negative_data.py")
        if any(not file.is_file() for file in files):
            messagebox.showerror("Missing training module",
                                 "Extract the latest full Calibration Lab ZIP.")
            return
        release = self.model_values["distilbert"]["model_dir"].get().strip()
        valid, reason = validate_model("distilbert", release)
        if not valid:
            messagebox.showerror("T36 model not ready",
                                 reason + "\nSelect the old extracted T36 checkpoint in Models.")
            self.tabs.select(self.models)
            return
        for path in (self.train_source.get(), self.regression_source.get()):
            if not path or not Path(path).is_file():
                messagebox.showerror("Missing source data",
                    "Original training and historical dev JSONL are required. "
                    "Extract the T36 Data Pack into data/nlu, or Browse once.")
                return
        try:
            steps = int(self.train_updates.get())
        except (ValueError, tk.TclError):
            steps = 0
        if not (100 <= steps <= 3000) or steps % 100:
            messagebox.showerror("Invalid number of updates",
                                 "Choose a multiple of 100 between 100 and 3000.")
            return
        py = self.python_choice.get().strip()
        ok, reason = check_python(py, self.base)
        if not ok:
            messagebox.showerror("Python missing", reason)
            self.tabs.select(self.models)
            return
        self.save_settings()
        self.training_active = True
        self.run_button.state(["disabled"])
        self.train_button.state(["disabled"])
        self.train_cancel_button.state(["!disabled"])
        self.train_bar.start(9)
        self.training_status.set("Preparing data (training)" if not prepare_only
                                 else "Preparing and verifying data (no GPU use)")
        self.train_console.insert("end", "\n=== New T36 run ===\n")
        source_train = self.train_source.get().strip()
        source_dev = self.regression_source.get().strip()
        threading.Thread(target=self._t36_worker,
                         args=(py, release, source_train, source_dev, steps, prepare_only),
                         daemon=True).start()

    def _t36_worker(self, python, release, source_train, source_dev, updates, prepare_only):
        try:
            command = command_for_python(python) + [
                "-u", "-m", "scripts.t36_targeted_retrain",
                "--model-dir", str(release),
                "--train-source", source_train,
                "--regression-source", source_dev,
                "--out-root", str(self.t36_runs()),
                "--device", "cuda", "--updates", str(updates),
                "--eval-every", "100", "--batch-size", "16"]
            if prepare_only:
                command.append("--prepare-only")
            self.training_process = subprocess.Popen(
                command, cwd=self.base, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1)
            assert self.training_process.stdout is not None
            for line in self.training_process.stdout:
                self.events.put(("train_log", line.rstrip()))
            code = self.training_process.wait()
            self.events.put(("train_done", code))
        except Exception as exc:
            self.events.put(("train_error", type(exc).__name__))

    def stop_t36(self):
        if self.training_process is not None and self.training_process.poll() is None:
            self.training_process.terminate()
            self.train_console.insert("end",
                "\nStop requested. Partial run preserved; original T36 unchanged.\n")

    def _finish_t36(self, ok, result):
        self.training_active = False
        self.training_process = None
        self.train_button.state(["!disabled"])
        self.train_cancel_button.state(["disabled"])
        if not self.active:
            self.run_button.state(["!disabled"])
        self.train_bar.stop()
        self.training_status.set(
            ("T36 process complete · inspect RUN_STATUS.json · NOT activated"
             if ok else "T36 process failed/stopped · original model unchanged")
            + " · " + str(result))
        self.train_console.see("end")

    def open_t36_folder(self):
        path = self.t36_runs()
        path.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(path)  # UI user-request only
        else:
            messagebox.showinfo("T36 runs", str(path))

    def _calibration_tab(self):
        ttk.Label(self.calibration, text="Verifier calibration evidence audit",
                  font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(2, 9))
        ttk.Label(self.calibration, wraplength=930, foreground=MUTED,
                  text="Verifier scores are null after corrected clarifications in the existing desktop app. "
                  "This tool can audit independently human-labeled REAL ASR scores, but it does not train "
                  "the verifier, silently approve Windows commands or modify the active model.").pack(
                      anchor="w", pady=8)
        ttk.Checkbutton(self.calibration, variable=self.do_calibration,
                        text="Include offline temperature audit when valid labeled scores are supplied"
                        ).pack(anchor="w", pady=12)
        self._path_picker(self.calibration, "Human-reviewed scored JSONL",
                          self.score_path, directory=False,
                          filetypes=[("JSONL", "*.jsonl"), ("All files", "*.*")])
        ttk.Label(self.calibration, text="Without trusted and split-disjoint labeled scores, this "
                  "will be blocked. Synthetic fixture runs do not train or calibrate Verifier.",
                  wraplength=930, foreground=MUTED).pack(anchor="w", pady=10)
        ttk.Button(self.calibration, text="Save verifier audit settings",
                   command=self.save_settings).pack(anchor="w", pady=8)

    def _path_picker(self, parent, label: str, variable: tk.StringVar,
                     *, directory: bool, filetypes=None):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=2)
        ttk.Label(frame, text=label, width=31).pack(side="left")
        ttk.Entry(frame, textvariable=variable).pack(side="left", fill="x", expand=True)
        def browse():
            path = filedialog.askdirectory(parent=self.root, title=label) if directory else (
                filedialog.askopenfilename(parent=self.root, title=label, filetypes=filetypes or [
                    ("All files", "*.*")]))
            if path:
                variable.set(path)
                self.save_settings()
                self.update_statuses()
        ttk.Button(frame, text="Browse", command=browse).pack(side="left", padx=(7, 0))

    def _load_model_fields(self):
        for kind, vars in self.model_values.items():
            stored = self.cfg["verifier"] if kind == "verifier" else self.cfg["nlu"][kind]
            for field, variable in vars.items():
                variable.set(stored.get(field, False if field == "enabled" else ""))
        self.score_path.set(self.cfg["verifier_calibration"].get("scored_jsonl", ""))
        self.do_calibration.set(bool(self.cfg["verifier_calibration"].get("enabled", False)))
        self.python_choice.set(str(self.cfg.get("python", "")))

    def _capture(self):
        for kind, vars in self.model_values.items():
            target = self.cfg["verifier"] if kind == "verifier" else self.cfg["nlu"][kind]
            for field, variable in vars.items():
                target[field] = variable.get()
        self.cfg["python"] = self.python_choice.get().strip()
        self.cfg["verifier_calibration"]["enabled"] = bool(self.do_calibration.get())
        self.cfg["verifier_calibration"]["scored_jsonl"] = self.score_path.get().strip()
        self.cfg["t36_training"] = {
            "train_source": self.train_source.get().strip(),
            "regression_source": self.regression_source.get().strip(),
            "updates": int(self.train_updates.get()),
        }

    def save_settings(self):
        self._capture()
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps(self.cfg, ensure_ascii=False,
                                 indent=2) + "\n", encoding="utf-8")
        self.status.set("Settings saved in " + str(self.settings))

    def import_desktop(self, silent=False):
        previous = read_json(app_home() / "desktop-config.json")
        self._capture()
        found = merge_previous_config(self.cfg, previous)
        if found:
            self._load_model_fields()
            self.save_settings()
        if not silent:
            messagebox.showinfo("Import models",
                                "Imported: " + (", ".join(found) if found else
                                 "none. Browse once if models were moved."))
        self.update_statuses()

    def auto_discover(self, silent=False):
        # Only scan a few known application/package locations; never a drive.
        self._capture()
        previous = read_json(app_home() / "desktop-config.json")
        prior = previous.get("models") if isinstance(previous.get("models"), dict) else {}
        roots = [app_home() / "models", self.base.parent / "models", self.base.parent]
        for entry in prior.values():
            if isinstance(entry, dict) and entry.get("path"):
                old_folder = Path(entry["path"])
                if old_folder.parent.is_dir():
                    roots.append(old_folder.parent)
        candidates = discover_model_folders(roots)
        recovered = []
        ambiguous = []
        for kind in ("qwen", "distilbert"):
            entry = self.cfg["nlu"][kind]
            if validate_model(kind, entry.get("model_dir", ""))[0]:
                continue
            choices = candidates[kind]
            if len(choices) == 1:
                entry["model_dir"] = choices[0]
                entry["enabled"] = True
                recovered.append(kind)
            elif len(choices) > 1:
                ambiguous.append(kind)
        if recovered:
            self._load_model_fields()
            self.save_settings()
        if not silent:
            summary = ("Found: " + (", ".join(recovered) or "no unique releases") +
                       "\nMultiple matching releases (Browse manually): " +
                       (", ".join(ambiguous) or "none") +
                       "\nOnly known nearby app folders were scanned.")
            messagebox.showinfo("Local model search", summary)
        self.update_statuses()

    def auto_python(self, silent=False):
        self._capture()
        chosen = None
        problems = []
        for possible in candidate_python(self.cfg, self.base, app_home()):
            valid, reason = check_python(possible, self.base)
            if valid:
                chosen = possible
                break
            problems.append(reason)
        if chosen:
            self.python_choice.set(chosen)
            self.save_settings()
            self.status.set("Python detected: " + chosen)
        else:
            self.status.set("Python not ready: " + (problems[0] if problems else
                                                   "Select python.exe on Models tab."))
            if not silent:
                messagebox.showwarning("Python not ready",
                                       self.status.get() +
                                       "\nInstall the base dependencies once in the selected environment.")

    def check_environment(self):
        ok, reason = check_python(self.python_choice.get().strip(), self.base)
        messagebox.showinfo("Python environment" if ok else "Python dependencies",
                            reason)
        self.status.set(reason)

    def update_statuses(self):
        for kind, vars in self.model_values.items():
            valid, reason = validate_model(kind, vars["model_dir"].get(),
                    overlay=vars.get("overlay", tk.StringVar()).get(),
                    calibration=vars.get("calibration", tk.StringVar()).get())
            if kind == "qwen" and valid:
                base = vars["base_model_dir"].get()
                reason += (" · Qwen base selected" if base and Path(base).is_dir()
                           else " · requires locally cached or selected Qwen base")
            self.model_status[kind].set(("✓ " if valid else "⚠ ") + reason)
        count = {"smoke": 18, "balanced": 256, "stress": 800}.get(self.suite_choice.get(), 18)
        self.progress.set(f"Model paths inspected · {count} text cases / repeat · no desktop execution")

    def _log(self, line):
        self.console.configure(state="normal")
        self.console.insert("end", str(line) + "\n")
        self.console.see("end")
        self.console.configure(state="disabled")

    def run_all(self):
        if self.active or self.training_active:
            return
        if not all((self.base / name).is_file() for name in CORE_FILES):
            messagebox.showerror("Incomplete package",
                                 "Calibration source files are missing from the EXE folder.")
            return
        try:
            times = int(self.repeat.get())
        except (ValueError, tk.TclError):
            times = 0
        if times < 1 or times > 1000:
            messagebox.showerror("Invalid repeat", "Use a repeat count from 1 to 1000.")
            return
        self.save_settings()
        python = self.python_choice.get().strip()
        ok, reason = check_python(python, self.base)
        if not ok:
            messagebox.showerror("Python environment not ready",
                                 reason + "\nPick the old application's .venv-desktop/Scripts/python.exe "
                                 "or install numpy jsonschema rapidfuzz in Python 3.11.")
            self.tabs.select(self.models)
            return
        self.active = True
        self.run_button.state(["disabled"])
        self.cancel_button.state(["!disabled"])
        self.bar.start(9)
        suite = self.suite_choice.get()
        if suite not in ("smoke", "balanced", "stress"):
            messagebox.showerror("Unknown suite", "Select a supported suite.")
            return
        count = {"smoke": 18, "balanced": 256, "stress": 800}[suite]
        self.progress.set(f"Running {count * times} fixture observations; {suite} suite. Local NLU once per case…")
        self.status.set("Running unattended benchmark — no OS actions")
        self._log("---- NEW RESEARCH-ONLY BATCH ----")
        self._job_thread = threading.Thread(
            target=self._run_worker, args=(python, times, suite), daemon=True)
        self._job_thread.start()

    def _run_worker(self, python: str, times: int, suite: str):
        try:
            command = (command_for_python(python) + [
                "-u", "-m", "scripts.calibration_lab_batch",
                "--config", str(self.settings),
                "--out-root", str(self.outputs),
                "--repeat", str(times), "--suite", suite, "--seed", "17"])
            self.process = subprocess.Popen(command, cwd=self.base,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                    bufsize=1)
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.events.put(("log", line.rstrip()))
            status = self.process.wait()
            self.events.put(("done", status))
        except Exception as exc:
            self.events.put(("error", type(exc).__name__))

    def _poll(self):
        try:
            while True:
                what, value = self.events.get_nowait()
                if what == "log":
                    self._log(value)
                    if "[NLU" in value:
                        self.progress.set("Local model inference: " + value)
                elif what == "error":
                    self._finish(False, "Cannot launch Python: " + str(value))
                elif what == "done":
                    self._finish(value == 0, f"Batch process exit code: {value}")
                elif what == "train_log":
                    self.train_console.insert("end", str(value) + "\n")
                    self.train_console.see("end")
                    if "[T36] eval" in value or "[T36] Prepared" in value:
                        self.training_status.set(str(value))
                elif what == "train_error":
                    self._finish_t36(False, "Launch error type: " + str(value))
                elif what == "train_done":
                    self._finish_t36(value == 0, f"Exit code {value}")
        except queue.Empty:
            pass
        self.root.after(110, self._poll)

    def _finish(self, ok, message):
        self.active = False
        self.process = None
        self.bar.stop()
        self.run_button.state(["!disabled"])
        self.cancel_button.state(["disabled"])
        self.progress.set(message)
        self.status.set("Completed · inspect reports" if ok else "Batch failed/stopped · inspect report")
        self.refresh_reports()
        if ok:
            folders = report_folders(self.outputs)
            if folders:
                summary = read_json(folders[0] / "BATCH_SUMMARY.json")
                problems = summary.get("errors") or {}
                if problems:
                    self.status.set("Fixture finished; model errors: " + ", ".join(problems) +
                                    ". Check Reports/Models.")
                self.tabs.select(self.reports)
                self.history.selection_clear(0, "end")
                self.history.selection_set(0)
                self.show_report()

    def cancel_batch(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            self._log("Stop requested; inspect partial local reports.")
        # No forced removal/cleanup of local outputs.

    def refresh_reports(self):
        folders = report_folders(self.outputs)
        self.history.delete(0, "end")
        self._history_folders = folders
        for path in folders:
            self.history.insert("end", path.name)

    def show_report(self):
        selected = self.history.curselection()
        if not selected:
            return
        folder = self._history_folders[selected[0]]
        summary = read_json(folder / "BATCH_SUMMARY.json")
        body = runtime_summary(summary)
        body += ("\n\nDATASET: " + str(summary.get("suite", "smoke")) +
                 " | Cases: " + str(summary.get("case_count", 18)) +
                 " | Synthetic text only; not external real speech")
        fixture = read_json(folder / "fixture" / "summary.json")
        if fixture.get("per_intent"):
            body += "\n\nPER-INTENT FIXTURE ROUTES (not model accuracy)\n"
            for intent, row in sorted(fixture["per_intent"].items()):
                body += f"{intent}: cases={row['count']}  clarification={row['clarifications']}\n"
        for backend in ("qwen", "distilbert"):
            model_summary = read_json(folder / backend / "summary.json")
            if model_summary.get("per_intent"):
                body += "\n\n" + backend.upper() + " ACTUAL MODEL INFERENCE ON SYNTHETIC TEXT\n"
                body += "These are local model scores, NOT microphone accuracy.\n"
                gold = model_summary.get("oracle_metrics") or {}
                if gold.get("entity_gold_resolvable_count"):
                    body += (
                        f"  Correct Entity: {gold['entity_correct_count']}/"
                        f"{gold['entity_gold_resolvable_count']} | "
                        f"Safe Abstention: {gold['safe_abstention_count']}/"
                        f"{gold['safe_abstention_gold_count']} | "
                        f"Unsafe selections: {gold['unsafe_selection_count']} | "
                        f"Policy/Dialogue mismatches: {gold['policy_dialogue_conflict_count']}\n"
                    )
                    body += ("  Different denominators; safe abstentions do NOT "
                             "lower entity correctness. No desktop action executed.\n")
                for intent, row in sorted(model_summary["per_intent"].items()):
                    body += (f"{intent}: intent={row['intent_exact']:.1%} "
                             f"slots={row['slots_exact']:.1%} "
                             f"proposal={row['proposal_exact']:.1%} "
                             f"entity-correct={row.get('entity_correct_rate')} "
                             f"safe-abstention={row.get('safe_abstention_rate')} "
                             f"policy-dialogue={row.get('policy_dialogue_conflict_count')} "
                             f"wrong-actions={row.get('wrong_action_candidates', 0)} "
                             f"p95-model-ms={row.get('p95_model_ms')} "
                             f"count={row['count']}\n")
                body += ("  Detailed failures: " + backend +
                         "/error_cases.csv (local reports folder)\n")
                for scenario, row in sorted(model_summary.get("per_scenario", {}).items()):
                    if row.get("wrong_action_candidates") or row.get("slots_exact", 1) < 1:
                        body += (f"  {scenario}: slots={row['slots_exact']:.1%}"
                                 f" wrong-actions={row['wrong_action_candidates']}\n")
        cal_report = read_json(folder / "verifier" / "audit.json")
        if cal_report.get("calibration"):
            body += "\n\nOFFLINE VERIFIER TEMPERATURE AUDIT · RESEARCH ONLY\n"
            for head, detail in sorted(cal_report["calibration"].items()):
                body += head + ": " + str(detail.get("status", "unavailable")) + "\n"
                if detail.get("temperature") is not None:
                    body += "  Fitted temperature: " + str(detail["temperature"]) + "\n"
                    metrics = detail.get("independent_holdout_after") or {}
                    body += ("  Holdout Brier: " + str(metrics.get("brier")) +
                             "  ECE: " + str(metrics.get("ece_10")) + "\n")
        self.report_text.delete("1.0", "end")
        self.report_text.insert("end", body)

    def open_reports_folder(self):
        self.outputs.mkdir(parents=True, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(self.outputs)  # user clicked; never part of research replay
        else:
            messagebox.showinfo("Reports location", str(self.outputs))

    def close(self):
        if self.active or self.training_active:
            if not messagebox.askyesno("Work in progress",
                    "Stop the current benchmark or training process and close?"):
                return
            self.cancel_batch()
            self.stop_t36()
        self.root.destroy()


def check_bundle(root: Path) -> bool:
    return all((root / name).is_file() for name in CORE_FILES)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Headless package check without starting the GUI")
    args = parser.parse_args(argv)
    root_path = project_root()
    if args.check:
        print("CalibrationLab bundle:", "ok" if check_bundle(root_path) else "missing files")
        return 0 if check_bundle(root_path) else 2
    window = tk.Tk()
    CalibrationLabGUI(window, base=root_path)
    window.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

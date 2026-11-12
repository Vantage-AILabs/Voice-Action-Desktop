"""Tk desktop UI with daily operation, approvals and isolated Model Lab."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from src.integration.windows_apps import discover_start_apps, build_registry, save_registry
from src.shared.contracts import ASRResult
from .models import Models, COMPONENTS, inspect_release
from .service import DesktopService, observe
from .workspace import Workspace, approved_root


def config_path():
    return Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant'/'desktop-config.json'


def record(models, seconds):
    import sounddevice as sd
    import numpy as np
    samples = sd.rec(int(seconds*16000), samplerate=16000, channels=1, dtype='float32')
    sd.wait()
    return models.transcribe(np.asarray(samples[:, 0]), duration=seconds)


class App:
    def __init__(self, root):
        self.root = root
        self.path = config_path()
        self.config = {'roots': [], 'apps': build_registry([]), 'models': {}}
        if self.path.is_file():
            self.config.update(json.loads(self.path.read_text(encoding='utf-8')))
        self.daily, self.lab = Models(), Models()
        self.service = DesktopService(self.daily, self.config)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.events = queue.Queue()
        self.busy = False
        self.pending = None
        self.generation = 0
        self.discovered = []
        root.title('Voice Action Assistant')
        root.geometry('1120x820')
        self.status = tk.StringVar(value='Approve apps and workspace roots, then configure local releases in Model Lab.')
        ttk.Label(root, textvariable=self.status, wraplength=1080).pack(fill='x', padx=12, pady=10)
        tabs = ttk.Notebook(root)
        tabs.pack(fill='both', expand=True, padx=12)
        self.run_tab, self.setup_tab, self.lab_tab = [ttk.Frame(tabs, padding=12) for _ in range(3)]
        for tab, title in zip((self.run_tab, self.setup_tab, self.lab_tab), ('Assistant', 'Approvals', 'Model Lab')):
            tabs.add(tab, text=title)
        self._assistant()
        self._approvals()
        self._lab()
        root.after(100, self.poll)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def output(self, widget, payload):
        widget.delete('1.0', 'end')
        widget.insert('end', json.dumps(payload, indent=2, ensure_ascii=False, default=str))

    def job(self, label, function, done):
        if self.busy:
            return
        self.busy = True
        self.status.set(label)
        def work():
            try:
                self.events.put((done, function(), None))
            except Exception as exc:
                self.events.put((done, None, type(exc).__name__+': '+str(exc)))
        self.pool.submit(work)

    def poll(self):
        try:
            done, result, error = self.events.get_nowait()
            self.busy = False
            if error:
                self.status.set(error)
                messagebox.showerror('Operation failed', error)
            else:
                self.status.set('Ready — review the result below.')
                done(result)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def invalidate(self):
        self.generation += 1
        self.pending = None
        self.service.cancel()
        self.phrase.set('')
        self.confirm.state(['disabled'])

    def _assistant(self):
        ttk.Label(self.run_tab, text='Every action requires a fresh preview and typed confirmation. Research scores never enable execution.').pack(anchor='w')
        ttk.Button(self.run_tab, text='Load configured models for daily use', command=self.load_daily).pack(anchor='w', pady=8)
        self.text = tk.StringVar()
        ttk.Entry(self.run_tab, textvariable=self.text, width=100).pack(fill='x', pady=8)
        self.text.trace_add('write', lambda *_: self.invalidate())
        row = ttk.Frame(self.run_tab)
        row.pack(fill='x')
        ttk.Button(row, text='Interpret text / preview', command=self.prepare).pack(side='left')
        ttk.Button(row, text='Record 5 seconds / preview', command=self.microphone).pack(side='left', padx=8)
        ttk.Button(row, text='Cancel pending action', command=self.invalidate).pack(side='left')
        self.result = tk.Text(self.run_tab, height=26, wrap='word')
        self.result.pack(fill='both', expand=True, pady=10)
        ttk.Label(self.run_tab, text='Type the exact CONFIRM phrase shown in the review, then execute:').pack(anchor='w')
        self.phrase = tk.StringVar()
        ttk.Entry(self.run_tab, textvariable=self.phrase, width=60).pack(fill='x')
        self.confirm = ttk.Button(self.run_tab, text='Execute reviewed action', command=self.execute, state='disabled')
        self.confirm.pack(anchor='w', pady=8)

    def load_daily(self):
        self.invalidate()
        specs = json.loads(json.dumps(self.config['models']))
        def load():
            self.lab.unload()
            self.daily.unload()
            self.daily = Models()
            results = {}
            # Each component fails independently, preserving T36 fallback.
            for name in ('qwen', 'distilbert', 'verifier', 'whisper'):
                if name not in specs or not specs[name].get('path'):
                    results[name] = 'not configured'
                    continue
                try:
                    results[name] = self.daily.load(name, specs[name])
                except Exception as exc:
                    results[name] = type(exc).__name__+': '+str(exc)
            return results
        def done(result):
            self.service = DesktopService(self.daily, self.config)
            self.output(self.result, result)
        self.job('Loading local models; Qwen requires a CUDA GPU…', load, done)

    def prepared(self, response):
        self.output(self.result, response)
        self.pending = response.get('review')
        if self.pending:
            self.confirm.state(['!disabled'])

    def prepare(self):
        text = self.text.get()
        if not self.busy:
            self.invalidate()
            generation = self.generation
            self.job('Resolving and checking the command…', lambda: self.service.prepare(text=text),
                     lambda r: self.prepared(r) if generation == self.generation else self.invalidate())

    def microphone(self):
        if not self.busy:
            self.invalidate()
            generation = self.generation
            def run():
                asr = record(self.daily, 5)
                return self.service.prepare(asr=asr)
            self.job('Recording for 5 seconds, then transcribing…', run,
                     lambda r: self.prepared(r) if generation == self.generation else self.invalidate())

    def execute(self):
        if not self.pending or self.busy:
            return
        token, phrase = self.pending['token'], self.phrase.get()
        self.confirm.state(['disabled'])
        self.pending = None
        self.job('Executing the confirmed action and checking postconditions…',
                 lambda: self.service.execute(token, phrase), lambda r: self.output(self.result, r))

    def _approvals(self):
        ttk.Label(self.setup_tab, text='Installed apps are disabled until selected and explicitly approved. Refresh removes approval for missing apps.').pack(anchor='w')
        ttk.Button(self.setup_tab, text='Discover installed apps (Get-StartApps)', command=self.discover).pack(anchor='w', pady=8)
        self.apps = tk.Listbox(self.setup_tab, selectmode='extended', height=12, exportselection=False)
        self.apps.pack(fill='x')
        ttk.Button(self.setup_tab, text='Approve exactly the selected apps', command=self.approve_apps).pack(anchor='w', pady=8)
        self.app_summary = tk.StringVar(value='Approved: '+', '.join(x['name'] for x in self.config['apps']['entities']))
        ttk.Label(self.setup_tab, textvariable=self.app_summary, wraplength=1000).pack(anchor='w')
        ttk.Label(self.setup_tab, text='Approved file workspaces (choose dedicated local folders):').pack(anchor='w', pady=10)
        self.roots = tk.Listbox(self.setup_tab, height=6)
        self.roots.pack(fill='x')
        for p in self.config['roots']:
            self.roots.insert('end', p)
        ttk.Button(self.setup_tab, text='Choose and approve workspace folder', command=self.add_root).pack(anchor='w', pady=6)
        ttk.Button(self.setup_tab, text='Revoke selected workspace', command=self.remove_root).pack(anchor='w')

    def discover(self):
        if self.busy:
            return
        self.invalidate()
        def done(entries):
            self.discovered = entries
            self.apps.delete(0, 'end')
            approved = {x['windows_app_id'] for x in self.config['apps']['entities']}
            for i, entry in enumerate(entries):
                self.apps.insert('end', entry['Name']+' | '+entry['AppID'])
                if entry['AppID'] in approved:
                    self.apps.selection_set(i)
            # Fresh inventory revokes missing approvals; additions stay disabled.
            self.config['apps'] = build_registry(entries, previous=self.config['apps'])
            self.save()
        self.job('Reading Windows installed apps…', discover_start_apps, done)

    def approve_apps(self):
        if self.busy or not self.discovered:
            return
        chosen = [self.discovered[i] for i in self.apps.curselection()]
        if messagebox.askyesno('Approve apps', 'Enable exactly these apps?\n\n'+'\n'.join(x['Name']+' | '+x['AppID'] for x in chosen)):
            try:
                self.invalidate()
                self.config['apps'] = build_registry(self.discovered, approve_names=[x['Name'] for x in chosen])
                self.app_summary.set('Approved: '+', '.join(x['name'] for x in self.config['apps']['entities']))
                self.save()
            except ValueError as exc:
                messagebox.showerror('Approval failed', str(exc))

    def add_root(self):
        if self.busy:
            return
        value = filedialog.askdirectory(title='Choose a file workspace')
        if not value:
            return
        try:
            value = str(approved_root(value))
            if messagebox.askyesno('Approve workspace', 'Allow file search and confirmed changes within:\n'+value):
                self.invalidate()
                if value not in self.config['roots']:
                    self.config['roots'].append(value)
                    self.roots.insert('end', value)
                self.save()
        except (ValueError, OSError) as exc:
            messagebox.showerror('Invalid workspace', str(exc))

    def remove_root(self):
        if self.busy:
            return
        for i in reversed(self.roots.curselection()):
            self.config['roots'].pop(i)
            self.roots.delete(i)
        self.invalidate()
        self.save()

    def _lab(self):
        ttk.Label(self.lab_tab, text='Model Lab uses separate model instances. Lab checks cannot execute actions. Training is disabled.').pack(anchor='w')
        row = ttk.Frame(self.lab_tab)
        row.pack(fill='x', pady=8)
        self.component = tk.StringVar(value='qwen')
        selector = ttk.Combobox(row, textvariable=self.component, values=COMPONENTS, state='readonly')
        selector.pack(side='left')
        selector.bind('<<ComboboxSelected>>', lambda e: self.show_spec())
        self.fields = {}
        for key, label in [('path', 'Extracted release / adapter directory'), ('overlay', 'Verifier V3.1 overlay'),
                           ('calibration', 'Verifier calibration JSON'), ('device', 'Device: cpu or cuda')]:
            row = ttk.Frame(self.lab_tab)
            row.pack(fill='x', pady=4)
            ttk.Label(row, text=label, width=34).pack(side='left')
            value = tk.StringVar()
            self.fields[key] = value
            ttk.Entry(row, textvariable=value).pack(side='left', fill='x', expand=True)
            if key != 'device':
                ttk.Button(row, text='Browse', command=lambda k=key: self.browse(k)).pack(side='left')
        row = ttk.Frame(self.lab_tab)
        row.pack(fill='x', pady=8)
        for label, command in [('Inspect release', self.inspect), ('Load in Lab', self.load_lab),
                               ('Save selection for daily setup', self.save_spec), ('Unload Lab models', self.unload_lab)]:
            ttk.Button(row, text=label, command=command).pack(side='left', padx=3)
        self.lab_input = tk.StringVar(value='Open Notepad')
        ttk.Entry(self.lab_tab, textvariable=self.lab_input).pack(fill='x', pady=8)
        ttk.Button(self.lab_tab, text='Run component inference check', command=self.check_lab).pack(anchor='w')
        self.lab_result = tk.Text(self.lab_tab, height=16, wrap='word')
        self.lab_result.pack(fill='both', expand=True, pady=8)
        ttk.Label(self.lab_tab, text='Future training: use docs/WINDOWS_MODEL_LAB.md. Separate datasets, outputs and evaluation; no training runs from this app.').pack(anchor='w')
        self.show_spec()

    def unload_lab(self):
        self.job('Unloading Lab models…', lambda: self.lab.unload(), lambda r: self.status.set('Lab models unloaded.'))

    def show_spec(self):
        spec = self.config['models'].get(self.component.get(), {})
        for key, value in self.fields.items():
            value.set(spec.get(key, 'cpu' if key == 'device' else ''))

    def spec(self):
        return {key: value.get().strip() for key, value in self.fields.items()}

    def browse(self, key):
        value = filedialog.askdirectory() if key == 'path' else filedialog.askopenfilename()
        if value:
            self.fields[key].set(value)

    def inspect(self):
        name, spec = self.component.get(), self.spec()
        self.job('Inspecting local release files…', lambda: inspect_release(name, spec), lambda r: self.output(self.lab_result, r))

    def load_lab(self):
        name, spec = self.component.get(), self.spec()
        self.job('Loading '+name+' into the isolated Lab…', lambda: self.lab.load(name, spec), lambda r: self.output(self.lab_result, r))

    def save_spec(self):
        if self.busy:
            return
        self.config['models'][self.component.get()] = self.spec()
        self.invalidate()
        self.save()
        self.status.set('Selection saved. Use “Load configured models” in Assistant to apply it.')

    def check_lab(self):
        name, text = self.component.get(), self.lab_input.get()
        def check():
            if name == 'whisper':
                from dataclasses import asdict
                return asdict(record(self.lab, 5))
            if name == 'verifier':
                import uuid
                workspace = Workspace(self.config['roots'], self.config['apps'])
                return observe(self.lab, workspace, ASRResult('0.1', uuid.uuid4().hex, text, 'ok', 'model-lab-text', 0.0))
            return self.lab.check(name, text)
        self.job('Running isolated inference check…', check, lambda r: self.output(self.lab_result, r))

    def save(self):
        save_registry(self.config, self.path)

    def close(self):
        self.service.cancel()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()

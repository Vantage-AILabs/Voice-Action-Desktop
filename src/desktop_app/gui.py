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
from src.nlu.unified_runtime import V3_DAILY_MODES, normalize_v3_daily_mode
from .models import Models, COMPONENTS, DEVICE_OPTIONS, inspect_release, validate_spec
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
        # Migrate old primary_fallback settings to an explicitly chosen V3 model.
        # No automatic switch to T36 when Qwen fails.
        self.config['nlu_mode'] = normalize_v3_daily_mode(self.config.get('nlu_mode'))
        self.daily, self.lab = Models(), Models()
        self.service = DesktopService(self.daily, self.config)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.events = queue.Queue()
        self.busy = False
        self.pending = None
        self.generation = 0
        self.discovered = []
        self.preparation = {}
        report_path = self.path.parent/'logs/model-setup.json'
        if report_path.is_file():
            try:
                self.preparation = json.loads(report_path.read_text(encoding='utf-8-sig')).get('components',{})
            except (OSError,ValueError):
                pass
        self.model_forms = {}
        self.model_widgets = {}
        self.model_states = {}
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
        if any(v.get('status') == 'manual_required' for v in self.preparation.values()):
            tabs.select(self.lab_tab)
            self.output(self.lab_result, self.preparation)
            self.status.set('Some downloads need manual selection. Each model tab retains folder/file/ZIP choices and source links.')
        elif self.preparation and all(v.get('status') == 'ready' for v in self.preparation.values()):
            root.after(200, self.load_daily)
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
            if done is None:
                self.status.set(str(result))
                self.root.after(100, self.poll)
                return
            self.busy = False
            if error:
                self.status.set(error)
                messagebox.showerror('Operation failed', error)
            else:
                self.status.set('Ready — review the result below.')
                done(result)
            self.refresh_model_status()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def invalidate(self):
        self.generation += 1
        self.pending = None
        self.service.cancel()
        if hasattr(self, 'verifier_summary'):
            self.verifier_summary.set('Verifier: previous observation invalidated; preview again.')
        self.phrase.set('')
        self.confirmation_display.set('No active confirmation — preview a command first.')
        self.confirmation_copy.state(['disabled'])
        self.confirm.state(['disabled'])
        if hasattr(self, 'answer_button'):
            self.answer_button.state(['disabled'])
            self.dialogue_question.set('')

    def _mode_changed(self, *_):
        if self.mode.get() not in V3_DAILY_MODES:
            return
        self.invalidate()
        self.config['nlu_mode'] = self.mode.get()
        self.save()
        self.trace_summary.set('Selected '+self.mode.get()+'; old review cancelled. Compare mode never executes.')

    def _assistant(self):
        ttk.Label(self.run_tab, text='Every action requires a fresh preview and typed confirmation. Research scores never enable execution.').pack(anchor='w')
        ttk.Button(self.run_tab, text='Load configured models for daily use', command=self.load_daily).pack(anchor='w', pady=8)
        mode_row = ttk.Frame(self.run_tab)
        mode_row.pack(fill='x', pady=4)
        ttk.Label(mode_row, text='NLU model (select per request):').pack(side='left')
        self.mode = tk.StringVar(value=self.config['nlu_mode'])
        self.mode_select = ttk.Combobox(mode_row, textvariable=self.mode,
                                        state='readonly', width=28, values=V3_DAILY_MODES)
        self.mode_select.pack(side='left', padx=8)
        self.mode_select.bind('<<ComboboxSelected>>', self._mode_changed)
        ttk.Label(mode_row, text='Qwen default; T36 only when selected. Compare cannot execute.').pack(side='left')
        self.trace_summary = tk.StringVar(value='No command inspected yet.')
        ttk.Label(self.run_tab, textvariable=self.trace_summary, wraplength=1060).pack(anchor='w', pady=3)
        self.verifier_summary = tk.StringVar(value='Verifier: no new observation. Research scores cannot authorize file actions.')
        ttk.Label(self.run_tab, textvariable=self.verifier_summary, wraplength=1060).pack(anchor='w', pady=3)
        self.text = tk.StringVar()
        ttk.Entry(self.run_tab, textvariable=self.text, width=100).pack(fill='x', pady=8)
        self.text.trace_add('write', lambda *_: self.invalidate())
        row = ttk.Frame(self.run_tab)
        row.pack(fill='x')
        ttk.Button(row, text='Interpret text / preview', command=self.prepare).pack(side='left')
        ttk.Button(row, text='Record 5 seconds / preview', command=self.microphone).pack(side='left', padx=8)
        ttk.Button(row, text='Cancel pending action', command=self.invalidate).pack(side='left')
        # Keep the exact executable confirmation phrase ABOVE the long JSON.
        # This is a copy-only control, never an auto-confirmation.
        self.confirmation_panel = ttk.LabelFrame(
            self.run_tab, text='ACTION CONFIRMATION — exact phrase', padding=10)
        self.confirmation_panel.pack(fill='x', pady=(10, 6))
        ttk.Label(self.confirmation_panel, text='Copy the phrase below; paste it into the confirmation input. Review the action before executing.').pack(anchor='w')
        confirmation_row = ttk.Frame(self.confirmation_panel)
        confirmation_row.pack(fill='x', pady=(5, 4))
        self.confirmation_display = tk.StringVar(
            value='No active confirmation — preview a command first.')
        self.confirmation_entry = ttk.Entry(
            confirmation_row, textvariable=self.confirmation_display, width=44,
            state='readonly', font=('Segoe UI', 14, 'bold'))
        self.confirmation_entry.pack(side='left', fill='x', expand=True)
        self.confirmation_copy = ttk.Button(
            confirmation_row, text='Copy confirmation phrase',
            command=self.copy_confirmation, state='disabled')
        self.confirmation_copy.pack(side='left', padx=(10, 0))
        confirmation_action_row = ttk.Frame(self.confirmation_panel)
        confirmation_action_row.pack(fill='x', pady=(4, 0))
        ttk.Label(confirmation_action_row, text='Paste exact phrase here:').pack(side='left')
        self.phrase = tk.StringVar()
        self.phrase_input = ttk.Entry(
            confirmation_action_row, textvariable=self.phrase, width=24)
        self.phrase_input.pack(side='left', padx=(8, 10), fill='x', expand=True)
        self.confirm = ttk.Button(
            confirmation_action_row, text='Execute reviewed action',
            command=self.execute, state='disabled')
        self.confirm.pack(side='left')
        self.dialogue_question = tk.StringVar(value='')
        ttk.Label(self.run_tab, textvariable=self.dialogue_question, wraplength=1040).pack(anchor='w', pady=4)
        answer_row = ttk.Frame(self.run_tab)
        answer_row.pack(fill='x', pady=2)
        self.answer = tk.StringVar()
        ttk.Entry(answer_row, textvariable=self.answer, width=70).pack(side='left', fill='x', expand=True)
        self.answer_button = ttk.Button(answer_row, text='Answer clarification',
                                        command=self.answer_clarification, state='disabled')
        self.answer_button.pack(side='left', padx=8)
        ttk.Label(self.run_tab, text='Detailed observation / debug JSON (confirmation phrase is above):').pack(anchor='w', pady=(6, 0))
        self.result = tk.Text(self.run_tab, height=18, wrap='word')
        self.result.pack(fill='both', expand=True, pady=(2, 8))

    def load_daily(self):
        if self.busy:
            return
        self.invalidate()
        specs = json.loads(json.dumps(self.config['models']))
        def load():
            self.lab.unload()
            self.daily.unload()
            self.daily = Models()
            results = {}
            # Each component loads independently; NLU selection NEVER silently falls back.
            for name in ('qwen', 'distilbert', 'verifier', 'whisper'):
                if name not in specs or not specs[name].get('path'):
                    results[name] = 'not configured'
                    continue
                try:
                    self.events.put((None, 'Loading '+name+' on '+specs[name].get('device','cpu')+' for Assistant…', None))
                    results[name] = self.daily.load(name, specs[name])
                except Exception as exc:
                    results[name] = type(exc).__name__+': '+str(exc)
            return results
        def done(result):
            self.service = DesktopService(self.daily, self.config)
            self.output(self.result, result)
        self.job('Loading local models; Qwen requires a CUDA GPU…', load, done)

    def copy_confirmation(self):
        """Copy only the current exact phrase; never bypass manual confirmation."""
        if not self.pending or self.busy or not self.confirmation_copy.instate(['!disabled']):
            return
        phrase = self.pending.get('phrase')
        if not isinstance(phrase, str) or not phrase.startswith('CONFIRM '):
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(phrase)
        self.root.update_idletasks()
        self.status.set('Exact confirmation phrase copied. Review the action, paste it, then execute.')

    def prepared(self, response):
        self.output(self.result, response)
        dialogue = response.get('dialogue') or {}
        if dialogue.get('status') == 'awaiting_reply':
            candidates = response.get('candidates') or []
            names = '; '.join(str(x.get('number'))+': '+str(x.get('name'))+
                              (' ('+str(x['detail'])+')' if x.get('detail') else '')
                              for x in candidates)
            self.dialogue_question.set(
                str(dialogue.get('question') or 'Please clarify the command.')+
                ' (Answer within 3 minutes.)'+
                (' Options: '+names if names else ''))
            # A second clarification is a NEW question: do not leave the
            # previous "option one" answer in the input box.
            self.answer.set('')
            self.answer_button.state(['!disabled'])
        else:
            self.dialogue_question.set('')
            self.answer_button.state(['disabled'])
        trace = response.get('trace') or {}
        nlu, verifier, resolver = (trace.get('nlu') or {}), (trace.get('verifier') or {}), (trace.get('resolver') or {})
        attempts = ', '.join(a.get('backend','?')+':'+a.get('status','?')+
                             ' '+str(a.get('latency_ms','?'))+'ms' for a in nlu.get('attempts', []))
        self.trace_summary.set(
            'Mode: '+str(nlu.get('mode'))+' | Selected: '+str(nlu.get('selected_backend'))+
            ' | Intent: '+str(nlu.get('intent'))+
            ' | Resolver: '+str(resolver.get('status'))+
            ' | Verifier: '+str(verifier.get('state'))+
            ' | Backends: '+attempts)
        diagnostic = response.get('verification') or trace.get('verification_diagnostics') or {}
        snapshot = response.get('read_only_os_snapshot') or trace.get('read_only_os_snapshot') or {}
        def score_label(value):
            return ('unavailable' if value is None else f'{value:.3f}')
        self.verifier_summary.set(
            'Verifier [active neural heads, synthetic calibration]: Q_sem '+score_label(diagnostic.get('q_sem'))+
            ' | Q_task '+score_label(diagnostic.get('q_task'))+
            ' | Q_task enabled '+str(diagnostic.get('task_head_enabled', False))+
            ' | Why: '+str(diagnostic.get('reason_code','not_checked'))+
            ' | Filesystem snapshot: '+str(snapshot.get('status','not_checked'))+
            ' | Explicit review still required.')
        self.pending = response.get('review')
        # Only the active executor-issued phrase is displayed; never derive it
        # from request_id, proposal fingerprint or arbitrary JSON text.
        phrase = self.pending.get('phrase') if isinstance(self.pending, dict) else None
        if isinstance(phrase, str) and phrase.startswith('CONFIRM '):
            self.confirmation_display.set(phrase)
            self.confirmation_copy.state(['!disabled'])
            self.confirm.state(['!disabled'])
        else:
            self.pending = None
            self.confirmation_display.set('No active confirmation — preview a command first.')
            self.confirmation_copy.state(['disabled'])
            self.phrase.set('')
            self.confirm.state(['disabled'])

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

    def answer_clarification(self):
        if self.busy or not self.answer_button.instate(['!disabled']):
            return
        answer = self.answer.get()
        self.answer_button.state(['disabled'])
        generation = self.generation
        self.job('Rechecking your answer against the current workspace…',
                 lambda: self.service.answer_clarification(answer),
                 lambda r: self.prepared(r) if generation == self.generation else self.invalidate())

    def execute(self):
        if not self.pending or self.busy:
            return
        token, phrase = self.pending['token'], self.phrase.get()
        self.confirm.state(['disabled'])
        self.confirmation_copy.state(['disabled'])
        self.confirmation_display.set('Confirmation submitted — preview again for a new phrase.')
        self.phrase.set('')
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
        ttk.Label(self.lab_tab, text='Automatic preparation first; manual folder/file choices always remain available. Lab cannot execute desktop actions.').pack(anchor='w')
        tools = ttk.Frame(self.lab_tab)
        tools.pack(fill='x', pady=6)
        ttk.Button(tools, text='Prepare all models automatically', command=self.auto_prepare).pack(side='left')
        ttk.Button(tools, text='Save all model selections', command=self.save_all_specs).pack(side='left', padx=6)
        self.model_tabs = ttk.Notebook(self.lab_tab)
        self.model_tabs.pack(fill='x', pady=4)
        self.component = tk.StringVar(value='qwen')
        self.pages = {}
        for name in COMPONENTS:
            page = ttk.Frame(self.model_tabs, padding=8)
            self.model_tabs.add(page, text=name.capitalize())
            self.pages[str(page)] = name
            self.model_forms[name] = {}
            self.model_widgets[name] = {}
            fields = [('path', 'Model / adapter FOLDER', 'folder')]
            if name == 'qwen':
                fields.append(('base_path', 'Qwen base FOLDER (optional: cached automatically)', 'folder'))
            if name == 'verifier':
                fields += [('overlay', 'V3.1 legacy task overlay (leave blank for FULL V3)', 'overlay'),
                           ('calibration', 'V3.1 legacy calibration (leave blank for FULL V3)', 'calibration')]
            for key, label, kind in fields:
                row = ttk.Frame(page)
                row.pack(fill='x', pady=3)
                ttk.Label(row, text=label, width=44).pack(side='left')
                value = tk.StringVar()
                self.model_forms[name][key] = value
                widget = ttk.Entry(row, textvariable=value)
                widget.pack(side='left', fill='x', expand=True)
                self.model_widgets[name][key] = widget
                label = 'Choose folder' if kind == 'folder' else 'Choose file'
                ttk.Button(row, text=label, command=lambda n=name,k=key: self.browse(k,n)).pack(side='left', padx=4)
                if kind in {'overlay','calibration'}:
                    ttk.Button(row,text='Download source',command=lambda n=name,k=key:self.open_source(n,k)).pack(side='left')
            row = ttk.Frame(page)
            row.pack(fill='x', pady=3)
            ttk.Label(row, text='Device for '+name, width=44).pack(side='left')
            device = tk.StringVar()
            self.model_forms[name]['device'] = device
            selector = ttk.Combobox(row, textvariable=device, values=DEVICE_OPTIONS[name], state='readonly', width=12)
            selector.pack(side='left')
            self.model_widgets[name]['device'] = selector
            if name == 'qwen':
                ttk.Label(row, text='4-bit Qwen requires CUDA; T36 is the CPU fallback.').pack(side='left', padx=8)
            row = ttk.Frame(page)
            row.pack(fill='x', pady=6)
            for label, callback in [('Inspect files',self.inspect), ('Save this model',self.save_spec),
                                    ('Load this model in Lab',self.load_lab)]:
                ttk.Button(row,text=label,command=lambda n=name,fn=callback:fn(n)).pack(side='left',padx=3)
            ttk.Button(row,text='Import model ZIP manually',command=lambda n=name:self.import_zip(n)).pack(side='left',padx=3)
            ttk.Button(row,text='Open download source',command=lambda n=name:self.open_source(n)).pack(side='left',padx=3)
            self.model_states[name] = tk.StringVar()
            ttk.Label(page,textvariable=self.model_states[name],wraplength=1000).pack(anchor='w',pady=4)
        self.model_tabs.bind('<<NotebookTabChanged>>',lambda e:self._selected_model())
        self.model_summary = ttk.Treeview(self.lab_tab,columns=('saved','lab','daily'),show='tree headings',height=4)
        self.model_summary.heading('#0',text='Model')
        self.model_summary.column('#0',width=100,stretch=False)
        for key,label in [('saved','Preparation'),('lab','Model Lab runtime'),('daily','Assistant runtime')]:
            self.model_summary.heading(key,text=label)
            self.model_summary.column(key,width=230)
        self.model_summary.pack(fill='x',pady=6)
        for name in COMPONENTS:self.model_summary.insert('', 'end', iid=name,text=name)
        ttk.Button(self.lab_tab,text='Unload Lab models',command=self.unload_lab).pack(anchor='w')
        self.lab_input = tk.StringVar(value='Open Notepad')
        ttk.Entry(self.lab_tab,textvariable=self.lab_input).pack(fill='x',pady=6)
        ttk.Button(self.lab_tab,text='Run selected component inference check',command=self.check_lab).pack(anchor='w')
        self.lab_result = tk.Text(self.lab_tab,height=10,wrap='word')
        self.lab_result.pack(fill='both',expand=True,pady=6)
        self.show_spec()

    def _selected_model(self):
        self.component.set(self.pages[self.model_tabs.select()])

    def _runtime_label(self, models, name):
        if name in models.loaded:
            loaded = models.specs.get(name,{})
            different = any(loaded.get(k,'') != v for k,v in self.spec(name).items())
            return 'Loaded on '+loaded.get('device','cpu')+(' (different selection)' if different else '')
        if name in models.errors:
            return 'Load failed: '+models.errors[name]
        return 'Not loaded'

    def refresh_model_status(self):
        if not hasattr(self,'model_summary'):
            return
        for name in COMPONENTS:
            prepared = self.preparation.get(name,{}).get('status') or ('Selection saved' if self.config['models'].get(name,{}).get('path') else 'Not configured')
            lab = self._runtime_label(self.lab,name)
            daily = self._runtime_label(self.daily,name)
            self.model_summary.item(name,values=(prepared,lab,daily))
            self.model_states[name].set('Preparation: '+prepared+' | Lab: '+lab+' | Assistant: '+daily)

    def unload_lab(self):
        self.job('Unloading Lab models…',lambda:self.lab.unload(),lambda r:self.status.set('Lab models unloaded.'))

    def show_spec(self):
        for name,fields in self.model_forms.items():
            spec=self.config['models'].get(name,{})
            for key,value in fields.items():
                default='cuda' if name=='qwen' and key=='device' else 'cpu' if key=='device' else ''
                value.set(spec.get(key,default))
        self.refresh_model_status()

    def spec(self, name=None):
        name=name or self.component.get()
        return {key:value.get().strip() for key,value in self.model_forms[name].items()}

    def browse(self,key,name=None):
        if self.busy:return
        name=name or self.component.get()
        if key in {'path','base_path'}:
            value=filedialog.askdirectory(parent=self.root,title='Choose '+name+' '+('base model' if key=='base_path' else 'release')+' folder',mustexist=True)
        else:
            types=[('Safetensors overlay','*.safetensors')] if key=='overlay' else [('Calibration JSON','*.json')]
            value=filedialog.askopenfilename(parent=self.root,title='Choose '+name+' '+key+' FILE',filetypes=types+[('All files','*.*')])
        if value:self.model_forms[name][key].set(value)

    def inspect(self,name=None):
        name=name or self.component.get();spec=self.spec(name)
        def done(result):
            self.preparation[name]={'status':'files_ready' if result['ready_to_load'] else 'missing_files'}
            self.output(self.lab_result,result)
        self.job('Inspecting '+name+' files (this does not load the model)…',lambda:inspect_release(name,spec),done)

    def load_lab(self,name=None):
        if self.busy:return
        name=name or self.component.get();spec=self.spec(name)
        self.model_states[name].set('Loading '+name+' on '+spec['device']+'…')
        self.job('Loading '+name+' into the isolated Lab…',lambda:self.lab.load(name,spec),lambda r:self.output(self.lab_result,r))

    def save_spec(self,name=None):
        if self.busy:return
        name=name or self.component.get()
        try:
            spec=self.spec(name);validate_spec(name,spec)
            self.config['models'][name]=spec
            self.invalidate();self.save();self.refresh_model_status()
            self.status.set(name+' selection saved. Loading is a separate step; use Assistant to load daily models.')
        except ValueError as exc:messagebox.showerror('Invalid device',str(exc))

    def save_all_specs(self):
        if self.busy:return
        try:
            selections={name:self.spec(name) for name in COMPONENTS}
            for name,spec in selections.items():validate_spec(name,spec)
            self.config['models'].update(selections)
            self.invalidate();self.save();self.refresh_model_status()
            self.status.set('All four independent model selections saved.')
        except ValueError as exc:messagebox.showerror('Invalid selection',str(exc))

    def auto_prepare(self):
        if self.busy:return
        if not messagebox.askyesno('Prepare models', 'Reuse local models first, then download missing files? This may use several GiB. Private Drive files may require manual selection. Your app approvals are unchanged.'):
            return
        self.save_all_specs()
        selections=json.loads(json.dumps(self.config['models']))
        root=Path(__file__).resolve().parents[2]
        roots=[root/'models',Path.home()/'Downloads',Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant/models']
        def run():
            from .model_setup import prepare_models
            return prepare_models(selections,search_roots=roots,progress=lambda msg:self.events.put((None,msg,None)))
        def done(result):
            self.config['models'].update(result['models'])
            self.preparation.update(result['components'])
            self.save();self.show_spec();self.output(self.lab_result,result)
            self.status.set('Preparation finished. Any manual_required model still has folder/file controls available.')
        self.job('Preparing model files; no model training or desktop execution…',run,done)

    def import_zip(self,name):
        if self.busy:return
        value=filedialog.askopenfilename(parent=self.root,title='Import '+name+' model archive',filetypes=[('ZIP archive','*.zip')])
        if not value:return
        def run():
            import uuid
            from .model_setup import safe_extract,find_release
            target=Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant/models/imports'/uuid.uuid4().hex
            safe_extract(value,target)
            found=find_release(name,[target])
            if len(found)!=1:raise ValueError('Choose the extracted model folder manually; more than one or no complete release was found.')
            return found[0]
        def done(path):
            self.model_forms[name]['path'].set(path)
            self.save_spec(name)
            self.status.set(name+' archive imported and selection saved; model is not yet loaded.')
        self.job('Safely extracting '+name+' model ZIP…',run,done)

    def open_source(self,name,key=None):
        import webbrowser
        from .model_setup import MANIFEST
        entry=json.loads(MANIFEST.read_text())['components'][name]
        url = ('https://drive.google.com/file/d/'+entry['additional'][key]['drive_id']+'/view') if key else entry['source_url']
        webbrowser.open(url)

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

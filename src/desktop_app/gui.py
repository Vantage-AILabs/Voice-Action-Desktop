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
from .workspace import Workspace, approved_root, safe_name


def config_path():
    return Path(os.environ.get('LOCALAPPDATA', Path.home()))/'VoiceActionAssistant'/'desktop-config.json'


def record(models, seconds):
    import sounddevice as sd
    import numpy as np
    samples = sd.rec(int(seconds*16000), samplerate=16000, channels=1, dtype='float32')
    sd.wait()
    return models.transcribe(np.asarray(samples[:, 0]), duration=seconds)


def scrollable_list(parent, *, height, selectmode='browse'):
    frame = ttk.Frame(parent)
    box = tk.Listbox(frame, height=height, selectmode=selectmode, exportselection=False)
    vertical = ttk.Scrollbar(frame, command=box.yview)
    horizontal = ttk.Scrollbar(frame, orient='horizontal', command=box.xview)
    box.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
    box.grid(row=0, column=0, sticky='nsew')
    vertical.grid(row=0, column=1, sticky='ns')
    horizontal.grid(row=1, column=0, sticky='ew')
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    frame.pack(fill='x')
    return box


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
        self.selected_apps = set()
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
            self.voice_answer.state(['disabled'])
            self.dialogue_question.set('')
            self.choice_panel.pack_forget()
            self.conflict_panel.pack_forget()
            self.search_panel.pack_forget()
            self.review_summary.set('')

    def _mode_changed(self, *_):
        if self.mode.get() not in V3_DAILY_MODES:
            return
        self.invalidate()
        self.config['nlu_mode'] = self.mode.get()
        self.save()
        self.trace_summary.set('Selected '+self.mode.get()+'; old review cancelled. Compare mode never executes.')

    def _assistant(self):
        self.automatic_search = tk.BooleanVar(value=self.config.get('automatic_search') is True)
        ttk.Checkbutton(self.run_tab, text='Run read-only file searches automatically',
                        variable=self.automatic_search, command=self._set_automatic_search).pack(anchor='w')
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
        self.review_summary = tk.StringVar()
        ttk.Label(self.confirmation_panel, textvariable=self.review_summary,
                  wraplength=1030, justify='left').pack(anchor='w')
        ttk.Label(self.confirmation_panel, text='Check the details above, then paste the confirmation phrase to execute.').pack(anchor='w')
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
        ttk.Entry(answer_row, textvariable=self.answer, width=55).pack(side='left', fill='x', expand=True)
        self.answer_button = ttk.Button(answer_row, text='Answer clarification',
                                        command=self.answer_clarification, state='disabled')
        self.answer_button.pack(side='left', padx=8)
        self.voice_answer = ttk.Button(answer_row, text='Say answer (5 seconds)', state='disabled',
                                       command=lambda: self.answer_clarification(voice=True))
        self.voice_answer.pack(side='left')
        self.choice_panel = ttk.LabelFrame(self.run_tab, text='Choose an approved file or folder', padding=6)
        self.choice_filter = tk.StringVar()
        ttk.Label(self.choice_panel, text='Filter by name or full path').pack(anchor='w')
        ttk.Entry(self.choice_panel, textvariable=self.choice_filter).pack(fill='x')
        self.choice_rows = []
        self.visible_choices = []
        self.choice_box = scrollable_list(self.choice_panel, height=5)
        self.choice_filter.trace_add('write', lambda *_: self._filter_choices())
        self.choice_box.bind('<Double-Button-1>', lambda _: self.select_choice())
        ttk.Button(self.choice_panel, text='Choose selected path', command=self.select_choice).pack(anchor='w')
        self.conflict_panel = ttk.LabelFrame(self.run_tab, text='Destination name already exists', padding=6)
        self.conflict_text = tk.StringVar()
        ttk.Label(self.conflict_panel, textvariable=self.conflict_text, wraplength=1030,
                  justify='left').pack(anchor='w')
        conflict_row = ttk.Frame(self.conflict_panel)
        conflict_row.pack(fill='x')
        self.conflict_name = tk.StringVar()
        ttk.Entry(conflict_row, textvariable=self.conflict_name).pack(side='left', fill='x', expand=True)
        ttk.Button(conflict_row, text='Save with new name', command=self.save_with_new_name).pack(side='left')
        ttk.Button(conflict_row, text='Skip / Cancel', command=self.invalidate).pack(side='left')
        ttk.Button(conflict_row, text='Replace', state='disabled').pack(side='left')
        self.search_panel = ttk.LabelFrame(self.run_tab, text='File search results', padding=6)
        self.search_summary = tk.StringVar()
        ttk.Label(self.search_panel, textvariable=self.search_summary).pack(anchor='w')
        self.search_box = scrollable_list(self.search_panel, height=5)
        self.search_paths = []
        self.search_box.bind('<Double-Button-1>', lambda _: self.copy_search_path())
        ttk.Button(self.search_panel, text='Copy selected path', command=self.copy_search_path).pack(anchor='w')
        self.details_label = ttk.Label(self.run_tab, text='Detailed observation / debug JSON')
        self.details_label.pack(anchor='w', pady=(6, 0))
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

    def _set_automatic_search(self):
        if self.busy:
            self.automatic_search.set(self.config.get('automatic_search') is True)
            return
        self.invalidate()
        self.config['automatic_search'] = self.automatic_search.get()
        self.save()

    def _filter_choices(self):
        query = self.choice_filter.get().strip().casefold()
        self.visible_choices = [
            (number, row) for number, row in self.choice_rows
            if query in (row['name'] + ' ' + row['detail']).casefold()]
        self.choice_box.delete(0, 'end')
        for number, row in self.visible_choices:
            prefix = f'{number}. ' if number else ''
            self.choice_box.insert('end', f"{prefix}{row['name']}  |  {row['detail']}")

    def select_choice(self):
        selected = self.choice_box.curselection()
        if selected:
            self.answer_clarification(selected_id=self.visible_choices[selected[0]][1]['entity_id'])

    def save_with_new_name(self):
        if self.busy:
            return
        name = self.conflict_name.get().strip()
        try:
            safe_name(name)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        generation = self.generation
        self.job('Checking the new destination name…', lambda: self.service.resolve_conflict(name),
                 lambda r: self.prepared(r) if generation == self.generation else self.invalidate())

    def prepared(self, response):
        self.output(self.result, {k: v for k, v in response.items() if k != 'workspace_choices'})
        for panel in (self.choice_panel, self.conflict_panel, self.search_panel):
            panel.pack_forget()
        dialogue = response.get('dialogue') or {}
        if dialogue.get('status') == 'awaiting_reply':
            candidates = response.get('candidates') or []
            by_id = {row['entity_id']: (row['number'], row) for row in candidates}
            for row in response.get('workspace_choices', []):
                by_id.setdefault(row['entity_id'], (None, row))
            self.choice_rows = list(by_id.values())
            self.choice_filter.set('')
            if self.choice_rows:
                self.choice_panel.pack(fill='x', before=self.details_label)
            question = dialogue.get('question') or 'Please clarify the command.'
            if response.get('reason') == 'answer_must_identify_one_approved_entity':
                question = 'That answer did not identify one item. Choose a path or enter its exact name or full path.'
            elif dialogue.get('field') in {'source_id', 'destination_id'}:
                question += ' You can also enter an exact name or full path.'
            self.dialogue_question.set(question)
            self.answer.set('')
            self.answer_button.state(['!disabled'])
            self.voice_answer.state(['!disabled'])
        else:
            self.dialogue_question.set('')
            self.answer_button.state(['disabled'])
            self.voice_answer.state(['disabled'])
        if conflict := response.get('conflict'):
            source = conflict.get('source') or '(New folder)'
            self.conflict_text.set(f"Source  {source}\nDestination  {conflict['target']}\n"
                                   "Enter a different name and review the updated action. Overwriting is unavailable.")
            self.conflict_name.set('')
            self.conflict_panel.pack(fill='x', before=self.details_label)
        elif response.get('status') == 'blocked' or response.get('clarification'):
            if dialogue.get('status') != 'awaiting_reply':
                self.status.set(str(response.get('reason') or response.get('clarification') or 'Action blocked'))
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
            ' | Changes and app launches require confirmation.')
        self.pending = response.get('review')
        review = self.pending or {}
        details = [review.get('intent', '').replace('_', ' ').title()]
        for key, label in (('source', 'Source'), ('target', 'Destination'),
                           ('app_name', 'Application'), ('query', 'Search for')):
            if review.get(key):
                details.append(f'{label}  {review[key]}')
        self.review_summary.set('\n'.join(details))
        if review.get('intent') == 'FIND_FILE' and self.config.get('automatic_search') is True:
            self.execute(automatic_search=True)
            return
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

    def answer_clarification(self, *, selected_id=None, voice=False):
        if self.busy or not self.answer_button.instate(['!disabled']):
            return
        answer = self.answer.get()
        if selected_id is None and not voice and not answer.strip():
            self.status.set('Choose an option or enter an answer.')
            return
        generation = self.generation

        def run():
            if voice:
                asr = record(self.daily, 5)
                if asr.status != 'ok':
                    return {'status': 'speech_unavailable'}
                return self.service.answer_clarification(asr.recognized_text)
            return self.service.answer_clarification(
                '' if selected_id is not None else answer, selected_entity_id=selected_id)

        def done(result):
            if generation != self.generation:
                self.invalidate()
            elif result.get('status') == 'speech_unavailable':
                self.status.set('No usable speech. Say the answer again or select a path.')
            else:
                self.prepared(result)

        self.job('Recording your clarification…' if voice else 'Checking the selected answer…',
                 run, done)

    def execute(self, *, automatic_search=False):
        if not self.pending or self.busy:
            return
        token, phrase = self.pending['token'], self.phrase.get()
        self.confirm.state(['disabled'])
        self.confirmation_copy.state(['disabled'])
        self.confirmation_display.set('Preview again for a new confirmation.')
        self.phrase.set('')
        self.pending = None
        generation = self.generation
        self.job('Searching approved folders…' if automatic_search else
                 'Executing the confirmed action and checking the result…',
                 lambda: self.service.execute(token, phrase, automatic_search=automatic_search),
                 lambda r: self.show_execution(r) if generation == self.generation else self.invalidate())

    def show_execution(self, result):
        self.output(self.result, result)
        if result.get('operation') != 'FIND_FILE' or result.get('status') != 'success':
            self.status.set(result.get('reason') or str(result.get('status', 'Ready')).capitalize())
            return
        self.search_box.delete(0, 'end')
        self.search_paths = [(path, '') for path in result['matches']]
        self.search_paths.extend((row['path'], 'Similar  |  ') for row in result['suggestions'])
        for path, prefix in self.search_paths:
            self.search_box.insert('end', prefix + path)
        label = f"{len(result['matches'])} matches, {len(result['suggestions'])} similar names"
        self.search_summary.set(label + (' (results limited)' if result['truncated'] else ''))
        self.search_panel.pack(fill='x', before=self.details_label)

    def copy_search_path(self):
        selected = self.search_box.curselection()
        if selected:
            path = self.search_paths[selected[0]][0]
            self.root.clipboard_clear()
            self.root.clipboard_append(path)
            self.status.set('Selected path copied.')

    def _approvals(self):
        installed = ttk.LabelFrame(self.setup_tab, text='Installed apps', padding=6)
        installed.pack(fill='x')
        actions = ttk.Frame(installed)
        actions.pack(fill='x')
        ttk.Button(actions, text='Discover installed apps', command=self.discover).pack(side='left')
        self.app_filter = tk.StringVar()
        ttk.Label(actions, text='Search').pack(side='left', padx=(12, 4))
        ttk.Entry(actions, textvariable=self.app_filter).pack(side='left', fill='x', expand=True)
        self.apps = scrollable_list(installed, height=8, selectmode='extended')
        self.visible_apps = []
        self.apps.bind('<<ListboxSelect>>', lambda _: self.remember_selected_apps())
        self.app_filter.trace_add('write', lambda *_: self.filter_apps())
        row = ttk.Frame(installed)
        row.pack(fill='x')
        ttk.Button(row, text='Approve selected apps', command=self.approve_apps).pack(side='left')
        self.app_selection_count = tk.StringVar(value='0 selected')
        ttk.Label(row, textvariable=self.app_selection_count).pack(side='left', padx=8)

        approved = ttk.LabelFrame(self.setup_tab, text='Approved apps', padding=6)
        approved.pack(fill='x', pady=6)
        self.approved_apps = scrollable_list(approved, height=5, selectmode='extended')
        ttk.Button(approved, text='Revoke selected app approvals', command=self.revoke_apps).pack(anchor='w')

        folders = ttk.LabelFrame(self.setup_tab, text='Approved workspace folders', padding=6)
        folders.pack(fill='x')
        self.root_filter = tk.StringVar()
        ttk.Label(folders, text='Search full paths').pack(anchor='w')
        ttk.Entry(folders, textvariable=self.root_filter).pack(fill='x')
        self.roots = scrollable_list(folders, height=6, selectmode='extended')
        self.root_filter.trace_add('write', lambda *_: self.filter_roots())
        row = ttk.Frame(folders)
        row.pack(fill='x')
        ttk.Button(row, text='Approve workspace folder', command=self.add_root).pack(side='left')
        ttk.Button(row, text='Revoke selected folders', command=self.remove_root).pack(side='left', padx=6)
        self.refresh_approved_apps()
        self.filter_roots()

    def remember_selected_apps(self):
        visible_ids = {entry['AppID'] for entry in self.visible_apps}
        self.selected_apps.difference_update(visible_ids)
        self.selected_apps.update(self.visible_apps[i]['AppID'] for i in self.apps.curselection())
        self.app_selection_count.set(f'{len(self.selected_apps)} selected (including filtered rows)')

    def filter_apps(self):
        approved_ids = {entry['windows_app_id'] for entry in self.config['apps']['entities']}
        query = self.app_filter.get().casefold().strip()
        self.visible_apps = [
            entry for entry in self.discovered if entry['AppID'] not in approved_ids
            and query in (entry['Name'] + ' ' + entry['AppID']).casefold()]
        self.apps.delete(0, 'end')
        for i, entry in enumerate(self.visible_apps):
            self.apps.insert('end', entry['Name'] + '  |  ' + entry['AppID'])
            if entry['AppID'] in self.selected_apps:
                self.apps.selection_set(i)
        self.app_selection_count.set(f'{len(self.selected_apps)} selected (including filtered rows)')

    def refresh_approved_apps(self):
        installed_ids = {entry['AppID'] for entry in self.discovered}
        self.approved_apps.delete(0, 'end')
        for entry in self.config['apps']['entities']:
            app_id = entry['windows_app_id']
            suffix = '  (not in current inventory)' if self.discovered and app_id not in installed_ids else ''
            self.approved_apps.insert('end', entry['name'] + '  |  ' + app_id + suffix)

    def discover(self):
        if self.busy:
            return

        def done(entries):
            self.discovered = entries
            self.selected_apps.intersection_update(entry['AppID'] for entry in entries)
            self.filter_apps()
            self.refresh_approved_apps()

        self.job('Reading Windows installed apps…', discover_start_apps, done)

    def approve_apps(self):
        if self.busy:
            return
        self.remember_selected_apps()
        chosen = [entry for entry in self.discovered if entry['AppID'] in self.selected_apps]
        if not chosen:
            return
        names = '\n'.join(entry['Name'] + '  |  ' + entry['AppID'] for entry in chosen)
        if messagebox.askyesno('Approve apps', 'Allow these apps to be opened after confirmation?\n\n' + names):
            self.change_app_approvals(approve_ids=[entry['AppID'] for entry in chosen])
            self.selected_apps.clear()
            self.filter_apps()

    def revoke_apps(self):
        if self.busy:
            return
        chosen = [self.config['apps']['entities'][i] for i in self.approved_apps.curselection()]
        if not chosen:
            return
        names = '\n'.join(entry['name'] + '  |  ' + entry['windows_app_id'] for entry in chosen)
        if messagebox.askyesno('Revoke app approvals', 'Revoke approval for these apps?\n\n' + names):
            self.change_app_approvals(revoke_ids=[entry['windows_app_id'] for entry in chosen])
            self.filter_apps()

    def change_app_approvals(self, **changes):
        try:
            registry = build_registry(self.discovered, previous=self.config['apps'],
                                      preserve_unavailable=True, **changes)
            self.invalidate()
            self.config['apps'] = registry
            self.save()
            self.refresh_approved_apps()
        except (ValueError, OSError) as exc:
            messagebox.showerror('Approval failed', str(exc))

    def filter_roots(self):
        query = self.root_filter.get().casefold().strip()
        self.visible_roots = [path for path in self.config['roots'] if query in path.casefold()]
        self.roots.delete(0, 'end')
        for path in self.visible_roots:
            self.roots.insert('end', path)

    def add_root(self):
        if self.busy:
            return
        value = filedialog.askdirectory(title='Choose a file workspace')
        if not value:
            return
        try:
            value = str(approved_root(value))
            if value in self.config['roots']:
                return
            if messagebox.askyesno('Approve workspace', 'Allow file search and confirmed changes within:\n'+value):
                self.invalidate()
                self.config['roots'].append(value)
                self.save()
                self.filter_roots()
        except (ValueError, OSError) as exc:
            messagebox.showerror('Invalid workspace', str(exc))

    def remove_root(self):
        if self.busy:
            return
        chosen = {self.visible_roots[i] for i in self.roots.curselection()}
        if not chosen:
            return
        if messagebox.askyesno('Revoke workspace approvals',
                               'Remove access to these folders?\n\n' + '\n'.join(sorted(chosen))):
            self.invalidate()
            self.config['roots'] = [path for path in self.config['roots'] if path not in chosen]
            self.save()
            self.filter_roots()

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

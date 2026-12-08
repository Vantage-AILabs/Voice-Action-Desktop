"""Real Tk widgets on Windows, isolated settings, no model weights or OS actions."""
import os
import tkinter as tk
import pytest

pytestmark=pytest.mark.skipif(os.name!='nt',reason='Windows Tk UI regression')


@pytest.fixture
def app(tmp_path,monkeypatch):
    import src.desktop_app.gui as gui
    monkeypatch.setattr(gui,'config_path',lambda:tmp_path/'settings.json')
    try:
        root=tk.Tk()
    except tk.TclError as exc:
        # GitHub's Windows hosted Python occasionally has an incomplete Tcl/Tk
        # directory. Do not confuse this runner limitation with an app failure.
        # This explicit skip must be replaced by a real-machine GUI smoke gate.
        pytest.skip('Windows runner Tcl/Tk unavailable; manual GUI smoke required: '
                    +str(exc).splitlines()[0])
    application=gui.App(root)
    root.update_idletasks()
    yield application,gui
    application.close()


def test_independent_tabs_preserve_device_and_path_before_and_after_save(app):
    a,_=app
    a.model_forms['qwen']['path'].set('D:/Qwen adapter')
    a.model_forms['qwen']['device'].set('cuda')
    a.model_forms['whisper']['path'].set('D:/Whisper')
    a.model_forms['whisper']['device'].set('cpu')
    a.model_tabs.select(0);a._selected_model()
    a.model_tabs.select(1);a._selected_model()
    assert a.spec('qwen')['path']=='D:/Qwen adapter'
    assert a.spec('qwen')['device']=='cuda'
    assert a.spec('whisper')['device']=='cpu'
    a.save_all_specs()
    a.show_spec()
    assert a.spec('qwen')['device']=='cuda'
    assert a.spec('whisper')['device']=='cpu'
    assert str(a.model_widgets['whisper']['device'].cget('state'))=='readonly'


def test_verifier_files_and_model_folders_use_different_dialogs(app,monkeypatch):
    a,gui=app;calls=[]
    def directory(**kw):calls.append(('folder',kw));return 'D:/Verifier'
    def file(**kw):calls.append(('file',kw));return 'D:/chosen.file'
    monkeypatch.setattr(gui.filedialog,'askdirectory',directory)
    monkeypatch.setattr(gui.filedialog,'askopenfilename',file)
    a.browse('path','verifier');a.browse('overlay','verifier');a.browse('calibration','verifier')
    assert [x[0] for x in calls]==['folder','file','file']
    assert calls[1][1]['filetypes'][0][1]=='*.safetensors'
    assert calls[2][1]['filetypes'][0][1]=='*.json'
    assert a.spec('verifier')['path']=='D:/Verifier'
    assert a.spec('qwen')['path']==''


def test_loaded_and_unloaded_status_is_always_visible(app):
    a,_=app
    a.daily.loaded['whisper']=object()
    a.daily.specs['whisper']={'path':'','device':'cpu'}
    a.refresh_model_status()
    assert 'Loaded on cpu' in a.model_summary.item('whisper','values')[2]
    assert a.model_summary.item('qwen','values')[1]=='Not loaded'
    a.daily.loaded.clear();a.refresh_model_status()
    assert a.model_summary.item('whisper','values')[2]=='Not loaded'


def test_v2_nlu_mode_selector_is_saved_and_invalidate_review(app):
    import json
    a,_ = app
    assert a.mode.get() == 'qwen_only'
    a.mode.set('distilbert_only')
    a._mode_changed()
    assert a.config['nlu_mode'] == 'distilbert_only'
    assert json.loads(a.path.read_text(encoding='utf-8'))['nlu_mode'] == 'distilbert_only'
    a.mode.set('compare_no_execute')
    a._mode_changed()
    assert a.config['nlu_mode'] == 'compare_no_execute'
    assert a.pending is None
    assert a.confirm.instate(['disabled'])
    assert 'never executes' in a.trace_summary.get()


def test_v3_old_fallback_setting_is_migrated_to_explicit_qwen(tmp_path, monkeypatch):
    import json
    import src.desktop_app.gui as gui
    path = tmp_path/'settings.json'
    path.write_text(json.dumps({'nlu_mode': 'primary_fallback'}), encoding='utf-8')
    monkeypatch.setattr(gui, 'config_path', lambda: path)
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip('Windows Tk unavailable: ' + str(exc).splitlines()[0])
    try:
        application = gui.App(root)
        assert application.mode.get() == 'qwen_only'
        assert application.config['nlu_mode'] == 'qwen_only'
        values = tuple(application.mode_select.cget('values'))
        assert values == ('qwen_only', 'distilbert_only', 'compare_no_execute')
        assert 'primary_fallback' not in values
    finally:
        application.close()


def test_v3_confirmation_phrase_above_json_is_copyable_not_auto_filled(app):
    a, _ = app
    review = {'token': 'opaque-request-token', 'phrase': 'CONFIRM A1B2C3D4',
              'intent': 'OPEN_APP', 'app_name': 'Notepad'}
    a.prepared({'review': review, 'trace': {}, 'observation': {}})
    assert a.confirmation_display.get() == 'CONFIRM A1B2C3D4'
    assert a.confirmation_panel.winfo_manager() == 'pack'
    # Tk geometry can still be 0 before the event loop runs; inspect pack order.
    packed = a.run_tab.pack_slaves()
    assert packed.index(a.confirmation_panel) < packed.index(a.result)
    assert str(a.confirmation_entry.cget('state')) == 'readonly'
    assert a.confirmation_copy.instate(['!disabled'])
    assert a.confirm.instate(['!disabled'])
    assert a.phrase.get() == ''  # never automatically confirm
    a.copy_confirmation()
    assert a.root.clipboard_get() == 'CONFIRM A1B2C3D4'
    assert a.phrase.get() == ''  # copying never auto-submits an action
    a.invalidate()
    assert a.pending is None
    assert a.phrase.get() == ''
    assert a.confirmation_copy.instate(['disabled'])
    assert a.confirm.instate(['disabled'])
    assert 'No active confirmation' in a.confirmation_display.get()


def test_v3_confirm_phrase_is_replaced_and_cleared_after_non_action(app):
    a, _ = app
    a.prepared({'review': {'token': 'old-token', 'phrase': 'CONFIRM 01234567'}, 'trace': {}})
    assert a.confirmation_display.get() == 'CONFIRM 01234567'
    a.prepared({'review': {'token': 'new-token', 'phrase': 'CONFIRM 89ABCDEF'}, 'trace': {}})
    assert a.confirmation_display.get() == 'CONFIRM 89ABCDEF'
    a.phrase.set('CONFIRM 01234567')
    a.prepared({'review': None, 'trace': {}, 'dialogue': {'status': 'awaiting_reply',
                'question': 'Which approved app?'}})
    assert a.confirmation_copy.instate(['disabled'])
    assert a.confirm.instate(['disabled'])
    assert a.pending is None
    assert a.phrase.get() == ''
    assert 'No active confirmation' in a.confirmation_display.get()


def test_approval_selection_survives_filter_and_discovery_does_not_revoke(app, monkeypatch):
    a, gui = app
    previous = gui.build_registry([{'Name': 'Unavailable', 'AppID': 'Missing.App'}],
                                  approve_ids=['Missing.App'])
    a.config['apps'] = previous
    a.discovered = [{'Name': 'Same Name', 'AppID': 'One.App'},
                    {'Name': 'Same Name', 'AppID': 'Two.App'}]
    a.filter_apps()
    a.apps.selection_set(0)
    a.remember_selected_apps()
    a.app_filter.set('Two.App')
    a.apps.selection_set(0)
    a.remember_selected_apps()
    a.app_filter.set('One.App')
    assert a.selected_apps == {'One.App', 'Two.App'}
    assert a.apps.curselection() == (0,)

    monkeypatch.setattr(a, 'job', lambda _, function, done: done(function()))
    monkeypatch.setattr(gui, 'discover_start_apps', lambda: a.discovered)
    monkeypatch.setattr(gui.messagebox, 'askyesno', lambda *_: True)
    a.discover()
    assert a.config['apps'] == previous
    a.approve_apps()
    assert {x['windows_app_id'] for x in a.config['apps']['entities']} == {
        'Missing.App', 'One.App', 'Two.App'}


def test_filtered_choice_submits_stable_id(app, monkeypatch):
    a, _ = app
    rows = [{'number': 1, 'entity_id': 'first', 'name': 'Notes.txt', 'detail': r'C:\East\Notes.txt'},
            {'number': 2, 'entity_id': 'second', 'name': 'Notes.txt', 'detail': r'C:\West\Notes.txt'}]
    a.prepared({'dialogue': {'status': 'awaiting_reply', 'field': 'source_id'},
                'candidates': rows, 'review': None})
    a.choice_filter.set('West')
    assert a.choice_box.get(0).startswith('2. Notes.txt')
    selected = []
    monkeypatch.setattr(a, 'answer_clarification', lambda *, selected_id: selected.append(selected_id))
    a.choice_box.selection_set(0)
    a.select_choice()
    assert selected == ['second']

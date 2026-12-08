"""Real temporary filesystem tests for gates; native Windows tests are separate."""
from contextlib import nullcontext
import os
from pathlib import Path
import shutil
import pytest

from src.desktop_app.workspace import Workspace, SafetyError, checked_path, approved_root, safe_name
from src.desktop_app.executor import ConfirmedExecutor
from src.integration.windows_apps import build_registry
from src.resolver.er_runtime import Resolver


class PortableTestFiles:
    """Exercises actual filesystem effects on Linux, not Windows handle semantics."""
    @staticmethod
    def guard(paths):
        return nullcontext()

    def perform(self, p):
        if p.intent == 'CREATE_FOLDER':
            p.target.mkdir(exist_ok=False)
        elif p.intent == 'COPY_FILE':
            with p.source.open('rb') as src, p.target.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        else:
            # Test-only POSIX equivalent with no-replace hard link, then unlink.
            os.link(p.source, p.target)
            p.source.unlink()


@pytest.fixture
def setup(tmp_path):
    root = tmp_path/'workspace'
    root.mkdir()
    (root/'a.txt').write_text('original')
    (root/'dest').mkdir()
    w = Workspace([root], build_registry([]))
    return root, w


def proposal(w, intent='COPY_FILE'):
    slots = {'COPY_FILE': [('SOURCE','a.txt'),('DESTINATION','dest')],
             'MOVE_FILE': [('SOURCE','a.txt'),('DESTINATION','dest')],
             'RENAME_FILE': [('SOURCE','a.txt'),('NEW_NAME','renamed.txt')],
             'CREATE_FOLDER': [('NEW_NAME','new folder'),('DESTINATION','dest')],
             'FIND_FILE': [('QUERY','a.txt')], 'NO_ACTION': [], 'OOS': []}[intent]
    p, _ = Resolver(w.registry).resolve_action({'intent':intent,'slots':[{'role':k,'value':v} for k,v in slots]}, request_id='one')
    return p


@pytest.mark.parametrize('intent',['COPY_FILE','MOVE_FILE','RENAME_FILE','CREATE_FOLDER','FIND_FILE'])
def test_confirmed_operation_has_real_verified_postconditions(setup, intent):
    root,w = setup
    executor = ConfirmedExecutor(w, files=PortableTestFiles())
    review = executor.prepare(proposal(w,intent))
    assert not (root/'dest'/'a.txt').exists()
    result = executor.execute(review.token,review.phrase)
    assert result['status']=='success', result
    assert all(result['verified_postconditions'].values())
    assert executor.execute(review.token,review.phrase)['status']=='blocked'


def test_wrong_confirmation_consumes_review(setup):
    root,w=setup
    e=ConfirmedExecutor(w,files=PortableTestFiles())
    r=e.prepare(proposal(w))
    assert e.execute(r.token,'yes')['status']=='blocked'
    assert e.execute(r.token,r.phrase)['status']=='blocked'
    assert not (root/'dest'/'a.txt').exists()


def test_expiry_and_cancel(setup):
    _,w=setup
    now=[0]
    e=ConfirmedExecutor(w,files=PortableTestFiles(),clock=lambda:now[0])
    r=e.prepare(proposal(w))
    now[0]=121
    assert e.execute(r.token,r.phrase)['status']=='blocked'
    r=e.prepare(proposal(w))
    e.cancel_all()
    assert e.execute(r.token,r.phrase)['status']=='blocked'


@pytest.mark.parametrize('change',['source','collision','parent'])
def test_stale_filesystem_refused(setup,change):
    root,w=setup
    e=ConfirmedExecutor(w,files=PortableTestFiles())
    r=e.prepare(proposal(w))
    if change=='source':
        (root/'a.txt').write_text('tampered')
    elif change=='collision':
        (root/'dest'/'a.txt').write_text('must survive')
    else:
        (root/'dest').rename(root/'old_dest')
        (root/'dest').mkdir()
    assert e.execute(r.token,r.phrase)['status']=='failed'
    assert (root/'a.txt').exists()
    if change=='collision':
        assert (root/'dest'/'a.txt').read_text()=='must survive'


@pytest.mark.parametrize('name',['..','../escape','x:y','CON','COM¹','bad.','bad ', 'x\\y','a/b','NUL.txt'])
def test_windows_unsafe_names(name):
    with pytest.raises(SafetyError): safe_name(name)


def test_paths_cannot_escape_workspace(setup, tmp_path):
    root,w=setup
    with pytest.raises(SafetyError): checked_path(root/'..'/'escape',w.roots,exists=False)
    with pytest.raises(SafetyError): checked_path(tmp_path/'outside',w.roots,exists=False)


def test_symlinks_are_excluded(setup, tmp_path):
    root, w = setup
    outside = tmp_path / 'outside'
    outside.mkdir()
    try:
        (root / 'link').symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if os.name != 'nt' or getattr(exc, 'winerror', None) != 1314:
            raise
        pytest.skip('Windows does not grant symbolic-link creation to this test user')
    with pytest.raises(SafetyError): checked_path(root/'link'/'new',w.roots,exists=False)
    assert all('link' not in Path(r.get('canonical_location','')).parts for r in Workspace([root],build_registry([])).registry.records)


def test_hardlinks_rejected(setup):
    root,w=setup
    os.link(root/'a.txt',root/'other.txt')
    with pytest.raises(SafetyError): ConfirmedExecutor(w).prepare(proposal(w))


@pytest.mark.parametrize('intent',['NO_ACTION','OOS'])
def test_nonactions_never_prepare(setup,intent):
    _,w=setup
    with pytest.raises(SafetyError): ConfirmedExecutor(w).prepare(proposal(w,intent))


def test_missing_destination_and_stale_registry(setup):
    _,w=setup
    p=proposal(w,'CREATE_FOLDER')
    p['arguments']['destination_id']=None
    with pytest.raises(SafetyError): ConfirmedExecutor(w).prepare(p)
    p=proposal(w)
    p['workspace_version']='stale'
    with pytest.raises(SafetyError): ConfirmedExecutor(w).prepare(p)


def test_verification_catches_backend_noop(setup):
    _,w=setup
    class Noop(PortableTestFiles):
        def perform(self,p): pass
    e=ConfirmedExecutor(w,files=Noop())
    r=e.prepare(proposal(w))
    assert e.execute(r.token,r.phrase)['status']=='failed'


def test_proposal_mutation_after_preview_cannot_change_operation(setup):
    root,w=setup
    p=proposal(w)
    e=ConfirmedExecutor(w,files=PortableTestFiles())
    r=e.prepare(p)
    p['intent']='MOVE_FILE'
    p['arguments']['destination_id']='evil'
    assert e.execute(r.token,r.phrase)['status']=='success'
    assert (root/'a.txt').exists()


def test_default_native_backend_refuses_non_windows(setup):
    if os.name=='nt': pytest.skip('non-Windows gate')
    _,w=setup
    e=ConfirmedExecutor(w)
    r=e.prepare(proposal(w))
    assert e.execute(r.token,r.phrase)['status']=='failed'


def test_duplicate_filename_requires_clarification(setup):
    root,_=setup
    (root/'dest'/'a.txt').write_text('different')
    w=Workspace([root],build_registry([]))
    p=proposal(w)
    assert p['resolution_status']=='ambiguous'
    with pytest.raises(SafetyError): ConfirmedExecutor(w).prepare(p)


def test_no_apps_approved_implicitly():
    registry=build_registry([{'Name':'Notepad','AppID':'Microsoft.Notepad_123!App'}])
    assert registry['entities']==[]

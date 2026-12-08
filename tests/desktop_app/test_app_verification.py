from src.desktop_app.executor import ConfirmedExecutor
from src.desktop_app.workspace import Workspace
from src.integration.windows_apps import build_registry
from src.resolver.er_runtime import Resolver
import src.desktop_app.executor as module


def test_launch_submission_without_window_proof_is_unverified(monkeypatch):
    inventory=[{'Name':'Notes','AppID':'Example.Notes_123!App'}]
    apps=build_registry(inventory,approve_names=['Notes'])
    w=Workspace([],apps)
    p,_=Resolver(w.registry).resolve_action({'intent':'OPEN_APP','slots':[{'role':'APP','value':'Notes'}]},request_id='app-check')
    e=ConfirmedExecutor(w,inventory=lambda:inventory)
    r=e.prepare(p)
    monkeypatch.setattr(module,'launch_confirmed_manual_app',lambda *_:{'status':'launch_requested'})
    monkeypatch.setattr(module,'verify_app',lambda *_:{'requested_app_window_visible':False})
    result=e.execute(r.token,r.phrase)
    assert result['status']=='unverified'
    assert result['reason_code']=='window_not_verified'


def test_removed_app_never_reaches_launcher(monkeypatch):
    inventory=[{'Name':'Notes','AppID':'Example.Notes_123!App'}]
    apps=build_registry(inventory,approve_names=['Notes'])
    w=Workspace([],apps)
    p,_=Resolver(w.registry).resolve_action({'intent':'OPEN_APP','slots':[{'role':'APP','value':'Notes'}]},request_id='app-check')
    e=ConfirmedExecutor(w,inventory=lambda:list(inventory))
    r=e.prepare(p)
    inventory.clear()
    def forbidden(*_): raise AssertionError('Launcher must not run')
    monkeypatch.setattr(module,'launch_confirmed_manual_app',forbidden)
    assert e.execute(r.token,r.phrase)['status']=='failed'

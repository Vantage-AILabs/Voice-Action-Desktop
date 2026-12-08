"""Runs real native I/O on Windows in disposable pytest folders only."""
import os
import pytest
from src.desktop_app.executor import ConfirmedExecutor
from src.desktop_app.workspace import Workspace
from src.integration.windows_apps import build_registry
from src.resolver.er_runtime import Resolver

pytestmark=pytest.mark.skipif(os.name!='nt',reason='Requires real Windows native filesystem')


@pytest.mark.parametrize('intent',['COPY_FILE','MOVE_FILE','RENAME_FILE','CREATE_FOLDER','FIND_FILE'])
def test_native_confirmed_operations(tmp_path,intent):
    root=tmp_path/'workspace'
    root.mkdir()
    (root/'source.txt').write_text('native content')
    (root/'destination').mkdir()
    w=Workspace([root],build_registry([]))
    slots={'COPY_FILE':[('SOURCE','source.txt'),('DESTINATION','destination')],
           'MOVE_FILE':[('SOURCE','source.txt'),('DESTINATION','destination')],
           'RENAME_FILE':[('SOURCE','source.txt'),('NEW_NAME','renamed.txt')],
           'CREATE_FOLDER':[('DESTINATION','destination'),('NEW_NAME','new folder')],
           'FIND_FILE':[('QUERY','source')]}[intent]
    p,_=Resolver(w.registry).resolve_action({'intent':intent,'slots':[{'role':k,'value':v} for k,v in slots]},request_id='native')
    e=ConfirmedExecutor(w)
    r=e.prepare(p)
    result=e.execute(r.token,r.phrase)
    assert result['status']=='success',result
    assert all(result['verified_postconditions'].values())

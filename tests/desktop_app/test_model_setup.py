import io
import json
from pathlib import Path
import zipfile
import pytest
from src.desktop_app.model_setup import (safe_extract,prepare_models,prepare_base,SetupDownloadError,
                                        verify_download,download_drive,find_release,BASE_MODEL,BASE_REVISION)
from src.desktop_app.models import validate_spec, Models


def t36(root):
    root.mkdir(parents=True)
    (root/'portable_inference.py').write_text('# trusted release fixture, never executed')
    (root/'model').mkdir();(root/'model/model.pt').write_bytes(b'fixture')
    return str(root)


def test_local_release_reused_without_network(tmp_path):
    path=t36(tmp_path/'existing')
    def no_network(*a,**kw):raise AssertionError('Must reuse local release')
    result=prepare_models({'distilbert':{'path':path,'device':'cpu'}},model_root=tmp_path/'managed',downloader=no_network,components=['distilbert'])
    assert result['all_ready']
    assert result['models']['distilbert']['path']==path
    assert result['models']['distilbert']['device']=='cpu'
    assert result['execution_authorized'] is False


def test_private_download_preserves_manual_selections_and_other_models(tmp_path):
    path=t36(tmp_path/'existing')
    def denied(*a,**kw):raise AssertionError('Unpublished checkpoints must not trigger a download')
    selected={'qwen':{'path':'','device':'cuda'},'distilbert':{'path':path,'device':'cpu'}}
    result=prepare_models(selected,model_root=tmp_path/'managed',downloader=denied,components=['qwen','distilbert'])
    assert result['components']['qwen']['status']=='manual_required'
    assert result['components']['qwen']['detail']=='Select a compatible local release in Model Settings.'
    assert result['components']['distilbert']['status']=='ready'
    assert result['models']['distilbert']==selected['distilbert']
    assert selected['qwen']['path']==''


@pytest.mark.parametrize('name',['../outside','C:/outside','dir\\outside','folder/file:stream'])
def test_zip_path_escape_refused(tmp_path,name):
    archive=tmp_path/'bad.zip'
    info=zipfile.ZipInfo('placeholder')
    info.filename=name  # Preserve raw backslashes even on Windows.
    with zipfile.ZipFile(archive,'w') as z:z.writestr(info,'bad')
    with pytest.raises(ValueError):safe_extract(archive,tmp_path/'new')
    assert not (tmp_path/'outside').exists()


def test_manual_zip_nested_release_is_detected(tmp_path):
    archive=tmp_path/'model.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('release/portable_inference.py','# fixture')
        z.writestr('release/model/model.pt',b'fixture')
    safe_extract(archive,tmp_path/'extracted')
    assert find_release('distilbert',[tmp_path/'extracted'])==[str((tmp_path/'extracted/release').resolve())]


def test_multiple_existing_releases_require_manual_choice(tmp_path):
    t36(tmp_path/'one');t36(tmp_path/'two')
    result=prepare_models({},model_root=tmp_path/'managed',search_roots=[tmp_path],components=['distilbert'])
    assert result['components']['distilbert']['status']=='manual_required'
    assert 'Several' in result['components']['distilbert']['detail']


def test_cached_qwen_base_avoids_download(tmp_path):
    base=tmp_path/'base';base.mkdir()
    (base/'config.json').write_text(json.dumps(dict(model_type='qwen3',num_hidden_layers=36,hidden_size=2560)))
    (base/'model.safetensors').write_bytes(b'weights fixture')
    calls=[]
    def snapshot(**kw):
        calls.append(kw)
        assert kw['local_files_only'] is True
        assert kw['repo_id']==BASE_MODEL
        assert kw['revision']==BASE_REVISION
        return base
    assert prepare_base(snapshot=snapshot)==str(base)
    assert len(calls)==1


def test_device_validation_and_t36_device_forwarding(tmp_path,monkeypatch):
    assert validate_spec('qwen',{})=='cuda'
    with pytest.raises(ValueError):validate_spec('qwen',{'device':'cpu'})
    with pytest.raises(ValueError):validate_spec('whisper',{'device':'invalid'})
    import src.nlu.model_backends as backends
    calls=[]
    monkeypatch.setattr(backends,'DistilBERTT36Backend',lambda root,device:calls.append(device) or object())
    with pytest.raises(ValueError, match='distilbert supports device: cpu'):
        validate_spec('distilbert', {'device':'cuda'})
    result=Models().load('distilbert',{'path':str(tmp_path),'device':'cpu'})
    assert calls==['cpu']
    assert result['device']=='cpu'


def test_drive_denied_html_produces_manual_fallback_without_browser_cookies(tmp_path,monkeypatch):
    import requests
    class Response:
        headers={'Content-Type':'text/html'}
        raw=io.BytesIO(b'<html>Sign in to Google</html>')
        def raise_for_status(self):pass
        def close(self):pass
    class Session:
        def __enter__(self):return self
        def __exit__(self,*args):pass
        def get(self,url,**kwargs):
            assert kwargs['timeout']==(15,60)
            return Response()
    monkeypatch.setattr(requests,'Session',Session)
    with pytest.raises(SetupDownloadError,match='access denied'):
        download_drive({'drive_id':'private_file','bytes':5},tmp_path/'model.zip',lambda msg:None)
    assert not (tmp_path/'model.zip').exists()
    assert not (tmp_path/'model.zip.partial').exists()


def test_qwen_download_uses_same_revision_as_cache(tmp_path):
    base=tmp_path/'base';base.mkdir()
    (base/'config.json').write_text(json.dumps(dict(model_type='qwen3',num_hidden_layers=36,hidden_size=2560)))
    (base/'model.safetensors').write_bytes(b'weights fixture')
    calls=[]
    def snapshot(**kw):
        calls.append(kw)
        assert kw['revision']==BASE_REVISION
        if kw['local_files_only']:
            raise FileNotFoundError('not cached')
        return base
    assert prepare_base(snapshot=snapshot)==str(base)
    assert [c['local_files_only'] for c in calls]==[True,False]

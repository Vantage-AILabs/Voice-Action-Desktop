"""Explicit setup downloads, local reuse and manual fallback. No execution rights.

Private Drive permissions are never changed. No browser cookies or credentials
are read. Authentication failures leave the manual file/folder controls available.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from urllib.parse import urlparse
import zipfile

from .models import COMPONENTS, inspect_release, validate_spec

BASE_MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
MANIFEST = Path(__file__).resolve().parents[2]/'configs/desktop_app/model_sources.json'


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def verify_download(path, item):
    path=Path(path)
    if not path.is_file() or path.is_symlink():return False
    if item.get('bytes') and path.stat().st_size != item['bytes']:return False
    if item.get('sha256') and checksum(path) != item['sha256']:return False
    try:
        if path.name.endswith('.json'):
            json.loads(path.read_text(encoding='utf-8-sig'))
        elif path.name.endswith('.safetensors'):
            with path.open('rb') as f:
                size=int.from_bytes(f.read(8),'little')
                if not 2 <= size <= min(10*1024*1024,path.stat().st_size-8):return False
                header=json.loads(f.read(size))
                for key,tensor in header.items():
                    if key=='__metadata__':continue
                    start,end=tensor['data_offsets']
                    if not 0 <= start <= end <= path.stat().st_size-8-size:return False
        elif path.suffix=='.zip' and not zipfile.is_zipfile(path):return False
    except (OSError,ValueError,KeyError,TypeError):return False
    return path.stat().st_size>0


class SetupDownloadError(RuntimeError):pass


class _DriveForm(HTMLParser):
    def __init__(self):
        super().__init__();self.action=None;self.params={};self.inside=False
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='form' and a.get('id')=='download-form':
            self.inside=True;self.action=a.get('action')
        if self.inside and tag=='input' and a.get('name'):
            self.params[a['name']]=a.get('value','')
    def handle_endtag(self,tag):
        if tag=='form':self.inside=False


def download_drive(item, path, progress=print):
    """One bounded public download attempt, then return actionable manual fallback."""
    import requests
    file_id=item['drive_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',file_id):raise ValueError('Invalid Drive ID')
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if verify_download(path,item):return path
    partial=path.with_name(path.name+'.partial')
    progress('Downloading '+path.name+'; if Drive denies access, use its manual Browse button.')
    try:
        with requests.Session() as session:
            url='https://drive.usercontent.google.com/download'
            params={'id':file_id,'export':'download','confirm':'t'}
            response=session.get(url,params=params,stream=True,timeout=(15,60))
            try:
                response.raise_for_status()
                if 'text/html' in response.headers.get('Content-Type','').lower():
                    # Consume only a small confirmation page, never an arbitrary HTML download.
                    body=response.raw.read(1024*1024).decode('utf-8',errors='replace')
                    form=_DriveForm();form.feed(body)
                    response.close()
                    parsed=urlparse(form.action or '')
                    if parsed.scheme!='https' or parsed.hostname!='drive.usercontent.google.com' or form.params.get('id')!=file_id:
                        raise SetupDownloadError('Drive access denied, private file or download unavailable. Select the local file/folder manually.')
                    response=session.get(form.action,params=form.params,stream=True,timeout=(15,60))
                    response.raise_for_status()
                    if 'text/html' in response.headers.get('Content-Type','').lower():
                        raise SetupDownloadError('Drive requires account access. Open the source link in your browser, then select the downloaded file manually.')
                total=0;last=0
                with partial.open('wb') as f:
                    for block in response.iter_content(1024*1024):
                        if not block:continue
                        total+=len(block)
                        if item.get('bytes') and total>item['bytes']:raise SetupDownloadError('Download exceeded the expected release size')
                        f.write(block)
                        if total-last >= 32*1024*1024:
                            progress(path.name+': '+str(total//(1024*1024))+' MiB received');last=total
            finally:response.close()
        # Verify under the actual filename so file-format checks also run.
        if path.exists():raise SetupDownloadError('Existing file did not match this release; choose another location manually')
        partial.rename(path)
        if not verify_download(path,item):
            path.rename(path.with_name(path.name+'.invalid'))
            raise SetupDownloadError('Downloaded file failed size/hash/format checks; select a valid release manually')
        return path
    except SetupDownloadError:raise
    except Exception as exc:
        raise SetupDownloadError(type(exc).__name__+': download could not complete. Retry or choose a local file/folder manually.') from exc
    finally:
        # A failed attempt is never mistaken for a ready model. No source/user file is removed.
        partial.unlink(missing_ok=True)


def safe_extract(archive, output):
    """Only extract into a new directory; reject traversal, links and Windows aliases."""
    output=Path(output)
    if output.exists():raise FileExistsError('Extraction target already exists')
    with zipfile.ZipFile(archive) as z:
        members=z.infolist()
        if len(members)>20000 or sum(x.file_size for x in members)>12*1024**3:
            raise ValueError('Release archive exceeds extraction limits')
        seen=set()
        for member in members:
            name=member.orig_filename
            parts=PurePosixPath(name).parts
            if not parts or name.startswith('/') or '\\' in name or '..' in parts or ':' in name:
                raise ValueError('Unsafe archive path')
            if stat.S_ISLNK(member.external_attr>>16):raise ValueError('Archive links are forbidden')
            from .workspace import safe_name
            for part in parts:safe_name(part)
            key='/'.join(parts).casefold()
            if key in seen:raise ValueError('Duplicate archive entry')
            seen.add(key)
        output.mkdir(parents=True)
        for member in members:
            target=output.joinpath(*PurePosixPath(member.filename).parts)
            if member.is_dir():target.mkdir(parents=True,exist_ok=True)
            else:
                target.parent.mkdir(parents=True,exist_ok=True)
                with z.open(member) as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
    return output


def is_release(name,spec):
    try:return inspect_release(name,spec)['ready_to_load']
    except (OSError,ValueError,KeyError):return False


def find_release(name, roots, *, max_directories=800):
    """Search known selected/model folders only; no whole-drive scan or link following."""
    results=[];seen=set();count=0
    marker={'qwen':'adapter_config.json','whisper':'model.bin','distilbert':'portable_inference.py','verifier':'model.safetensors'}[name]
    for value in roots:
        root=Path(value)
        if not root.is_dir() or root.is_symlink() or root==Path(root.anchor):continue
        for current,dirs,files in os.walk(root,followlinks=False):
            count+=1
            if count>max_directories:return results
            p=Path(current)
            dirs[:]=[d for d in dirs if not d.startswith('.') and not (p/d).is_symlink()
                     and not (getattr((p/d).lstat(),'st_file_attributes',0)&0x400)] if len(p.relative_to(root).parts)<4 else []
            if marker in files and str(p.resolve()) not in seen:
                spec={'path':str(p.resolve())}
                if name=='verifier':
                    required=['model.safetensors','encoder_config/config.json','tokenizer/tokenizer_config.json']
                    valid=all((p/f).is_file() for f in required)
                else:valid=is_release(name,spec)
                if valid:seen.add(str(p.resolve()));results.append(str(p.resolve()))
    return results


def base_ready(root):
    p=Path(root)
    try:
        config=json.loads((p/'config.json').read_text())
        if config.get('model_type')!='qwen3' or config.get('num_hidden_layers')!=36 or config.get('hidden_size')!=2560:return False
        index=p/'model.safetensors.index.json'
        files=set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {'model.safetensors'}
        return bool(files) and all(not Path(f).is_absolute() and '..' not in Path(f).parts and (p/f).is_file() and (p/f).stat().st_size>0 for f in files)
    except (ValueError,OSError,KeyError,TypeError):return False


def prepare_base(selected='', progress=print, snapshot=None):
    if selected and base_ready(selected):return selected
    if snapshot is None:
        from huggingface_hub import snapshot_download
        snapshot=snapshot_download
    kwargs={'repo_id':BASE_MODEL,'allow_patterns':['*.json','*.safetensors','*.jinja','*.txt'], 'max_workers':2}
    try:
        cached=snapshot(**kwargs,local_files_only=True)
        if base_ready(cached):return str(cached)
    except Exception:pass
    progress('Qwen base not cached. Downloading the public 4B base (several GiB); existing Hub cache is reused.')
    root=snapshot(**kwargs,local_files_only=False)
    if not base_ready(root):raise SetupDownloadError('Qwen base is incomplete or not the expected 4B architecture. Choose its local folder manually.')
    return str(root)


def prepare_models(selections, *, model_root=None, search_roots=(), progress=print,
                   downloader=download_drive, snapshot=None, components=COMPONENTS):
    """Best-effort independent setup. Missing/private sources never prevent manual setup."""
    root=Path(model_root or Path(os.environ.get('LOCALAPPDATA',Path.home()))/'VoiceActionAssistant/models')
    root.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(MANIFEST.read_text(encoding='utf-8'))
    updated=deepcopy(selections);report={}
    for name in components:
        progress('Preparing '+name)
        spec=dict(updated.get(name,{}));spec.setdefault('device','cuda' if name=='qwen' else 'cpu')
        entry=manifest['components'][name]
        try:
            candidates=[]
            current=spec.get('path','')
            if not current or not (Path(current)/entry['marker']).is_file():
                candidates=find_release(name,[root,*search_roots])
                if len(candidates)>1:raise SetupDownloadError('Several existing releases found. Choose one manually: '+'; '.join(candidates))
                if candidates:spec['path']=candidates[0]
            # Valid manual folders are never overwritten, even if incomplete.
            managed=root/name
            if not spec.get('path') or not (Path(spec['path'])/entry['marker']).is_file():
                managed.mkdir(parents=True,exist_ok=True)
                if entry.get('archive'):
                    item=entry['archive'];archive=root/'downloads'/item['name']
                    archive=downloader(item,archive,progress)
                    extracted=managed/'extracted'
                    if not extracted.exists():safe_extract(archive,extracted)
                    found=find_release(name,[extracted])
                    if len(found)!=1:raise SetupDownloadError('Cannot uniquely identify the extracted release. Choose its folder manually.')
                    spec['path']=found[0]
                else:
                    for item in entry['files']:
                        downloader(item,managed/item['name'],progress)
                    spec['path']=str(managed)
            if name=='verifier':
                for field,item in entry['additional'].items():
                    if not spec.get(field) or not Path(spec[field]).is_file():
                        spec[field]=str(downloader(item,managed/item['name'],progress))
            if name=='qwen':
                spec['base_path']=prepare_base(spec.get('base_path',''),progress,snapshot)
            validate_spec(name,spec)
            if not is_release(name,spec):raise SetupDownloadError('Some release files are missing. Select the complete release manually.')
            report[name]={'status':'ready','detail':'Files prepared; model inference has not been tested.'}
        except Exception as exc:
            report[name]={'status':'manual_required','detail':str(exc), 'source_url':entry['source_url']}
        updated[name]=spec
    return {'models':updated,'components':report,'execution_authorized':False,
            'all_ready':all(r['status']=='ready' for r in report.values()),'training_started':False}

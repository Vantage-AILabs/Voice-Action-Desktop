"""Generate only the 34 preselected Melo held-out review clips with dual-copy checkpoints."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

PLAN_SHA = "19d1b5b2cbfb7b4c8be1839caba165d1b9a221ff3819486aa2e61d73214d171a"
MODEL_SHA = "acd278040eaf9536908e2b965273df5a731c44d8f0da66cc5fed7972772ed23c"


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            result.update(block)
    return result.hexdigest()


def seal(folder):
    manifest = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                for p in sorted(folder.iterdir()) if p.name != "manifest.json"}
    (folder / "manifest.json").write_bytes(encoded(manifest))


def verify(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest
    for name, evidence in manifest.items():
        assert Path(name).name == name and not name.startswith(".")
        path = folder / name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == evidence["bytes"] and sha(path) == evidence["sha256"], name
    return sha(folder / "manifest.json")


def sync(source, destination):
    """Reuse valid copies, preserve interrupted staging folders and never overwrite final data."""
    source, destination = Path(source), Path(destination)
    source_manifest = verify(source)
    if destination.exists():
        assert verify(destination) == source_manifest, f"Conflicting saved package: {destination}"
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".incomplete")
    if staging.exists():
        try:
            complete = verify(staging) == source_manifest
        except (AssertionError, OSError, ValueError, KeyError, TypeError):
            complete = False
        if complete:
            staging.rename(destination)
            assert verify(destination) == source_manifest
            return
        staging.rename(staging.with_name(staging.name + ".preserved-" + uuid.uuid4().hex[:8]))
    shutil.copytree(source, staging)
    assert verify(staging) == source_manifest
    staging.rename(destination)
    assert verify(destination) == source_manifest


def existing_pair(left, right):
    if left.exists():
        verify(left)
        sync(left, right)
        return left
    if right.exists():
        verify(right)
        sync(right, left)
        return left
    return None


def validate_review_queue(rows):
    speakers = {"EN-US": 0, "EN-BR": 1, "EN_INDIA": 2, "EN-AU": 3}
    assert len(rows) == len({r["request_id"] for r in rows}) == 34
    assert len({r["audio_basename"] for r in rows}) == 34
    for row in rows:
        assert row["engine"] == "melo" and row["partition"] == "test"
        assert row["preselected_review"] is True
        assert row["model_id"] == "myshell-ai/MeloTTS-English"
        assert row["model_revision"] == "bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef"
        assert row["speaker_id"] == speakers[row["voice_id"]]
        assert row["language"] == "EN" and row["speed"] == 1.0
        assert row["native_sample_rate"] == 44100 and row["asr_sample_rate"] == 16000
        assert (row["sdp_ratio"], row["noise_scale"], row["noise_scale_w"]) == (0.2, 0.6, 0.8)
        priority = hashlib.sha256(("17|" + row["request_id"]).encode()).hexdigest()
        assert row["seed"] == int(priority[:8], 16) % (2 ** 31)
        assert row["audio_basename"] == hashlib.sha256(row["request_id"].encode()).hexdigest()[:20]
    assert set(r["voice_id"] for r in rows) == set(speakers)


def check_review_records(folder, expected_rows, producer_sha):
    verify(folder)
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    assert len(records) == len(expected_rows)
    with zipfile.ZipFile(folder / "audio.zip") as archive:
        assert len(archive.namelist()) == len(records) * 2
        assert len(set(archive.namelist())) == len(archive.namelist())
        for record, expected in zip(records, expected_rows, strict=True):
            assert record["assignment"] == expected and record["producer_sha256"] == producer_sha
            assert set(record["audio_sha256"]) == {
                expected["audio_basename"] + suffix for suffix in ("-44100.wav", "-16000.wav")}
            for name, expected_hash in record["audio_sha256"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected_hash
    return records


def worker(config_path):
    import random
    from importlib.metadata import version
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    config = json.loads(Path(config_path).read_text())
    runtime = config["runtime"]
    plan = Path(config["plan"])
    assert verify(plan) == PLAN_SHA
    rows = [json.loads(line) for line in (plan / "assignments.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["engine"] == "melo"]
    validate_bulk(rows)
    work = Path(config["work"])
    probe = json.loads(Path(runtime["probe_report"]).read_text())
    assert probe["synthesis_inference_verified"] is True
    source = Path(runtime["source"])
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    assert head == "209145371cff8fc3bd60d7be902ea69cbdb7965a"
    assert sha(Path(probe["model_paths"]["checkpoint.pth"])) == MODEL_SHA
    assert sha(Path(probe["model_paths"]["config.json"])) == (
        "039116c927c70eaa4458d315ea83aaaa99e1fca1c621b50c8ca56b4a5700eb77")
    bert = Path(probe["bert_directory"])
    for name, expected in probe["assets_sha256"].items():
        if name.startswith("bert/"):
            assert sha(bert / name.split("/", 1)[1]) == expected, name
        elif name.startswith("nltk/"):
            assert sha(Path(runtime["work"]) / name) == expected, name
    assert str(bert) == os.environ["MELO_BERT_DIR"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    versions = {p: version(p) for p in (
        "torch", "torchaudio", "transformers", "numpy", "scipy", "soundfile", "nltk", "g2p-en")}
    for p in ("torch", "torchaudio", "transformers", "numpy", "nltk"):
        assert versions[p] == probe["versions"][p], p
    import platform
    cpu_identity = {}
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in ("vendor_id", "model name", "flags"):
                cpu_identity.setdefault(key.strip(), value.strip())
    producer = {"engine": "melo", "plan_manifest_sha256": PLAN_SHA,
        "source_commit": head,
        "source_python_sha256": {str(p.relative_to(source)):sha(p)
                                for p in sorted((source / "melo").rglob("*.py"))},
        "model_revision": "bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef",
        "assets_sha256": probe["assets_sha256"],
        "versions": versions, "python": platform.python_version(),
        "machine": platform.machine(), "processor": platform.processor(),
        "cpu_identity": cpu_identity, "torch_build": torch.__config__.show(),
        "device": "cpu", "threads": 2, "dtype": "float32",
        "deterministic_algorithms": True, "seed_policy": "reset_python_numpy_torch_per_request",
        "helper_sha256": sha(Path(__file__))}
    cache, old_sha = load_cache(Path(config["review_root"]), rows, producer)
    producer.update(storage="FLAC_PCM24_16000", source_review_producer=old_sha,
                    execution_policy="fresh_process_per_8_requests")
    producer_sha = hashlib.sha256(encoded(producer)).hexdigest()
    run_id = "desktop-melo-candidate-audio-" + PLAN_SHA[:12] + "-" + producer_sha[:12]
    left = Path(config["project"]) / "02-experiments/asr" / run_id
    right = Path(config["personal"]) / "experiments/asr" / run_id
    package = work / "producer"
    package.mkdir()
    (package / "producer.json").write_bytes(encoded(producer))
    seal(package)
    sync(package, left / "producer")
    sync(package, right / "producer")
    print("Melo review output:", left, flush=True)
    model, all_records, shard_hashes, resumed = None, [], {}, 0
    started = time.perf_counter()
    for start in [config["batch_number"] * 8]:
        batch = rows[start:start + 8]
        name = f"batch-{start // 8:04d}"
        a, b = left / "batches" / name, right / "batches" / name
        saved = existing_pair(a, b)
        if saved is not None:
            records = check_records(saved, batch, producer_sha)
            resumed += len(records)
            print("Restored verified batch:", name, flush=True)
        else:
            folder = work / name
            folder.mkdir()
            records = []
            with zipfile.ZipFile(folder / "audio.zip", "w", compression=zipfile.ZIP_STORED) as archive:
                for row in batch:
                    started_clip = time.perf_counter()
                    cached = cache.get(row["request_id"])
                    if cached:
                        old, archive_path = cached
                        filename = row["audio_basename"] + "-16000.wav"
                        import io
                        with zipfile.ZipFile(archive_path) as z: raw = z.read(filename)
                        assert hashlib.sha256(raw).hexdigest() == old["audio_sha256"][filename]
                        wave, sr = sf.read(io.BytesIO(raw), dtype="float32")
                        assert sr == 16000
                        native_peak = old["native_peak"]
                        origin = {"kind":"reused_review", "producer_sha256":old_sha,
                                  "source_wav_sha256":old["audio_sha256"][filename]}
                    else:
                        if model is None:
                            from melo.api import TTS
                            model = TTS(language="EN", device="cpu", config_path=probe["model_paths"]["config.json"],
                                        ckpt_path=probe["model_paths"]["checkpoint.pth"])
                        random.seed(row["seed"]); np.random.seed(row["seed"]); torch.manual_seed(row["seed"])
                        print("Synthesizing:",row["request_id"],flush=True)
                        with torch.inference_mode():
                            native = model.tts_to_file(row["reference_text"],row["speaker_id"], speed=row["speed"],
                                sdp_ratio=row["sdp_ratio"],noise_scale=row["noise_scale"],noise_scale_w=row["noise_scale_w"],quiet=True)
                        assert np.isfinite(native).all() and native.ndim == 1 and native.size
                        native_peak = float(np.abs(native).max())
                        wave = resample_poly(native,160,441).astype(np.float32)
                        del native
                        origin = {"kind":"new_synthesis","producer_sha256":producer_sha}
                    assert wave.ndim == 1 and wave.size and np.isfinite(wave).all()
                    original_hash = hashlib.sha256(wave.tobytes()).hexdigest()
                    peak_before = float(np.abs(wave).max())
                    gain = 0.98/peak_before if peak_before >= 1 and native_peak < 1 else 1.0
                    wave = (wave*gain).astype(np.float32)
                    duration = len(wave)/16000
                    rms = float(np.sqrt(np.mean(wave.astype(np.float64)**2)))
                    silent = float(np.mean(np.abs(wave)<1e-4));peak = float(np.abs(wave).max())
                    ok = bool(0.25 <= duration <= 30 and native_peak < 1 and peak < 1 and rms > 1e-4 and silent < .98)
                    filename = row["audio_basename"] + (".flac" if ok else ".wav")
                    path = work/filename
                    sf.write(path,wave,16000,subtype="PCM_24" if ok else "FLOAT")
                    decoded,sr = sf.read(path,dtype="float32")
                    assert sr == 16000 and decoded.shape == wave.shape
                    error = float(np.max(np.abs(decoded-wave)))
                    assert error <= 2**-23+1e-12 if ok else np.array_equal(decoded,wave)
                    archive.write(path,filename)
                    records.append({"assignment":row,"producer_sha256":producer_sha,"audio_origin":origin,
                        "audio_sha256":{filename:sha(path)},"duration_seconds":duration,"sample_rate":16000,
                        "sample_count":len(wave),"native_peak":native_peak,"resampled_peak_before_gain":peak_before,
                        "resampled_peak":peak,"gain":gain,"pre_gain_float32_sha256":original_hash,
                        "rms":rms,"near_zero_fraction":silent,"numeric_qc_pass":ok,
                        "max_storage_quantization_error":error,"generation_seconds":time.perf_counter()-started_clip,
                        "human_listening_pass":None,"reference_fidelity_verified":False})
                    path.unlink()
                    print(f"Prepared {start+len(records)}/2000 | {origin['kind']} | QC: {ok}",flush=True)
            (folder / "records.jsonl").write_bytes(b"".join(encoded(r) for r in records))
            seal(folder)
            check_records(folder, batch, producer_sha)
            sync(folder, a); sync(folder, b)
            print("Batch", name, ": both copies SHA-256 PASS", flush=True)
        all_records.extend(records)
        shard_hashes[name] = verify(a)
    result = {"project_root":str(left),"personal_root":str(right),"producer_sha256":producer_sha,
              "batch":name,"manifest_sha256":verify(a),"records":len(records)}
    Path(config["result_path"]).write_bytes(encoded(result))


def validate_bulk(rows):
    from collections import Counter
    assert len(rows)==len({r['request_id'] for r in rows})==2000
    assert Counter(r['voice_id'] for r in rows)=={'EN-US':500,'EN-BR':500,'EN_INDIA':500,'EN-AU':500}
    assert sum(r['preselected_review'] for r in rows)==34
    assert len({r['reference_text'] for r in rows})==2000
    for r in rows:
        assert r['engine']=='melo' and r['partition']=='test' and r['language']=='EN'
        assert r['model_revision']=='bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef'
        assert r['model_id']=='myshell-ai/MeloTTS-English'
        assert r['speaker_id']=={'EN-US':0,'EN-BR':1,'EN_INDIA':2,'EN-AU':3}[r['voice_id']]
        assert (r['speed'],r['sdp_ratio'],r['noise_scale'],r['noise_scale_w'])==(1.0,.2,.6,.8)
        h=hashlib.sha256(('17|'+r['request_id']).encode()).hexdigest()
        assert r['seed']==int(h[:8],16)%(2**31)
        assert r['audio_basename']==hashlib.sha256(r['request_id'].encode()).hexdigest()[:20]

def load_cache(root, rows, producer):
    verify(root/'producer')
    old=json.loads((root/'producer/producer.json').read_text())
    identity=hashlib.sha256(encoded(old)).hexdigest()
    assert identity=='420b4daf89d39880d3a214037140ec38cd79f96c923f221cd62c8b0632cad023'
    for key,value in old.items():
        if key!='helper_sha256':assert producer[key]==value, f'Review environment changed: {key}'
    selected=[r for r in rows if r['preselected_review']]
    validate_review_queue(selected)
    hashes=['b5550d868f529b3771e998b754a1b24d4e2a928b5e46d10ff365a6f4649834b2','eed78614fa5d71a9ac784bc95589c7ded2be54dc38cf20849337b6a1a1f79dce','c73bd77ecd114a760152be89d4d0e02d8f0fab0a83ec120394de8e302531b0c3','77b4972cf64533faee70b9e40bc82109e30d98dde64ca518671f65df2a05d69b','8cb270a4d9c06f1229974f0c48d60f6319fc58d55b80cdf6c633517ad7cd527c']
    cache={}
    for i,expected in enumerate(hashes):
        folder=root/'batches'/f'batch-{i:04d}'
        assert verify(folder)==expected
        for record in check_review_records(folder,selected[i*8:i*8+8],identity):
            cache[record['assignment']['request_id']]=(record,folder/'audio.zip')
    assert len(cache)==34
    return cache,identity

def check_records(folder, expected_rows, producer_sha):
    verify(folder)
    records=[json.loads(s) for s in (folder/'records.jsonl').read_text().splitlines()]
    assert len(records)==len(expected_rows)
    with zipfile.ZipFile(folder/'audio.zip') as z:
        assert len(z.namelist())==len(set(z.namelist()))==len(records)
        for r,expected in zip(records,expected_rows,strict=True):
            assert r['assignment']==expected and r['producer_sha256']==producer_sha
            assert len(r['audio_sha256'])==1 and r['sample_rate']==16000
            suffix='.flac' if r['numeric_qc_pass'] else '.wav'
            assert set(r['audio_sha256'])=={expected['audio_basename']+suffix}
            for name,h in r['audio_sha256'].items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    return records

def launch(runtime, plan, project, personal, review_root, source_bytes):
    assert Path(runtime['python']).is_file(),'Restore the Melo environment first.'
    assert verify(Path(plan))==PLAN_SHA
    base=Path(tempfile.mkdtemp(prefix='melo-bulk-2000-'))
    script=base/'worker.py';script.write_bytes(source_bytes)
    env={**os.environ,**runtime['env'],'PYTHONUNBUFFERED':'1','MALLOC_ARENA_MAX':'2',
         'MALLOC_TRIM_THRESHOLD_':'0','MKL_DISABLE_FAST_MM':'1'}
    results=[]
    for number in range(250):
        assert shutil.disk_usage(project).free>=500*1024**2,'Less than 500 MiB free on Drive.'
        work=base/f'attempt-{number:04d}';work.mkdir()
        config={'runtime':runtime,'plan':str(plan),'project':str(project),'personal':str(personal),
                'review_root':str(review_root),'work':str(work),'result_path':str(work/'result.json'),'batch_number':number}
        config_path=work/'config.json';config_path.write_bytes(encoded(config))
        log_path=work/'generation.log'
        with log_path.open('w') as log:
            proc=subprocess.Popen([runtime['python'],str(script),'--worker',str(config_path)],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace')
            for line in proc.stdout:
                log.write(line);log.flush();print(line,end='',flush=True)
            code=proc.wait()
        if code:
            failure=work/'failure';failure.mkdir()
            (failure/'generation.log').write_bytes(log_path.read_bytes())
            (failure/'failure.json').write_bytes(encoded({'batch_number':number,'return_code':code,'completed_batches_preserved':True}))
            seal(failure);name='desktop-melo-bulk-failure-'+uuid.uuid4().hex[:12]
            for root,sub in ((Path(project),'02-experiments/asr'),(Path(personal),'experiments/asr')):sync(failure,root/sub/name)
            raise RuntimeError(f'Melo batch {number} stopped with code {code}. Completed batches preserved.')
        result=json.loads((work/'result.json').read_text());results.append(result)
        assert all(r['producer_sha256']==results[0]['producer_sha256'] for r in results)
        print(f'Committed: {(number+1)*8}/2000; worker memory released.',flush=True)
        shutil.rmtree(work)
    left,right=Path(results[0]['project_root']),Path(results[0]['personal_root'])
    rows=[json.loads(s) for s in (Path(plan)/'assignments.jsonl').read_text().splitlines()]
    rows=[r for r in rows if r['engine']=='melo'];validate_bulk(rows)
    all_records=[]
    for i,result in enumerate(results):
        a,b=left/'batches'/result['batch'],right/'batches'/result['batch']
        assert verify(a)==verify(b)==result['manifest_sha256']
        all_records.extend(check_records(a,rows[i*8:i*8+8],result['producer_sha256']))
    completed=base/'completed';completed.mkdir()
    summary={'stage':'melo_2000_candidate_audio_completed_not_asr_evaluation','clips':2000,
        'review_clips_reused':sum(r['audio_origin']['kind']=='reused_review' for r in all_records),
        'numerical_qc_pass':sum(r['numeric_qc_pass'] for r in all_records),
        'numerical_qc_failed_ids':[r['assignment']['request_id'] for r in all_records if not r['numeric_qc_pass']],
        'producer_sha256':results[0]['producer_sha256'],'plan_manifest_sha256':PLAN_SHA,
        'batch_manifests':{r['batch']:r['manifest_sha256'] for r in results},
        'human_listening_complete':False,'semantic_family_independence_certified':False,
        'asr_evaluation_performed':False,'training_ready':False}
    (completed/'summary.json').write_bytes(encoded(summary))
    (completed/'audio_records.jsonl').write_bytes(b''.join(encoded(r) for r in all_records));seal(completed)
    receipt='completion-'+uuid.uuid4().hex[:12]
    sync(completed,left/'receipts'/receipt);sync(completed,right/'receipts'/receipt)
    result={'project_root':str(left),'personal_root':str(right),'receipt':receipt,'summary':summary}
    print(json.dumps(result,indent=2),flush=True)
    return result

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':worker(sys.argv[2])
    else:MELO_BULK_RESULT=launch(MELO_RUNTIME,SYNTHESIS_PLAN_ROOT,PROJECT,PERSONAL,MELO_REVIEW_ROOT,RUNNER_BYTES)

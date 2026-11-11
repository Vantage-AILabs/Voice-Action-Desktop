"""Prepare an isolated English Melo runtime without starting dataset synthesis."""
import ast
import difflib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from importlib.metadata import version
from pathlib import Path

SOURCE_REV = "209145371cff8fc3bd60d7be902ea69cbdb7965a"
BERT_REV = "86b5e0934494bd15c9632b12f734a8a67f723594"
NLTK_REV = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
PLAN_SHA = "19d1b5b2cbfb7b4c8be1839caba165d1b9a221ff3819486aa2e61d73214d171a"
REQUIREMENTS = [
    "numpy==1.26.4", "scipy==1.12.0", "numba==0.59.1",
    "librosa==0.9.1", "transformers==4.27.4", "tokenizers==0.13.3",
    "huggingface-hub==0.26.2", "safetensors==0.4.5", "nltk==3.9.1",
    "g2p-en==2.1.0", "inflect==7.0.0", "Unidecode==1.3.7",
    "num2words==0.5.12", "soundfile==0.13.1", "tqdm==4.67.1", "setuptools==75.6.0",
    "torch==2.6.0+cpu", "torchaudio==2.6.0+cpu",
]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def patch_english(source):
    """Preserve English algorithms while removing eager foreign-language imports."""
    source = Path(source)
    changes = {}
    japanese = (source / "melo/text/japanese.py").read_text()
    node = next(n for n in ast.parse(japanese).body
                if isinstance(n, ast.FunctionDef) and n.name == "distribute_phone")
    distribute = ast.get_source_segment(japanese, node)
    specs = {
        "melo/text/english.py": [
            ("from .japanese import distribute_phone", distribute),
            ("model_id = 'bert-base-uncased'", "model_id = os.environ['MELO_BERT_DIR']"),
            ("AutoTokenizer.from_pretrained(model_id)",
             "AutoTokenizer.from_pretrained(model_id, local_files_only=True)"),
        ],
        "melo/text/english_bert.py": [
            ("import sys", "import sys\nimport os"),
            ("model_id = 'bert-base-uncased'", "model_id = os.environ['MELO_BERT_DIR']"),
            ("AutoTokenizer.from_pretrained(model_id)",
             "AutoTokenizer.from_pretrained(model_id, local_files_only=True)"),
            ("from_pretrained(model_id)",
             "from_pretrained(model_id, local_files_only=True, use_safetensors=True)"),
        ],
        "melo/text/cleaner.py": [
            ("from . import chinese, japanese, english, chinese_mix, korean, french, spanish",
             "from . import english"),
        ],
        "melo/download_utils.py": [
            ("from cached_path import cached_path",
             "def cached_path(url):\n    raise RuntimeError('Only verified local model paths are allowed')"),
            ("torch.load(ckpt_path, map_location=device)",
             "torch.load(ckpt_path, map_location=device, weights_only=True)"),
        ],
    }
    for relative, replacements in specs.items():
        path = source / relative
        before = path.read_text()
        after = before
        for old, new in replacements:
            assert after.count(old) == 1, (relative, old)
            after = after.replace(old, new)
        if relative.endswith("cleaner.py"):
            tree = ast.parse(after)
            assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "language_module_map" for t in n.targets))
            old = ast.get_source_segment(after, assignment)
            after = after.replace(old, 'language_module_map = {"EN": english}')
        ast.parse(after)
        path.write_text(after)
        changes[relative] = (before, after)
    path = source / "melo/text/__init__.py"
    before = path.read_text()
    node = next(n for n in ast.parse(before).body
                if isinstance(n, ast.FunctionDef) and n.name == "get_bert")
    old = ast.get_source_segment(before, node)
    replacement = '''def get_bert(norm_text, word2ph, language, device):
    assert language == "EN", language
    from .english_bert import get_bert_feature
    return get_bert_feature(norm_text, word2ph, device)
'''
    after = before.replace(old, replacement)
    ast.parse(after)
    path.write_text(after)
    changes["melo/text/__init__.py"] = (before, after)
    return "".join("".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
                    fromfile="a/" + name, tofile="b/" + name))
                   for name, (a, b) in changes.items())


PROBE = r'''
import hashlib, json, os, sys, urllib.request, zipfile
from pathlib import Path
from importlib.metadata import version
import nltk
from huggingface_hub import hf_hub_download, snapshot_download
root = Path(sys.argv[1])
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()
assets = {}
for category, name in [('corpora','cmudict'), ('taggers','averaged_perceptron_tagger'),
                       ('taggers','averaged_perceptron_tagger_eng')]:
    target = root / 'nltk' / category / (name + '.zip')
    target.parent.mkdir(parents=True, exist_ok=True)
    url = ('https://raw.githubusercontent.com/nltk/nltk_data/'
           '550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/'
           + category + '/' + name + '.zip')
    urllib.request.urlretrieve(url, target)
    with zipfile.ZipFile(target) as z:
        for member in z.infolist():
            assert (target.parent / member.filename).resolve().is_relative_to(target.parent.resolve())
        z.extractall(target.parent)
    assets[str(target.relative_to(root))] = sha(target)
nltk.data.path.insert(0, str(root/'nltk'))
print('Downloading pinned English BERT and Melo files...', flush=True)
bert = snapshot_download('google-bert/bert-base-uncased',
    revision='86b5e0934494bd15c9632b12f734a8a67f723594',
    allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','vocab.txt','model.safetensors'])
os.environ['MELO_BERT_DIR'] = bert
for p in Path(bert).iterdir():
    if p.is_file(): assets['bert/' + p.name] = sha(p)
model_paths = {}
for name, expected in {
    'config.json':'039116c927c70eaa4458d315ea83aaaa99e1fca1c621b50c8ca56b4a5700eb77',
    'checkpoint.pth':'acd278040eaf9536908e2b965273df5a731c44d8f0da66cc5fed7972772ed23c',
}.items():
    p = hf_hub_download('myshell-ai/MeloTTS-English', name,
        revision='bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef')
    assert sha(p) == expected, name
    model_paths[name] = p
    assets['melo/' + name] = expected
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
torch.set_num_threads(2)
from melo.api import TTS
from melo import utils
model = TTS(language='EN', device='cpu',
    config_path=model_paths['config.json'], ckpt_path=model_paths['checkpoint.pth'])
assert model.hps.data.sampling_rate == 44100
speakers = dict(model.hps.data.spk2id.items())
for name, sid in {'EN-US':0,'EN-BR':1,'EN_INDIA':2,'EN-AU':3}.items():
    assert speakers[name] == sid, speakers
with torch.inference_mode():
    tensors = utils.get_text_for_tts_infer('Do not move amber report dot pdf.', 'EN',
        model.hps, 'cpu', model.symbol_to_id)
assert all(torch.isfinite(t).all().item() for t in tensors)
import numpy as np
with torch.inference_mode():
    torch.manual_seed(17)
    audio = model.tts_to_file('Do not move amber report dot pdf.',
        speaker_id=0, quiet=True, speed=1.0,
        sdp_ratio=0.2, noise_scale=0.6, noise_scale_w=0.8)
assert audio.ndim == 1 and np.isfinite(audio).all()
duration = len(audio) / 44100
assert 0.25 < duration < 30
assert np.sqrt(np.mean(audio.astype(np.float64)**2)) > 1e-4
assert np.abs(audio).max() < 1.0
report = {'stage':'isolated_english_melo_environment_probe', 'python':sys.version,
    'device':'cpu', 'sample_rate':44100, 'speakers':speakers,
    'versions':{p:version(p) for p in ['torch','torchaudio','transformers','numpy','nltk','librosa','numba']},
    'model_load':'PASS', 'english_text_features':'PASS', 'assets_sha256':assets,
    'bert_directory':bert, 'model_paths':model_paths,
    'dataset_audio_generated':False, 'synthesis_inference_verified':True,
    'technical_probe_duration_seconds':duration,
    'technical_probe_is_dataset_sample':False,
    'training_ready':False}
(root/'probe.json').write_text(json.dumps(report, indent=2, sort_keys=True))
print('Melo model, English text features and technical synthesis: PASS', flush=True)
'''


def main(project, personal, plan):
    project, personal, plan = map(Path, (project, personal, plan))
    assert project.is_dir() and personal.is_dir()
    assert digest(plan / "manifest.json") == PLAN_SHA
    for name, item in json.loads((plan / "manifest.json").read_text()).items():
        assert digest(plan / name) == item["sha256"], name
    selected = [json.loads(line) for line in (plan / "review_queue_200.jsonl").read_text().splitlines()]
    melo_rows = [r for r in selected if r["engine"] == "melo"]
    assert len(melo_rows) == 34 and all(r["partition"] == "test" for r in melo_rows)
    assert len({r["request_id"] for r in melo_rows}) == 34
    parent_before = {p:version(p) for p in ("torch", "transformers", "peft", "accelerate")}
    work = Path(tempfile.mkdtemp(prefix="desktop-melo-", dir="/content"))
    evidence = work / "evidence"
    evidence.mkdir()
    env = {**os.environ, "PYTHONNOUSERSITE":"1", "USE_TF":"0", "USE_FLAX":"0",
           "NLTK_DATA":str(work / "nltk"), "HF_HOME":str(work / "hf"),
           "UV_PYTHON_INSTALL_DIR":str(work / "python"), "UV_NO_PROGRESS":"1"}
    env.pop("PYTHONPATH", None)
    log_path = evidence / "setup.log"
    def run(command):
        with log_path.open("a") as log:
            child = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, env=env)
            for line in child.stdout:
                log.write(line); log.flush(); print(line, end="", flush=True)
            if child.wait(): raise RuntimeError(f"Command failed; diagnostic log: {log_path}")
    identity = "desktop-melo-environment-" + uuid.uuid4().hex[:12]
    status = "failed"
    try:
        print("Installing an isolated Python 3.11 runtime...", flush=True)
        run([sys.executable, "-m", "pip", "install", "--target", work / "uv-tool", "uv==0.9.5"])
        uv = work / "uv-tool/bin/uv"
        run([uv, "python", "install", "3.11.11"])
        run([uv, "venv", "--python", "3.11.11", work / "venv"])
        python = work / "venv/bin/python"
        print("Installing Melo dependencies without changing parent packages...", flush=True)
        run([uv, "pip", "install", "--python", python, "--index-url",
             "https://download.pytorch.org/whl/cpu", "torch==2.6.0+cpu", "torchaudio==2.6.0+cpu"])
        run([uv, "pip", "install", "--python", python, *REQUIREMENTS])
        source = work / "MeloTTS"
        run(["git", "clone", "--quiet", "https://github.com/myshell-ai/MeloTTS.git", source])
        run(["git", "-C", source, "checkout", "--quiet", SOURCE_REV])
        commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        assert commit == SOURCE_REV
        (evidence / "english_only.patch").write_text(patch_english(source))
        env["PYTHONPATH"] = str(source)
        probe = work / "probe.py"
        probe.write_text(PROBE)
        print("Verifying model load and English text features on CPU...", flush=True)
        run([python, probe, work])
        run([uv, "pip", "check", "--python", python])
        freeze = subprocess.check_output([str(uv), "pip", "freeze", "--python", str(python)], env=env)
        (evidence / "requirements-resolved.txt").write_bytes(freeze)
        report = json.loads((work / "probe.json").read_text())
        assert parent_before == {p:version(p) for p in parent_before}
        report.update(source_revision=SOURCE_REV, bert_revision=BERT_REV, nltk_revision=NLTK_REV,
            parent_versions_unchanged=True, plan_manifest_sha256=PLAN_SHA,
            english_only_patch_sha256=digest(evidence / "english_only.patch"))
        (evidence / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        config = {"python":str(python), "source":str(source), "env":{
            k:env[k] for k in ("PYTHONPATH","NLTK_DATA","HF_HOME","PYTHONNOUSERSITE","USE_TF","USE_FLAX")},
            "work":str(work), "probe_report":str(work / "probe.json")}
        config["env"].update(MELO_BERT_DIR=report["bert_directory"],
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        (evidence / "runtime.json").write_text(json.dumps(config, indent=2))
        status = "passed"
    finally:
        (evidence / "status.json").write_text(json.dumps({"status":status,
            "dataset_audio_generated":False, "training_ready":False,
            "kokoro_listening_review_waived_for_remaining_clips":True,
            "kokoro_human_review_complete":False,
            "kokoro_chat_confirmed_clips":16, "kokoro_unreviewed_clips":150}, indent=2))
        if "RUNNER_BYTES" in globals(): (evidence / "setup_helper.py").write_bytes(RUNNER_BYTES)
        manifest = {p.name:{"sha256":digest(p), "bytes":p.stat().st_size}
                    for p in evidence.iterdir() if p.is_file() and p.name != "manifest.json"}
        (evidence / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
        for destination in (project / "02-experiments/asr" / identity,
                            personal / "experiments/asr" / identity):
            shutil.copytree(evidence, destination)
            for name, item in manifest.items():
                assert digest(destination / name) == item["sha256"], name
            assert (destination / "manifest.json").read_bytes() == (evidence / "manifest.json").read_bytes()
            print("Setup evidence saved and SHA-256 checked:", destination, flush=True)
    return config


if __name__ == "__main__":
    MELO_RUNTIME = main(PROJECT, PERSONAL, SYNTHESIS_PLAN_ROOT)

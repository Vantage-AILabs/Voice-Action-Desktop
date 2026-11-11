"""Plan the fixed review cohort and restore Kokoro without changing parent packages."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
import venv
from collections import Counter
from importlib.metadata import version
from pathlib import Path

# PINS is embedded below before publication to Drive.
PINS = {'kokoro': {'model_id': 'hexgrad/Kokoro-82M', 'revision': 'f3ff3571791e39611d31c381e3a41a3af07b4987', 'voice_sets': {'upstream_fit': ['af_heart', 'am_fenrir'], 'verifier_reserve': ['af_bella', 'am_michael'], 'model_selection': ['af_nicole', 'am_puck'], 'temperature': ['af_kore', 'af_nova'], 'policy': ['af_sarah', 'af_aoede']}, 'voice_files': {'af_heart': {'sha256': '0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff', 'bytes': 523425}, 'am_fenrir': {'sha256': '98e507eca1db08230ae3b6232d59c10aec9630022d19accac4f5d12fcec3c37a', 'bytes': 523430}, 'af_bella': {'sha256': '8cb64e02fcc8de0327a8e13817e49c76c945ecf0052ceac97d3081480e8e48d6', 'bytes': 523425}, 'am_michael': {'sha256': '9a443b79a4b22489a5b0ab7c651a0bcd1a30bef675c28333f06971abbd47bd37', 'bytes': 523435}, 'af_nicole': {'sha256': 'c5561808bcf5250fe8c5f5de32caf2d94f27e57e95befdb098c5c85991d4c5da', 'bytes': 523430}, 'am_puck': {'sha256': 'dd1d8973f4ce4b7d8ae407c77a435f485dabc052081b80ea75c4f30b84f36223', 'bytes': 523420}, 'af_kore': {'sha256': '8bfbc512321c3db49dff984ac675fa5ac7eaed5a96cc31104d3a9080e179d69d', 'bytes': 523420}, 'af_nova': {'sha256': 'e0233676ddc21908c37a1f102f6b88a59e4e5c1bd764983616eb9eda629dbcd2', 'bytes': 523420}, 'af_sarah': {'sha256': '49bd364ea3be9eb3e9685e8f9a15448c4883112a7c0ff7ab139fa4088b08cef9', 'bytes': 523425}, 'af_aoede': {'sha256': 'c03bd1a4c3716c2d8eaa3d50022f62d5c31cfbd6e15933a00b17fefe13841cc4', 'bytes': 523425}}, 'code_commit': 'dfb907a02bba8152ca444717ca5d78747ccb4bec', 'misaki_commit': 'fba1236595f2d2bf21d414ba6e57d25256afada3'}, 'melo': {'model_id': 'myshell-ai/MeloTTS-English', 'revision': 'bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef', 'config_sha256': '039116c927c70eaa4458d315ea83aaaa99e1fca1c621b50c8ca56b4a5700eb77', 'speakers': {'EN-US': 0, 'EN-BR': 1, 'EN_INDIA': 2, 'EN-AU': 3, 'EN-Default': 4}, 'sample_rate': 44100, 'files': [{'rfilename': 'checkpoint.pth', 'blobId': '783f3844ca1278c135ad6c25ad9804e5a4295fa4', 'size': 207860748, 'lfs': {'sha256': 'acd278040eaf9536908e2b965273df5a731c44d8f0da66cc5fed7972772ed23c', 'size': 207860748, 'pointerSize': 134}}, {'rfilename': 'config.json', 'blobId': 'c86f50565b62f3caa07fa9ad795db1169be2253a', 'size': 3488}], 'code_commit': '209145371cff8fc3bd60d7be902ea69cbdb7965a', 'selected_styles': ['EN-US', 'EN-BR', 'EN_INDIA', 'EN-AU']}}


def assign_voices(rows, review_ids, pins):
    import hashlib
    priority = lambda row: hashlib.sha256(("17|" + row["request_id"]).encode()).hexdigest()
    assignments = []
    for partition in (*pins["kokoro"]["voice_sets"], "test"):
        voices = pins["melo"]["selected_styles"] if partition == "test" else pins["kokoro"]["voice_sets"][partition]
        full_offset = review_offset = 0
        for intent in sorted({row["intent"] for row in rows}):
            group = sorted([r for r in rows if r["partition"] == partition and r["intent"] == intent], key=priority)
            assert group
            quota = Counter(voices[(full_offset + i) % len(voices)] for i in range(len(group)))
            full_offset += len(group)
            selected = [row for row in group if row["request_id"] in review_ids]
            remaining = [row for row in group if row["request_id"] not in review_ids]
            for index, row in enumerate(selected + remaining):
                if index < len(selected):
                    voice = voices[review_offset % len(voices)]
                    review_offset += 1
                else:
                    voice = next(v for v in voices if quota[v] > 0)
                assert quota[voice] > 0
                quota[voice] -= 1
                engine = "melo" if partition == "test" else "kokoro"
                record = {**row, "engine": engine, "model_id": pins[engine]["model_id"],
                          "model_revision": pins[engine]["revision"], "voice_id": voice,
                          "speed": 1.0, "asr_sample_rate": 16000,
                          "seed": int(priority(row)[:8], 16) % (2 ** 31),
                          "preselected_review": row["request_id"] in review_ids,
                          "audio_basename": hashlib.sha256(row["request_id"].encode()).hexdigest()[:20]}
                if engine == "melo":
                    record.update(language="EN", speaker_id=pins[engine]["speakers"][voice],
                                  native_sample_rate=pins[engine]["sample_rate"],
                                  sdp_ratio=0.2, noise_scale=0.6, noise_scale_w=0.8)
                else:
                    record.update(language_code="a", native_sample_rate=24000,
                                  voice_sha256=pins[engine]["voice_files"][voice]["sha256"])
                assignments.append(record)
            assert not any(quota.values())
    assert len(assignments) == len({r["request_id"] for r in assignments}) == 12000
    assert len({r["audio_basename"] for r in assignments}) == 12000
    review = [r for r in assignments if r["preselected_review"]]
    assert len(review) == 200 and sum(r["engine"] == "kokoro" for r in review) == 166
    assert sum(r["engine"] == "melo" for r in review) == 34
    for partition in (*pins["kokoro"]["voice_sets"], "test"):
        counts = Counter(r["voice_id"] for r in assignments if r["partition"] == partition)
        assert max(counts.values()) - min(counts.values()) <= 1
        review_counts = Counter(r["voice_id"] for r in review if r["partition"] == partition)
        assert set(counts) == set(review_counts)
        assert max(review_counts.values()) - min(review_counts.values()) <= 1
    assert len({v for vs in pins["kokoro"]["voice_sets"].values() for v in vs}) == 10
    assert Counter(r["voice_id"] for r in assignments if r["engine"] == "melo") == {v: 500 for v in pins["melo"]["selected_styles"]}
    return sorted(assignments, key=lambda r: r["request_id"])


def save_package(folder, project, personal, identity, base, file_sha):
    manifest = {p.name: {"sha256": file_sha(p), "bytes": p.stat().st_size} for p in sorted(folder.iterdir()) if p.name != "manifest.json"}
    (folder / "manifest.json").write_bytes(base["encoded"](manifest))
    destinations = (Path(project) / "02-experiments/asr" / identity, Path(personal) / "experiments/asr" / identity)
    for target in destinations:
        base["copy_verified"](folder, target)
        print("Saved and SHA-256 checked:", target, flush=True)
    assert (destinations[0] / "manifest.json").read_bytes() == (destinations[1] / "manifest.json").read_bytes()
    return destinations[0]


def main(base, checkpoint, project, personal, file_sha):
    assert (3, 10) <= sys.version_info[:2] < (3, 14), sys.version
    checkpoint = Path(checkpoint)
    assert file_sha(checkpoint / "manifest.json") == "c442a262d54f1916ad67755d6d2fe0ee56612a9c56ecfa4cb6e4d6837ed08b3a"
    base["verify_package"](checkpoint)
    keys = ("request_id", "partition", "intent", "reference_text")
    rows = []
    for part in (*PINS["kokoro"]["voice_sets"], "test"):
        with (checkpoint / (part + ".jsonl")).open() as stream:
            for line in stream:
                row = json.loads(line)
                rows.append({key: row[key] for key in keys})
    review_ids = {json.loads(line)["request_id"] for line in (checkpoint / "preselected_review_200.jsonl").read_text().splitlines()}
    assignments = assign_voices(rows, review_ids, PINS)
    summary = {"stage": "provisional_synthesis_plan_for_preselected_quality_review",
               "parent_checkpoint": checkpoint.name, "parent_manifest_sha256": file_sha(checkpoint / "manifest.json"),
               "seed": 17, "requests": 12000, "preselected_review": 200,
               "kokoro_review_requests": 166, "melo_review_requests": 34,
               "voice_counts": {part: dict(Counter(r["voice_id"] for r in assignments if r["partition"] == part)) for part in (*PINS["kokoro"]["voice_sets"], "test")},
               "test_generator": "MeloTTS-English", "review_ids_reselected": False,
               "melo_runtime_verified": False, "training_ready": False, "audio_generated": False}
    work = Path(tempfile.mkdtemp(prefix="desktop-synthesis-setup-"))
    plan = work / "plan"
    plan.mkdir()
    (plan / "source_pins.json").write_bytes(base["encoded"](PINS))
    (plan / "summary.json").write_bytes(base["encoded"](summary))
    for name, records in (("assignments.jsonl", assignments), ("review_queue_200.jsonl", [r for r in assignments if r["preselected_review"]])):
        with (plan / name).open("wb") as stream:
            for record in records:
                stream.write(base["encoded"](record))
    plan_id = "desktop-synthesis-plan-" + file_sha(plan / "assignments.jsonl")[:16] + "-" + file_sha(plan / "source_pins.json")[:8]
    plan_root = save_package(plan, project, personal, plan_id, base, file_sha)
    print("Plan saved: 166 Kokoro review requests; 34 held-out Melo requests", flush=True)
    environment = work / "environment"
    environment.mkdir()
    parent_versions = {name: version(name) for name in ("torch", "transformers")}
    env_root = work / "venv"
    python = env_root / "bin/python"
    child_env = dict(os.environ, USE_TF="0", USE_FLAX="0", PYTHONUNBUFFERED="1")
    report = {"stage": "kokoro_environment_rebuild", "status": "started", "parent_checkpoint": checkpoint.name, "synthesis_plan": plan_root.name}
    def run(command, log_name):
        result = subprocess.run(command, env=child_env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        output = result.stdout or ""
        (environment / log_name).write_text(output)
        if result.returncode:
            print("\n".join(output.splitlines()[-100:]))
            raise RuntimeError(f"Command failed: {log_name}; exit code {result.returncode}")
        return output
    try:
        print("Creating isolated Kokoro environment without ensurepip...", flush=True)
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(env_root)
        run([sys.executable, "-m", "pip", "--python", str(python), "install", "--ignore-installed", "pip"], "pip-bootstrap.log")
        constraints = environment / "constraints.txt"
        constraints.write_text("torch==" + parent_versions["torch"] + "\n")
        missing = [name for name in ("git", "espeak-ng") if shutil.which(name) is None]
        if missing:
            run(["apt-get", "-qq", "update"], "apt-update.log")
            run(["apt-get", "-qq", "-y", "install", *missing], "apt-install.log")
        print("Installing pinned source packages in the venv...", flush=True)
        run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-c", str(constraints),
             "--report", str(environment / "pip-install-report.json"),
             "kokoro @ git+https://github.com/hexgrad/kokoro.git@" + PINS["kokoro"]["code_commit"],
             "misaki[en] @ git+https://github.com/hexgrad/misaki.git@" + PINS["kokoro"]["misaki_commit"],
             "transformers==4.57.6", "soundfile==0.13.1", "spacy==3.8.16", "scipy==1.16.3", "numpy==2.1.3"], "dependencies.log")
        print("Installing the English phonemizer model...", flush=True)
        run([str(python), "-m", "pip", "install", "--no-deps", "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"], "english-model.log")
        probe = "import json,sys,torch,spacy; from kokoro import KModel,KPipeline; from importlib.metadata import distribution,version; " \
                "pins=json.loads(sys.argv[1]); assert all(json.loads(distribution(n).read_text('direct_url.json'))['vcs_info']['commit_id']==p for n,p in pins.items()); " \
                "spacy.load('en_core_web_sm'); print(json.dumps({'versions':{n:version(n) for n in ['torch','kokoro','misaki','transformers','spacy','numpy','scipy']},'cuda_available':torch.cuda.is_available()}))"
        pins = {"kokoro": PINS["kokoro"]["code_commit"], "misaki": PINS["kokoro"]["misaki_commit"]}
        output = run([str(python), "-c", probe, json.dumps(pins)], "probe.log")
        report.update(json.loads(output.strip().splitlines()[-1]))
        assert report["versions"]["torch"] == parent_versions["torch"]
        assert all(version(name) == value for name, value in parent_versions.items())
        report.update(status="passed", parent_versions_unchanged=True, audio_generated=False)
        (environment / "pip-freeze.txt").write_text(run([str(python), "-m", "pip", "freeze"], "pip-freeze.log"))
    except Exception as error:
        report.update(status="failed", error=str(error), audio_generated=False)
        (environment / "environment.json").write_bytes(base["encoded"](report))
        save_package(environment, project, personal, "desktop-kokoro-setup-failed-" + uuid.uuid4().hex[:12], base, file_sha)
        raise
    (environment / "environment.json").write_bytes(base["encoded"](report))
    save_package(environment, project, personal, "desktop-kokoro-environment-" + uuid.uuid4().hex[:12], base, file_sha)
    print(json.dumps({**summary, "kokoro_environment": report}, indent=2))
    print("Synthesis plan and Kokoro environment: PASS")
    return {"SYNTHESIS_PLAN_ROOT": plan_root, "TTS_WORK": work, "TTS_PYTHON": python,
            "TTS_CHILD_ENV": child_env, "DESKTOP_SYNTHESIS_PINS": PINS}


if __name__ == "__main__":
    SYNTHESIS_SETUP_STATE = main(base, DESKTOP_ANNOTATED_ROOT, PROJECT, PERSONAL, file_sha)

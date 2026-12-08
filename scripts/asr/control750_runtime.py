import ctypes
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path, PurePosixPath
import site
import time
import uuid

from src.asr.pilot import adapt_segments, inspect_audio, sha256_file

model_dir = Path(os.environ['LOCALAPPDATA']) / 'VoiceActionAssistant/models/control750-ct2-fp16-9b107311dd8a'
metadata = json.loads((model_dir / 'export-metadata.json').read_text(encoding='utf-8'))
if (metadata['identity']['selected_step'] != 750
        or metadata['adapter_merge_checks'] != 'passed'
        or metadata['ct2_fixture_checks'] != 'passed'):
    raise ValueError('Unexpected model identity or failed export checks.')
print('Verifying model files...', flush=True)
hashes = metadata['model_files']
if not {'model.bin', 'config.json'}.issubset(hashes):
    raise ValueError('Model manifest is incomplete.')
for name, expected in hashes.items():
    parts = PurePosixPath(name).parts
    if not parts or name.startswith('/') or '\\' in name or '..' in parts or ':' in name:
        raise ValueError('Unsafe model manifest path.')
    path = model_dir.joinpath(*parts)
    if not path.resolve().is_relative_to(model_dir.resolve()) or sha256_file(path) != expected:
        raise ValueError('Model verification failed: ' + name)

dll_handles, libraries = [], []
directories = sorted({p.parent for location in site.getsitepackages()
                      for p in (Path(location) / 'nvidia').rglob('*.dll')})
for directory in directories:
    dll_handles.append(os.add_dll_directory(str(directory)))
for name in ['cublasLt64_12.dll', 'cublas64_12.dll', 'cudnn64_9.dll']:
    matches = [d / name for d in directories if (d / name).is_file()]
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one installed runtime DLL: ' + name)
    libraries.append(ctypes.WinDLL(str(matches[0])))

from faster_whisper import WhisperModel
settings = dict(language='en', task='transcribe', beam_size=1, temperature=0.0,
                vad_filter=False, word_timestamps=False,
                condition_on_previous_text=False, without_timestamps=True,
                max_new_tokens=128, suppress_blank=True,
                suppress_tokens=metadata['decoding']['suppress_tokens'],
                compression_ratio_threshold=None, log_prob_threshold=None,
                no_speech_threshold=None)
producer_config = dict(device='cuda', compute_type='float16', decoding=settings,
                       faster_whisper=version('faster-whisper'),
                       ctranslate2=version('ctranslate2'), model_file_hashes=hashes)
import hashlib
producer = 'control750-ct2:' + hashlib.sha256(
    json.dumps(producer_config, sort_keys=True).encode()).hexdigest()
started = time.perf_counter()
model = WhisperModel(str(model_dir), device='cuda', compute_type='float16', local_files_only=True)
load_seconds = time.perf_counter() - started

def run(audio_path):
    audio = inspect_audio(audio_path)
    started = time.perf_counter()
    segments, _ = model.transcribe(str(audio_path), **settings)
    rows = [{key: getattr(s, key) for key in
             ('start', 'end', 'text', 'avg_logprob', 'no_speech_prob')} for s in segments]
    inference_seconds = time.perf_counter() - started
    request_id = 'control750-' + uuid.uuid4().hex
    result, evidence = adapt_segments(request_id, audio, rows, producer)
    payload = dict(record_kind='real_asr_local_not_pipeline_validation',
                   asr_result=asdict(result), audio_record=asdict(audio), evidence=evidence,
                   producer_config=producer_config,
                   timing=dict(model_load_seconds=load_seconds, inference_seconds=inference_seconds))
    output = Path('artifacts/local/asr') / request_id
    output.mkdir(parents=True, exist_ok=False)
    (output / 'result.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                                 allow_nan=False), encoding='utf-8')
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
    print('Inference seconds:', round(inference_seconds, 3))
    print('Saved:', output / 'result.json')
    return result


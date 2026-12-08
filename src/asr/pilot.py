"""Bounded ASR interface pilot; --smoke never downloads or runs a model."""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import time
import uuid
import wave

from src.shared.contracts import ASRResult


@dataclass(frozen=True)
class AudioRecord:
    sha256: str
    sample_rate_hz: int
    channels: int
    sample_width_bytes: int
    frames: int
    duration_s: float


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inspect_audio(path: Path) -> AudioRecord:
    """Pilot accepts mono PCM16 WAV at 16 kHz, <=10s; never relabels/resamples."""
    with wave.open(str(path), 'rb') as audio:
        channels, width, rate, frames, compression, _ = audio.getparams()
        if (channels, width, rate, compression) != (1, 2, 16000, 'NONE'):
            raise ValueError('Pilot requires mono PCM16 WAV at 16000 Hz; convert explicitly first.')
        if frames <= 0 or frames > 160000:
            raise ValueError('App pilot requires 0 < duration <= 10 seconds; no truncation.')
        data = audio.readframes(frames)
        if len(data) != frames * width * channels:
            raise ValueError('Truncated WAV payload')
    return AudioRecord(sha256_file(path), rate, channels, width, frames, frames / rate)


def adapt_segments(request_id: str, audio: AudioRecord, segments: list[dict], producer: str):
    """Backend aggregates are evidence, not calibrated probabilities of correctness."""
    if not request_id.strip() or not producer.strip():
        raise ValueError('Nonempty request and producer IDs required')
    rows = []
    for segment in segments:
        start, end = float(segment['start']), float(segment['end'])
        if not all(math.isfinite(x) for x in (start, end)) or not 0 <= start < end <= audio.duration_s:
            raise ValueError('Invalid segment interval')
        text = segment['text']
        if not isinstance(text, str):
            raise ValueError('Segment text must be a string')
        row = {'start': start, 'end': end, 'text': text}
        for key in ('avg_logprob', 'no_speech_prob'):
            value = segment.get(key)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError('Invalid score: ' + key)
                if (key == 'avg_logprob' and value > 0) or (key == 'no_speech_prob' and not 0 <= value <= 1):
                    raise ValueError('Out-of-range score: ' + key)
            row[key] = value
        rows.append(row)
    text = ''.join(row['text'] for row in rows).strip()
    # If any required segment score is absent, the aggregate stays unavailable.
    logprob = None
    if rows and all(row['avg_logprob'] is not None for row in rows):
        duration = sum(row['end'] - row['start'] for row in rows)
        logprob = sum((row['end'] - row['start']) * row['avg_logprob'] for row in rows) / duration
    no_speech = None
    if rows and all(row['no_speech_prob'] is not None for row in rows):
        no_speech = max(row['no_speech_prob'] for row in rows)
    result = ASRResult('0.1', request_id, text, 'ok' if text else 'no_usable_speech',
                       producer, audio.duration_s, logprob, no_speech, None)
    evidence = {'segments': rows, 'word_hypotheses': None,
                'critical_word_confidence': None,
                'aggregation_id': 'duration-weighted-logprob_max-nospeech_v1',
                'missing_reason': 'Critical-word predictor and word alignment are not implemented.'}
    return result, evidence


def critical_mask(text: str, offsets: list[tuple[int, int]], spans: list[tuple[int, int]]) -> list[int]:
    """Reference mask over full-text Unicode offsets; zero-length controls keep weight 1.

    Requires offsets from the matching whole-sentence tokenizer; does not tokenize words.
    Real Whisper tokenizer/byte-alignment verification is a separate pending pilot.
    """
    for start, end in spans:
        if not 0 <= start < end <= len(text):
            raise ValueError('Critical span outside original text')
    mask = []
    for start, end in offsets:
        if not 0 <= start <= end <= len(text):
            raise ValueError('Token offset outside original text')
        mask.append(int(start < end and any(start < b and end > a for a, b in spans)))
    return mask


def _code_commit():
    try:
        root = Path(__file__).resolve().parents[2]
        return subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_real(audio_path: Path, model_dir: Path, device: str, compute_type: str, request_id: str):
    audio = inspect_audio(audio_path)
    # Local-only, explicitly supplied converted model; no mutable implicit download.
    model_dir = model_dir.resolve()
    if not model_dir.is_dir() or not (model_dir / 'model.bin').is_file() or not (model_dir / 'config.json').is_file():
        raise ValueError('Provide a local CTranslate2-converted Turbo model directory')
    # Converted config schemas do not reliably expose Transformer layer counts.
    # Model-family provenance is reviewed separately; hashes bind the actual files.
    json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))
    from faster_whisper import WhisperModel
    # Hash actual files so the producer describes the supplied model, not an unverified name.
    model_hashes = {str(p.relative_to(model_dir)): sha256_file(p)
                    for p in sorted(model_dir.rglob('*')) if p.is_file()}
    settings = {'device': device, 'compute_type': compute_type, 'language': 'en',
                'task': 'transcribe', 'beam_size': 1, 'temperature': 0.0,
                'vad_filter': False, 'word_timestamps': False,
                'condition_on_previous_text': False, 'without_timestamps': True,
                'backend_version': importlib.metadata.version('faster-whisper'),
                'model_file_hashes': model_hashes}
    producer = 'faster-whisper-turbo-pilot:' + hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    start = time.perf_counter()
    model = WhisperModel(str(model_dir), device=device, compute_type=compute_type, local_files_only=True)
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    segments, _ = model.transcribe(str(audio_path), language='en', task='transcribe', beam_size=1,
                                   temperature=0.0, vad_filter=False, word_timestamps=False,
                                   condition_on_previous_text=False, without_timestamps=True)
    rows = [{key: getattr(s, key) for key in ('start', 'end', 'text', 'avg_logprob', 'no_speech_prob')}
            for s in segments]
    inference_s = time.perf_counter() - start
    result, evidence = adapt_segments(request_id, audio, rows, producer)
    return {'record_kind': 'real_asr_pilot_not_benchmark', 'audio_record': asdict(audio),
            'asr_result': asdict(result), 'evidence': evidence, 'producer_config': settings,
            'timing': {'cold_model_load_s': load_s, 'first_inference_s': inference_s}}


def smoke(request_id: str):
    audio = AudioRecord('fixture-not-a-real-file', 16000, 1, 2, 32000, 2.0)
    result, evidence = adapt_segments(request_id, audio,
        [{'start': 0, 'end': 2, 'text': 'Copy report.pdf to Archive', 'avg_logprob': -0.2,
          'no_speech_prob': 0.01}], 'mock_fixture_v1')
    text = result.recognized_text
    return {'record_kind': 'mock_fixture_not_model_output', 'asr_result': asdict(result),
            'audio_record': asdict(audio), 'evidence': evidence,
            'mask_example': {'text': text, 'offset_source': 'handwritten_fixture_not_Whisper',
                             'critical_spans': [[0, 4], [5, 15], [19, 26]],
                             'token_offsets': [[0, 0], [0, 4], [4, 11], [11, 15], [15, 18], [18, 26], [0, 0]],
                             'mask': critical_mask(text, [(0, 0), (0, 4), (4, 11), (11, 15), (15, 18), (18, 26), (0, 0)],
                                                   [(0, 4), (5, 15), (19, 26)])}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--audio', type=Path)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--compute-type', choices=['int8', 'float32', 'float16'], default='int8')
    p.add_argument('--output-root', type=Path, default=Path('artifacts/local/asr'))
    args = p.parse_args()
    if not args.smoke and (args.audio is None or args.model_dir is None):
        p.error('Choose --smoke or supply both --audio and --model-dir')
    if args.smoke and (args.audio is not None or args.model_dir is not None):
        p.error('Smoke fixtures cannot be combined with real audio/model options')
    run_id = 'asr-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    folder = args.output_root / run_id
    folder.mkdir(parents=True, exist_ok=False)
    metadata = {'run_id': run_id, 'owner_role': 'ASR', 'code_commit': _code_commit(),
                'python': platform.python_version(), 'status': 'running', 'is_training': False,
                'entrypoint_sha256': sha256_file(Path(__file__)),
                'contracts_sha256': sha256_file(Path(__file__).resolve().parents[1] / 'shared' / 'contracts.py')}
    try:
        payload = smoke(run_id) if args.smoke else run_real(args.audio, args.model_dir, args.device, args.compute_type, run_id)
        with (folder / 'result.json').open('x', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        metadata['status'] = 'completed'
        print('Result:', folder / 'result.json')
        print('Kind:', payload['record_kind'])
    except Exception as exc:
        metadata.update(status='failed', error_type=type(exc).__name__, error_message=str(exc))
        raise
    finally:
        with (folder / 'run.json').open('x', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()

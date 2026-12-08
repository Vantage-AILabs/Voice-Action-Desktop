from tempfile import TemporaryFile
from threading import Event

import numpy as np
import pytest

from src.desktop_app.customer_audio import CHUNK_SECONDS, SAMPLE_RATE, VoiceCapture, transcribe_capture
from src.shared.contracts import ASRResult


def test_capture_tracks_audio_until_explicit_stop():
    reached = Event()
    release = Event()
    calls = []

    class Stream:
        def __init__(self, **kwargs):
            assert kwargs["samplerate"] == SAMPLE_RATE
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def read(self, frames):
            calls.append(frames)
            if len(calls) == 68:
                reached.set()
                assert release.wait(5)
            return np.full(frames, 800, dtype="<i2").tobytes(), False

    capture = VoiceCapture(stream_factory=Stream)
    try:
        assert reached.wait(5)
        assert sum(calls) > 5 * SAMPLE_RATE
        assert capture.started_at is not None
    finally:
        capture.request_stop()
        release.set()
        with capture.finish() as audio:
            assert len(audio.read()) == sum(calls) * 2


def test_long_capture_has_bounded_chunks_and_preserves_whole_transcript():
    class Recorded:
        sample_rate = SAMPLE_RATE

        def finish(self):
            file = TemporaryFile()
            file.write(np.full((CHUNK_SECONDS + 8) * SAMPLE_RATE, 800, dtype="<i2").tobytes())
            file.seek(0)
            return file

    calls = []

    class Model:
        def transcribe(self, audio, *, duration):
            assert len(audio) == duration * SAMPLE_RATE
            calls.append(duration)
            return ASRResult("0.1", str(len(calls)), f"chunk {len(calls)}", "ok", "fixture", duration)

    result = transcribe_capture(Recorded(), Model())
    assert calls == [CHUNK_SECONDS, 8]
    assert result.recognized_text == "chunk 1 chunk 2"
    assert result.audio_duration_s == CHUNK_SECONDS + 8


def test_audio_overflow_fails_closed():
    class Stream:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, frames):
            return bytes(frames * 2), True

    capture = VoiceCapture(stream_factory=Stream)
    capture._thread.join(timeout=5)
    with pytest.raises(RuntimeError, match="audio was dropped"):
        capture.finish()


def test_digital_silence_does_not_invoke_whisper():
    class Recorded:
        sample_rate = SAMPLE_RATE

        def finish(self):
            audio = TemporaryFile()
            audio.write(bytes(2 * SAMPLE_RATE * 2))
            audio.seek(0)
            return audio

    result = transcribe_capture(Recorded(), object())
    assert result.status == "no_speech"
    assert result.audio_duration_s == 2



def test_stalled_microphone_releases_worker_without_partial_audio(monkeypatch):
    began, release = Event(), Event()

    class Stall:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self, frames):
            began.set()
            release.wait(5)
            return bytes(frames * 2), False

    monkeypatch.setattr("src.desktop_app.customer_audio.STOP_TIMEOUT_SECONDS", .02)
    capture = VoiceCapture(stream_factory=Stall)
    try:
        assert began.wait(2)
        with pytest.raises(RuntimeError, match="Microphone did not stop"):
            capture.finish()
        assert capture._audio is None
    finally:
        release.set()
        capture._thread.join(timeout=2)

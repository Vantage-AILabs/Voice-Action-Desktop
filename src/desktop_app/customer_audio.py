"""Start/stop capture to a private temporary file with bounded working memory."""
from __future__ import annotations

from dataclasses import replace
from tempfile import TemporaryFile
from threading import Event, Lock, Thread
from time import monotonic
import uuid

import numpy as np

from src.shared.contracts import ASRResult

SAMPLE_RATE = 16000
SAMPLE_BYTES = 2
CHUNK_SECONDS = 25
STOP_TIMEOUT_SECONDS = 3


class VoiceCapture:
    def __init__(self, *, stream_factory=None):
        self._stream_factory = stream_factory
        self.sample_rate = SAMPLE_RATE
        self._audio = TemporaryFile(mode="w+b")
        self._stop = Event()
        self._audio_lock = Lock()
        self.error = None
        self.started_at = None
        self.level = 0.0
        self._thread = Thread(target=self._record, name="microphone-capture", daemon=True)
        self._thread.start()

    def _record(self):
        try:
            factory = self._stream_factory
            if factory is None:
                import sounddevice
                factory = sounddevice.RawInputStream
                try:
                    sounddevice.check_input_settings(samplerate=SAMPLE_RATE, channels=1, dtype="int16")
                except sounddevice.PortAudioError:
                    device = sounddevice.query_devices(kind="input")
                    self.sample_rate = round(device["default_samplerate"])
            if self._stop.is_set():
                return
            block_size = max(1, self.sample_rate // 10)
            with factory(samplerate=self.sample_rate, channels=1, dtype="int16",
                         blocksize=block_size) as stream:
                self.started_at = monotonic()
                while not self._stop.is_set():
                    data, overflowed = stream.read(block_size)
                    if overflowed:
                        raise RuntimeError("Microphone audio was dropped. Record the command again.")
                    with self._audio_lock:
                        if self._audio is None:
                            return
                        self._audio.write(data)
                    samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
                    self.level = min(1.0, float(np.sqrt(np.mean(samples ** 2))) / 6500)
        except Exception as exc:
            self.error = exc
        finally:
            self.level = 0.0

    def request_stop(self):
        self._stop.set()

    def finish(self):
        """Wait for the final read, and transfer ownership of the temporary audio."""
        self.request_stop()
        self._thread.join(timeout=STOP_TIMEOUT_SECONDS)
        with self._audio_lock:
            audio, self._audio = self._audio, None
        if audio is None:
            raise RuntimeError("This recording has already ended.")
        if self._thread.is_alive():
            audio.close()
            raise RuntimeError("Microphone did not stop. Reconnect it before trying again.")
        if self.error:
            audio.close()
            raise RuntimeError(f"Microphone unavailable. {self.error}") from self.error
        audio.seek(0)
        return audio


def transcribe_capture(capture, models):
    """Transcribe the entire take in bounded chunks. Always dispose of the audio."""
    outputs = []
    duration = 0.0
    transcript_length = 0
    with capture.finish() as audio:
        rate = capture.sample_rate
        max_frames = rate * CHUNK_SECONDS
        while raw := audio.read(max_frames * SAMPLE_BYTES):
            pcm = np.frombuffer(raw, dtype="<i2")
            seconds = len(pcm) / rate
            duration += seconds
            if not np.any(pcm):
                continue
            chunk = pcm.astype(np.float32) / 32768
            if rate != SAMPLE_RATE:
                indices = np.arange(round(seconds * SAMPLE_RATE), dtype=np.float64) * rate / SAMPLE_RATE
                chunk = np.interp(indices, np.arange(len(chunk)), chunk).astype(np.float32)
            if not len(chunk):
                continue
            # Keep the same local Whisper decoder as the earlier desktop app.
            # The optional ONNX silence detector can terminate this Windows process.
            result = models.transcribe(chunk, duration=seconds)
            if result.status == "ok" and result.recognized_text.strip():
                transcript_length += len(result.recognized_text.strip()) + bool(outputs)
                if transcript_length > 4096:
                    raise ValueError("The transcript is too long for one command. Record a shorter command, or type it.")
                outputs.append(result)
    if not outputs:
        return ASRResult("0.1", uuid.uuid4().hex, "", "no_speech", "desktop-recording", duration)
    if len(outputs) == 1:
        return replace(outputs[0], audio_duration_s=duration)
    return ASRResult(
        "0.1", uuid.uuid4().hex, " ".join(x.recognized_text.strip() for x in outputs),
        "ok", outputs[0].asr_producer, duration,
        avg_logprob=min((x.avg_logprob for x in outputs if x.avg_logprob is not None), default=None),
        no_speech_prob=max((x.no_speech_prob for x in outputs if x.no_speech_prob is not None), default=None),
    )

"""Local microphone transcription UI. Does not execute desktop commands."""
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import uuid
import wave


def main():
    root = tk.Tk()
    root.title('Control750 | Voice to Text')
    root.geometry('780x500')
    events = queue.Queue()
    state = {'busy': True, 'runtime': None}
    status = tk.StringVar(value='Verifying and loading the local model...')
    ttk.Label(root, text='Control750 — English speech', font=('Segoe UI', 17)).pack(pady=14)
    ttk.Label(root, textvariable=status, wraplength=740).pack(pady=8)
    controls = ttk.Frame(root)
    controls.pack(pady=10)
    microphone = ttk.Combobox(controls, state='readonly', width=48)
    microphone.pack(side='left', padx=6)
    duration = ttk.Combobox(controls, values=['3', '5', '8'], state='readonly', width=4)
    duration.set('5')
    duration.pack(side='left')
    ttk.Label(controls, text='seconds').pack(side='left', padx=6)
    text = tk.Text(root, wrap='word', font=('Segoe UI', 16), height=9)
    text.pack(fill='both', expand=True, padx=18, pady=10)
    ttk.Label(root, text='Audio and ASRResult are saved locally. No desktop actions are executed.').pack(pady=5)

    def load():
        try:
            import sounddevice as sd
            from scripts.asr import control750_runtime as runtime
            devices = [(i, d['name']) for i, d in enumerate(sd.query_devices())
                       if d['max_input_channels'] > 0]
            if not devices:
                raise RuntimeError('No input microphone found.')
            events.put(('ready', (runtime, devices, int(sd.default.device[0]))))
        except Exception as exc:
            events.put(('fatal', str(exc)))

    def record(device_id, seconds):
        try:
            import av
            import numpy as np
            import sounddevice as sd
            device = sd.query_devices(device_id, 'input')
            rate = int(round(device['default_samplerate']))
            sd.check_input_settings(device=device_id, samplerate=rate, channels=1, dtype='int16')
            events.put(('status', 'Recording now — speak naturally...'))
            try:
                audio = sd.rec(rate * seconds, samplerate=rate, channels=1,
                               dtype='int16', device=device_id)
                flags = sd.wait()
            finally:
                sd.stop()
            if flags:
                raise RuntimeError('Recording buffer error: ' + str(flags))
            if not np.any(audio):
                raise RuntimeError('Microphone returned only zero samples.')
            events.put(('status', 'Transcribing...'))
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(audio.T), format='s16', layout='mono')
            frame.sample_rate = rate
            resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
            frames = list(resampler.resample(frame)) + list(resampler.resample(None))
            payload = b''.join(f.to_ndarray().astype('<i2', copy=False).tobytes() for f in frames)
            if not payload or len(payload) > 320000:
                raise ValueError('Invalid resampled audio duration.')
            folder = Path('artifacts/local/asr/microphone')
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / ('mic-' + uuid.uuid4().hex + '.wav')
            with wave.open(str(path), 'wb') as output:
                output.setnchannels(1)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(payload)
            result = state['runtime'].run(path)
            events.put(('result', result.recognized_text or '[No usable speech]'))
        except Exception as exc:
            events.put(('error', str(exc)))

    def start():
        if state['busy']:
            return
        index = microphone.current()
        if index < 0:
            return
        state['busy'] = True
        button.config(state='disabled')
        status.set('Starting microphone...')
        threading.Thread(target=record, args=(state['devices'][index][0], int(duration.get())), daemon=True).start()

    button = ttk.Button(root, text='Record and transcribe', command=start, state='disabled')
    button.pack(pady=12)

    def poll():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == 'ready':
                    runtime, devices, default_id = value
                    state.update(runtime=runtime, devices=devices, busy=False)
                    microphone['values'] = [f'{i}: {name}' for i, name in devices]
                    microphone.current(next((n for n, d in enumerate(devices) if d[0] == default_id), 0))
                    button.config(state='normal')
                    status.set('Ready. Select a microphone, then click Record.')
                elif kind == 'status':
                    status.set(value)
                elif kind == 'result':
                    text.delete('1.0', 'end')
                    text.insert('1.0', value)
                    status.set('Done. Ready for another recording.')
                    state['busy'] = False
                    button.config(state='normal')
                elif kind in ('error', 'fatal'):
                    status.set(value)
                    state['busy'] = False
                    button.config(state='normal' if kind == 'error' else 'disabled')
                    messagebox.showerror('Control750', value)
        except queue.Empty:
            pass
        root.after(100, poll)

    def close():
        if state['busy']:
            messagebox.showinfo('Control750', 'Wait for the current operation to finish.')
        else:
            root.destroy()

    root.protocol('WM_DELETE_WINDOW', close)
    threading.Thread(target=load, daemon=True).start()
    poll()
    root.mainloop()


if __name__ == '__main__':
    main()

import ast
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import types
import unittest
import uuid
import wave
import time
from src.asr.pilot import inspect_audio, adapt_segments

class RuntimeTest(unittest.TestCase):
    def test_contract_and_saved_result(self):
        source=Path('scripts/asr/control750_runtime.py').read_text()
        function=next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name=='run')
        segment=types.SimpleNamespace(start=0.0,end=1.0,text=' Open calculator.',avg_logprob=-0.1,no_speech_prob=0.01)
        class Model:
            def transcribe(self, *args, **kwargs):
                return iter([segment]), None
        namespace=dict(inspect_audio=inspect_audio,adapt_segments=adapt_segments,asdict=asdict,
                       model=Model(),time=time,uuid=uuid,Path=Path,json=json,settings={},
                       producer='test-model',producer_config={},load_seconds=0.1)
        exec(compile(ast.Module(body=[function],type_ignores=[]),'runtime','exec'),namespace)
        import os
        old=Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            os.chdir(folder)
            try:
                with wave.open('input.wav','wb') as wav:
                    wav.setparams((1,2,16000,0,'NONE','not compressed'))
                    wav.writeframes(b'\0\0'*16000)
                result=namespace['run'](Path('input.wav'))
                self.assertEqual(result.recognized_text,'Open calculator.')
                self.assertIsNone(result.critical_word_confidence)
                output=list(Path('artifacts/local/asr').glob('*/result.json'))
                self.assertEqual(len(output),1)
                self.assertEqual(json.loads(output[0].read_text())['asr_result']['status'],'ok')
                with self.assertRaises(FileNotFoundError):
                    namespace['run'](Path('missing.wav'))
            finally:
                os.chdir(old)

if __name__=='__main__': unittest.main()

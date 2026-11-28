"""Offline integrity checks for prepared inputs and bounded archive restoration."""
from pathlib import Path
import io
import json
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from src.asr import slurp_control as control


class SlurpControlIntegrityTests(unittest.TestCase):
    def test_same_size_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'labels.jsonl').write_bytes(b'correct')
            control.write_json(root / 'manifest.json', control.make_manifest(root))
            control.verify_manifest(root)
            (root / 'labels.jsonl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                control.verify_manifest(root)

    def test_manifest_cannot_read_outside_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'package'
            root.mkdir()
            outside = root.parent / 'outside.txt'
            outside.write_text('outside')
            control.write_json(root / 'manifest.json', {
                '../outside.txt': {'bytes': outside.stat().st_size,
                                   'sha256': control.sha256(outside)}})
            with self.assertRaisesRegex(ValueError, 'Invalid manifest path'):
                control.verify_manifest(root)

    def build_archive_context(self, base):
        root = Path(base)
        source = root / 'project/01-datasets/raw/v001/slurp-audio-4274930/slurp_real.tar.gz'
        source.parent.mkdir(parents=True)
        with tarfile.open(source, 'w:gz') as archive:
            for name, data in [('slurp_real/wanted.flac', b'fixture'),
                               ('slurp_real/unwanted.flac', b'not-selected')]:
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        local = root / 'local'
        local.mkdir()
        return source, {'project': root / 'project', 'local': local,
                        'rows': [{'audio_archive_relative_path': 'slurp_real/wanted.flac'}]}

    def test_archive_restores_only_manifest_candidates(self):
        if Path('/content/slurp-downloads/slurp_real.tar.gz').is_file():
            self.skipTest('A real Colab archive occupies the optional cache path')
        with tempfile.TemporaryDirectory() as directory:
            archive, context = self.build_archive_context(directory)
            with patch.object(control, 'ARCHIVE_SHA256', control.sha256(archive)):
                control.stage_audio(context)
            self.assertEqual((context['audio_root'] / 'slurp_real/wanted.flac').read_bytes(), b'fixture')
            self.assertFalse((context['audio_root'] / 'slurp_real/unwanted.flac').exists())

    def test_bad_archive_digest_stops_before_extraction(self):
        if Path('/content/slurp-downloads/slurp_real.tar.gz').is_file():
            self.skipTest('A real Colab archive occupies the optional cache path')
        with tempfile.TemporaryDirectory() as directory:
            archive, context = self.build_archive_context(directory)
            with patch.object(control, 'ARCHIVE_SHA256', '0' * 64):
                with self.assertRaisesRegex(ValueError, 'Archive checksum mismatch'):
                    control.stage_audio(context)
            self.assertFalse((context['local'] / 'audio').exists())


if __name__ == '__main__':
    unittest.main()

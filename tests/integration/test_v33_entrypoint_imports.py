"""Prevent PYTHONPATH regression in the real-weight smoke CLI."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

class SmokeEntrypointImportTests(unittest.TestCase):
    def test_model_smoke_imports_package_from_unrelated_cwd(self):
        entrypoint = PACKAGE_ROOT / "scripts" / "model_smoke_v33.py"
        with tempfile.TemporaryDirectory() as cwd:
            proc = subprocess.run(
                [sys.executable, str(entrypoint), "--help"], cwd=cwd,
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--base-verifier-dir", proc.stdout)

if __name__ == "__main__":
    unittest.main()

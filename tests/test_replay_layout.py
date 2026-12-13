"""Check that a clean checkout can still run the frozen offline tools."""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ReplayLayoutTests(unittest.TestCase):
    def test_rebuild_and_verify(self):
        with tempfile.TemporaryDirectory() as parent:
            dest = Path(parent) / 'replay'
            command = [sys.executable, '-B', 'scripts/prepare_replay.py', str(dest)]
            subprocess.run(command, cwd=ROOT, check=True)
            for line in (ROOT / 'setup/reproduction/layout.sha256').read_text('utf-8').splitlines():
                digest, name = line.split('  ', 1)
                folder = 'setup' if name.startswith('configs/') else 'checks'
                restored = dest / folder / Path(name).name
                self.assertEqual(hashlib.sha256(restored.read_bytes()).hexdigest(), digest, name)

            for script in ('check_navigation_repository', 'check_navigation_reproduction_unit',
                           'verify_w8a8_release'):
                with self.subTest(script=script):
                    result = subprocess.run([sys.executable, '-B', f'checks/{script}.py'],
                                            cwd=dest, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

            self.assertFalse((dest / 'logs').exists())
            self.assertFalse((dest / 'models').exists())
            marker = dest / 'checks/verify_w8a8_release.py'
            marker.write_bytes(b'local change')
            self.assertNotEqual(subprocess.run(command, cwd=ROOT, capture_output=True).returncode, 0)
            self.assertEqual(marker.read_bytes(), b'local change')


if __name__ == '__main__':
    unittest.main()

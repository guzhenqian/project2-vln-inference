"""Check that a clean checkout can still run the frozen offline tools."""
import csv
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
            with (ROOT / 'setup/reproduction/kernel_paths.tsv').open(encoding='utf-8', newline='') as stream:
                kernels = {row['source_path']: row['replay_path']
                           for row in csv.DictReader(stream, delimiter='\t')}
            for line in (ROOT / 'setup/reproduction/layout.sha256').read_text('utf-8').splitlines():
                digest, name = line.split('  ', 1)
                folder = 'setup' if name.startswith('configs/') else 'checks'
                restored = dest / kernels.get(name, f'{folder}/{Path(name).name}')
                self.assertEqual(hashlib.sha256(restored.read_bytes()).hexdigest(), digest, name)

            # Two linear.py files have distinct historical imports. The CUDA loader
            # opens its compiled source by name relative to the Python module.
            for current, original in (
                ('w4a4/linear.py', 'navigation_w4a4_fast_20261206.py'),
                ('w4a4/int4_mma.cu', 'navigation_w4a4_mma_20261206.cu'),
                ('w4a8/decode_dp4a.py', 'navigation_w4a8_decode_dp4a_20261204.py'),
                ('w8a8/linear.py', 'navigation_w8a8_kernels_20261207.py'),
                ('experimental/w4a16/cublaslt_plan.cpp', 'w4a16_cublaslt_plan_20261205.cpp'),
            ):
                self.assertEqual((dest / 'checks' / original).read_bytes(),
                                 (ROOT / 'src/kernels' / current).read_bytes())
            self.assertFalse((dest / 'checks/linear.py').exists())

            # Both frozen launchers resolve the application below this exact directory.
            demo = dest / 'Qwen3VL-main/Qwen3VL-main'
            for name in ('app/main.py', 'app/vln_webui.py', 'pyproject.toml', 'LICENSE'):
                self.assertEqual((demo / name).read_bytes(), (ROOT / 'demo' / name).read_bytes())
            self.assertEqual((demo / 'README.md').read_bytes(), (ROOT / 'demo/README.original.md').read_bytes())
            self.assertFalse((dest / 'demo').exists())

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

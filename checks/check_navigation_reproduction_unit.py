"""Keep the published stdlib test command working in the reorganized checkout."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'scripts'))
    runpy.run_path(str(root / 'tests' / Path(__file__).name), run_name='__main__')

"""Recreate the measured paths in a NEW directory using only tracked inputs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'setup/reproduction/layout.sha256'


def layout(root=ROOT):
    """Resolve a frozen file by its historical path, including old checks/ imports."""
    files, hashes = {}, {}
    for line in (root / MANIFEST).read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or path.as_posix() != name:
            raise ValueError(f'Invalid source path: {name}')
        prefix = 'setup' if path.parts[0] == 'configs' else 'checks'
        old = f'{prefix}/{path.name}'
        if old in files:
            raise ValueError(f'Ambiguous replay path: {old}')
        files[old] = name
        hashes[old] = digest
    return files, hashes


def tracked_files():
    result = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT)
    return set(result.decode('utf-8').rstrip('\0').split('\0'))


def prepare(destination):
    files, hashes = layout()
    tracked = tracked_files()
    for old, name in files.items():
        source = ROOT / name
        if name not in tracked or hashlib.sha256(source.read_bytes()).hexdigest() != hashes[old]:
            raise ValueError(f'Untracked or changed source: {name}')
    # Preserve the original launch scripts, rosters, public reports and model metadata.
    # Do not pick up local logs, new experiments, credentials or virtual environments.
    for name in sorted(tracked - set(files.values())):
        if name.startswith(('setup/', 'reports/', 'datasets/', 'data/baseline/', 'Qwen3VL-main/')) or (
            name.startswith('scripts/') and name.endswith(('.sh', '.ps1'))
        ):
            if name != MANIFEST and (not name.endswith('/README.md') or name.startswith('Qwen3VL-main/')):
                files[name] = name
    destination = destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError('Choose a new directory outside the checkout')
    destination.mkdir(exist_ok=False)
    for old, name in files.items():
        target = destination / old
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    print(f'Prepared {len(files)} files in {destination}. No models or jobs started.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    prepare(parser.parse_args().destination)

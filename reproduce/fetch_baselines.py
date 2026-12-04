"""Check out upstream baseline code at the revisions pinned for this package."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def git(directory, *args, stdin=None):
    return subprocess.run(
        ['git', '-C', str(directory), *args], input=stdin, check=True,
        stdout=subprocess.PIPE, text=True, timeout=180,
    ).stdout.strip()


def fetch(destination, source):
    commit = source['commit']
    if destination.exists():
        if (destination / '.git').exists() and git(destination, 'rev-parse', 'HEAD') == commit:
            if not git(destination, 'status', '--porcelain', '--untracked-files=no'):
                print(f'{destination.name} is already at {commit}')
                return
        raise FileExistsError(f'{destination} differs from the pinned checkout. Move it aside before retrying.')

    with TemporaryDirectory(prefix='checkout-', dir=destination.parent) as directory:
        checkout = Path(directory) / destination.name
        checkout.mkdir()
        git(checkout, 'init', '--quiet')
        git(checkout, 'remote', 'add', 'origin', source['repository'])
        git(checkout, 'sparse-checkout', 'set', '--no-cone', '--stdin',
            stdin='\n'.join(source['checkout']) + '\n')
        git(checkout, 'fetch', '--quiet', '--depth=1', '--filter=blob:none', 'origin', commit)
        git(checkout, 'checkout', '--quiet', '--detach', 'FETCH_HEAD')
        if git(checkout, 'rev-parse', 'HEAD') != commit:
            raise RuntimeError(f'Unexpected revision for {destination.name}')
        checkout.rename(destination)
    print(f'{destination.name} checked out at {commit}')


def main():
    root = Path(__file__).resolve().parent
    sources = json.loads((root / 'configs/sources.json').read_text(encoding='utf-8'))
    vendor = root / 'vendor'
    vendor.mkdir(exist_ok=True)
    for name, source in sources.items():
        fetch(vendor / name, source)


if __name__ == '__main__':
    main()

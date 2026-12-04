"""Record validation-selected checkpoints before held-out evaluation."""

import argparse
import datetime
import json
from pathlib import Path

from runtime import ROOT, digest, planned_runs, read, source_hashes


def freeze(jobs, root, ids='enabled', seeds=None):
    lock = root / 'evaluation_freeze.json'
    if lock.exists():
        raise FileExistsError(f'{lock} already exists. Use a separate output directory for a new scope.')

    checkpoints = {}
    for job, seed in planned_runs(jobs, ids, seeds):
        ident = job['parent'] if job['group'] == 'mask' else job['id']
        key = f'{ident}/seed_{seed}'
        if key in checkpoints:
            continue
        folder = root / key
        selection = read(folder / 'selection.json')
        sha = digest(folder / 'best_model.pth')
        if selection['selection_split'] != 'validation' or sha != selection['checkpoint_sha256']:
            raise ValueError(f'Checkpoint does not match validation selection for {key}')
        checkpoints[key] = sha

    record = {
        'created': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'sources': source_hashes(),
        'protocol': read(ROOT / 'configs/protocol.json'),
        'experiments': jobs,
        'checkpoints': checkpoints,
    }
    text = json.dumps(record, indent=2, allow_nan=False) + '\n'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(text)
    print(f'Frozen validation-selected checkpoints: {len(checkpoints)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze'])
    parser.add_argument('--server', default='configs/server.json')
    parser.add_argument('--ids', default='enabled')
    parser.add_argument('--seeds', help='Comma-separated subset of configured seeds')
    args = parser.parse_args()
    jobs = read(ROOT / 'configs/experiments.json')
    freeze(jobs, Path(read(args.server)['output_root']), args.ids, args.seeds)


if __name__ == '__main__':
    main()

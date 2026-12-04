"""Verify an input file and export its split and normalization metadata."""

import argparse
import json
from pathlib import Path

from runtime import ROOT, digest, prepare, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True, help='Forecast setting from configs/experiments.json')
    parser.add_argument('--server', default='configs/server.json')
    parser.add_argument('--report', type=Path)
    options = parser.parse_args()
    jobs = {job['id']: job for job in read(ROOT / 'configs/experiments.json')}
    if options.id not in jobs:
        parser.error(f'Unknown forecast setting {options.id}')
    job = jobs[options.id]
    args, _, _, (train, validation, test, scaler) = prepare(job, read(options.server))
    checksum = digest(args.data_path)
    expected = read(ROOT / 'configs/data_manifest.json')[job['dataset']]['sha256']
    if checksum != expected:
        raise ValueError(f'{job["dataset"]} does not match the SHA-256 in the data manifest')
    report = {
        'id': job['id'],
        'dataset': job['dataset'],
        'data_sha256': checksum,
        'history': job['history'],
        'horizon': job['horizon'],
        'nodes': args.num_nodes,
        'split_boundaries': args.split_boundaries,
        'window_counts': dict(train=len(train.dataset), validation=len(validation.dataset), test=len(test.dataset)),
        'normalization': dict(mean=float(scaler.mean), std=float(scaler.std)),
        'steps_per_day': args.steps_per_day,
        'time_origin': args.time_origin,
        'timestamp_metadata': getattr(args, 'timestamp_metadata', None),
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    if options.report:
        with options.report.open('x', encoding='utf-8') as handle:
            handle.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

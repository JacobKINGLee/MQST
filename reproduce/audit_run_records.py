"""Compare the repeated forecasting manifest with original per-run records."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def key(job, seed):
    return job['dataset'], job['history'], job['horizon'], job['model'], job['variant'], seed


def audit(root):
    configs = ROOT / 'configs'
    jobs = read(configs / 'experiments.json')
    protocol = read(configs / 'protocol.json')
    data = read(configs / 'data_manifest.json')
    datasets = read(configs / 'datasets.json')
    expected = {
        key(job, seed): (job, seed)
        for job in jobs if job['enabled'] and job['group'] in ('main', 'competitor', 'baseline')
        for seed in job['seeds']
    }
    found = {}
    for path in sorted(root.rglob('config.json')):
        record = read(path)
        if not isinstance(record, dict) or 'job' not in record or 'seed' not in record:
            continue
        job = record['job']
        if not isinstance(job, dict) or not {'dataset', 'history', 'horizon', 'model', 'variant'} <= job.keys():
            continue
        identity = key(record['job'], record['seed'])
        if identity in expected:
            found.setdefault(identity, []).append((path, record))

    rows = []
    for identity, (job, seed) in expected.items():
        row = dict(id=job['id'], seed=seed, model=job['model'], dataset=job['dataset'])
        records = found.get(identity, [])
        if len(records) != 1:
            row.update(status='missing' if not records else 'ambiguous', records=len(records))
            rows.append(row)
            continue
        path, record = records[0]
        section = {'MQST-Net': 'mqst', 'STIDGCN': 'stidgcn'}.get(job['model'], 'baseline')
        settings = dict(protocol[section], **job.get('overrides', {}))
        effective = record.get('config', {})
        mismatches = [name for name, value in settings.items() if effective.get(name) != value]
        mismatches.extend(f'unlisted_setting:{name}' for name in sorted(effective.keys() - settings.keys()))
        if record.get('data_sha256') != data[job['dataset']]['sha256']:
            mismatches.append('data_sha256')
        ds = datasets[job['dataset']]
        norm = record.get('normalization', {})
        mode = 'per_variable' if ds['column_wise'] else 'global'
        if norm.get('mode') != mode:
            mismatches.append('normalization.mode')
        for field in ('mean', 'std'):
            values = norm.get(field)
            if ds['column_wise']:
                valid = isinstance(values, list) and len(values) == ds['nodes']
            else:
                valid = isinstance(values, (float, int))
            if not valid:
                mismatches.append('normalization.' + field)
        if not record.get('sources'):
            mismatches.append('source_hashes_missing')
        selection = path.with_name('selection.json')
        if not selection.is_file() or read(selection).get('selection_split') != 'validation':
            mismatches.append('validation_selection_missing')
        row.update(status='needs_review' if mismatches else 'settings_match', differences=mismatches)
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if not args.run_root.is_dir():
        parser.error('run_root must be an existing directory containing per-run records')
    rows = audit(args.run_root)
    counts = {name: sum(row['status'] == name for row in rows) for name in
              ('settings_match', 'needs_review', 'missing', 'ambiguous')}
    if args.report:
        with args.report.open('x', encoding='utf-8') as out:
            json.dump(dict(counts=counts, runs=rows), out, indent=2)
            out.write('\n')
    print(json.dumps(counts, indent=2))
    raise SystemExit(0 if counts['settings_match'] == len(rows) else 1)


if __name__ == '__main__':
    main()

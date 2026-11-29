"""Summarize recovery JSON files. Missing runs are reported and not filled with zeros."""
import csv
import json
from pathlib import Path
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
RAW = EXPERIMENT_ROOT / 'reports' / 'formal_test_v1' / 'raw'
OUT = EXPERIMENT_ROOT / 'reports' / 'formal_test_v1'


def main() -> None:
    result_rows, time_rows = [], []
    missing = []
    for directory in sorted(path for path in RAW.iterdir() if path.is_dir()):
        for n in (32, 64, 128):
            path = directory / f'recovery_n{n}.json'
            if not path.exists():
                missing.append(f'{directory.name} n={n}')
                continue
            payload = json.loads(path.read_text())
            for block in payload['results']:
                for point in block['curve']:
                    result_rows.append(dict(run=directory.name, n=n, start=block['start'], condition=block['condition'],
                                            operation=block['operation'], static_off=block['static_off'], **point))
                head = block['curve'][0]
                time_rows.append(dict(run=directory.name, n=n, start=block['start'], condition=block['condition'],
                                      operation=block['operation'], static_off=block['static_off'], eligible=head['eligible'],
                                      censored=head.get('censored'), sustained=head.get('sustained'), relapsed=head.get('relapsed'),
                                      **{key: head.get(key) for key in head if key.startswith('first_')}))
    if result_rows:
        with (OUT / 'RECOVERY_RESULTS.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
            writer.writeheader()
            writer.writerows(result_rows)
        with (OUT / 'RECOVERY_TIMES.csv').open('w', newline='') as handle:
            fields = list(time_rows[0])
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(time_rows)
    print(f'rows={len(result_rows)} missing={len(missing)}')
    for name in missing:
        print('missing', name)


if __name__ == '__main__':
    main()

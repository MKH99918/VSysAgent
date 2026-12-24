"""Validate input files and launch one paper configuration at a time."""
from pathlib import Path
import argparse
import json
import os
import sys
import hashlib
import subprocess

root = Path(__file__).resolve().parent
manifest = json.loads((root/'data/manifest.json').read_text(encoding='utf8'))
runs = {r['id']:r for r in manifest['runs']}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('run', nargs='?', choices=list(runs))
parser.add_argument('--execute', action='store_true', help='Call a model and run generated code')
parser.add_argument('--check', action='store_true', help='Validate all three benchmark files')
args = parser.parse_args()


def validate(dataset):
    details = manifest['inputs'][dataset]
    p = root/details['path']
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != details['sha256']:
        sys.exit(f'Missing or different benchmark: {p}. See DATA.md for the exact input.')
    print(dataset, 'OK')


if args.check:
    for dataset in manifest['inputs']:
        validate(dataset)
elif not args.run:
    for k, r in runs.items():
        print(k, r['model'], 'IST archive table', {2:3, 3:4, 4:5, 5:7}[r['table']])
else:
    r = runs[args.run]
    cmd = [sys.executable,'-X','utf8',*r['args']]
    print(' '.join(cmd), flush=True)
    if args.execute:
        validate(r['dataset'])
        local = args.run.startswith('local-')
        if not local and not all(os.getenv(v) for v in ['VSYS_API_KEY','VSYS_BASE_URL']):
            sys.exit('Set VSYS_BASE_URL and VSYS_API_KEY for the selected cloud provider.')
        dest = root/'runs'/('local' if local else r['dataset'])/Path(r['source']).name.replace('_scored.csv','.csv')
        if dest.exists():
            sys.exit(f'Archive the previous run before repeating: {dest}')
        subprocess.run(cmd, cwd=root, check=True)


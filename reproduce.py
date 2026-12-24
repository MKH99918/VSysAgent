"""Recompute archived results for legacy Tables 3, 4, 5 and 7 from paired outcomes. No network or third-party modules."""
import csv
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root/'data/manifest.json').read_text(encoding='utf8'))
runs = {r['id']: r for r in manifest['runs']}
out = root/'reports'
out.mkdir(exist_ok=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def save(name, rows):
    with (out/name).open('w', newline='', encoding='utf8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerows(rows)


def exact(a, b):
    n = a+b
    return min(1, 2*sum(math.comb(n, i) for i in range(min(a, b)+1))/2**n)


def pct(x):
    return f'{100*x:.2f}'


def main():
    groups = {k: {} for k in runs}
    dev = {}
    with (root/'data/outcomes.csv').open(encoding='utf8', newline='') as f:
        for x in csv.DictReader(f):
            k, t = x['run'], x['task_id']
            check(t and t not in groups[k] and x['passed'] in ('0','1'), (k,t))
            groups[k][t] = int(x['passed'])
            held = k.startswith('local-classevaltdd-')
            check(x['public_passed'] in (('0','1') if held else ('',)), k)
            if held:
                dev[k] = dev.get(k, 0) + int(x['public_passed'])
    check(len(groups) == 30 and sum(map(len, groups.values())) == 4600, 'Incomplete release')
    for k, r in runs.items():
        ds = r['dataset']
        check(len(groups[k]) == (300 if ds == 'classevalpro' else 100), k)
        check(groups[k].keys() == groups['api-'+ds+'-adaptive'].keys(), k)
    pairs = [['full','comparator','both','full_only','comparator_only','neither','exact_two_sided_p']]
    def contrast(full, other):
        a, b = groups[full], groups[other]
        both = sum(a[t]*b[t] for t in a)
        i, j = sum(a.values())-both, sum(b.values())-both
        pairs.append([full,other,both,i,j,len(a)-both-i-j,exact(i,j)])
    header = ['model','dataset','N','direct','adaptive','direct_pct','adaptive_pct','gain_pp']
    results = {2:[header],4:[header]}
    for tag in ('api','qwen38','kimi25','local'):
        table = 4 if tag == 'local' else 2
        base, full = [], []
        for ds in manifest['inputs']:
            prefix = tag+'-'+ds+'-'
            k, j = prefix+'adaptive', prefix+'no_sysml'
            contrast(k, j)
            model = runs[k]['model']
            n = len(groups[k])
            x, y = sum(groups[j].values()), sum(groups[k].values())
            base.append(x/n)
            full.append(y/n)
            results[table].append([model,ds,n,x,y,pct(x/n),pct(y/n),pct((y-x)/n)])
        a, b = sum(base)/3, sum(full)/3
        results[table].append([model,'macro','','','',pct(a),pct(b),pct(b-a)])
        print(model, pct(a), '->', pct(b), 'gain', pct(b-a), 'pp')
    for table, modes in [(3,['no_sysml','cot','selfplan','reflexion','adaptive']),
                         (5,['adaptive','no_feedback','single_agent','no_diagram'])]:
        prefix = 'qwen38-classeval-'
        key = prefix+'adaptive'
        rows = [['mode','N','passed','pass_pct','delta_vs_full_pp']]
        for mode in modes:
            k = prefix+mode
            if mode not in ('adaptive','no_sysml'):
                contrast(key,k)
            y = sum(groups[k].values())
            rows.append([mode,100,y,pct(y/100),y-sum(groups[key].values())])
        results[table] = rows
    for number, rows in results.items():
        save(f'table{number}.csv', rows)
    save('paired.csv', pairs)
    save('local_tdd.csv', [['run','public_passed','private_passed']]+
         [[k,v,sum(groups[k].values())] for k,v in dev.items()])


if __name__ == '__main__':
    main()


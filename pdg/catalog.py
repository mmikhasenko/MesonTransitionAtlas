"""Inventory of PDG 2026 two-body decays by emission of π, K, η or η′, the class
PseudoscalarEmission describes, from the parents in inputs/experiment_points.csv
(hidden charm and bottom excluded: their π/η transitions are OZI-suppressed).

Charge channels of one decay are merged (ρ → π⁺π⁰, π⁺π⁻, ππ are one decay).
Each decay is labelled by what the PDG gives (a width, a ratio only, seen,
limit, ...) and by whether the model computes it. Writes strong_decays.csv.

    python3 -I pdg/catalog.py        (after pdg_modes.py, jobs.py, amplitudes.jl, assemble.py)
"""
import csv, json, os, re, collections, statistics, math
HERE = os.path.dirname(os.path.abspath(__file__))

def base(n):
    """Daughter name without its charge: K0S, Kbar, K+- -> K; D^*(2010)+, D^*(2007)0 -> D^*."""
    n = re.sub(r"\((2007|2010)\)", "", n)
    n = re.sub(r"(\+-|-\+|[+\-]|0S|0L|0bar|bar|0)$", "", n)
    n = re.sub(r"\^\(\)$|\(\)$", "", n)
    return {'Kbar': 'K', 'D^*': 'D^*', 'B^*': 'B^*'}.get(n, n)
def key(parent, d1, d2):
    return (parent, tuple(sorted((base(d1), base(d2)))))

cat = list(csv.DictReader(open(os.path.join(HERE, 'strong_catalog.csv'))))
jobs = json.load(open(os.path.join(HERE, 'jobs.json')))
comp = {r['id']: r for r in csv.DictReader(open(os.path.join(HERE, 'comparison.csv')))}

RANK = ['value', 'value (~100%)', 'ratio only', 'possibly seen', 'seen', 'limit', 'not seen', 'no entry']
dec = {}
for r in cat:
    k = key(r['parent'], r['d1'], r['d2'])
    pdg = r['pdg'] if r['pdg'] in RANK else ('value (~100%)' if r['pdg'] == 'text: (100)' else 'no entry')
    if pdg.startswith('value') and r['width_known'] == '0': pdg = 'ratio only'
    d = dec.setdefault(k, dict(parent=r['parent'], level=r['level'], panel=r['panel'], decay=f"{r['parent']} → {k[1][0]} {k[1][1]}",
                               pdg='no entry', width=None, width_err=None, n_ratios=0, model=None, status=''))
    if RANK.index(pdg) < RANK.index(d['pdg']): d['pdg'] = pdg
# measured widths and ratios from the job list, and the model's verdict
for j in jobs:
    if j['cls'] == 'strong' and j['quantity'] == 'width':
        k = key(j['parent_name'], j['daughters'][0]['name'], j['daughters'][1]['name'])
        d = dec.get(k)
        if d is None: continue
        c = comp[j['id']]
        if d['width'] is None or j['data'] > d['width']:
            d.update(width=j['data'], width_err=j['data_err'],
                     model=float(c['model']) if c['model'] not in ('', 'nan') else None, status=c['status'])
    if j['cls'] == 'strong/strong':
        c = comp[j['id']]
        for side in ('num', 'den'):
            ds = j[side]['daughters']
            k = key(j['parent_name'], ds[0]['name'], ds[1]['name'])
            if k in dec:
                dec[k]['n_ratios'] += 1
                if dec[k]['pdg'] in ('seen', 'possibly seen', 'no entry', 'limit', 'not seen'): dec[k]['pdg'] = 'ratio only'
                if not dec[k]['status']: dec[k]['status'] = c['status']
rows = sorted(dec.values(), key=lambda d: (d['panel'], d['parent'], d['decay']))
with open(os.path.join(HERE, 'strong_decays.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def verdict(d):
    s = d['status']
    if s == 'ok': return 'computed'
    if s.startswith('forbidden') or 'forbidden by flavor' in s: return 'model forbids'
    if 'below threshold' in s: return 'below threshold'
    if 'closed at model masses' in s: return 'closed at model masses'
    if 'not in the solved set' in s or 'parent level' in s: return 'level not solved'
    if 'no sp parent' in s or 'helicity' in s or 'projection' in s: return 'not implemented'
    return 'not attempted' if not s else 'other'
print(f"distinct two-body strong-emission decays: {len(rows)}  (from {len(cat)} PDG entries)")
c = collections.Counter(d['pdg'] for d in rows)
print("PDG status:", ", ".join(f"{k} {c[k]}" for k in RANK if c[k]))
for grp, sel in (('width measured', lambda d: d['width'] is not None), ('ratio only', lambda d: d['width'] is None and d['pdg'] == 'ratio only')):
    s = [d for d in rows if sel(d)]
    print(f"{grp:15s} {len(s):3d}: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(verdict(d) for d in s).most_common()))
rel = sorted(d['width_err'] / d['width'] for d in rows if d['width'])
q = lambda p: rel[min(len(rel) - 1, int(p * len(rel)))]
print(f"relative error of measured widths: median {statistics.median(rel):.2f}, "
      f"quartiles {q(0.25):.2f}–{q(0.75):.2f}, < 10%: {sum(r < 0.1 for r in rel)}, > 50%: {sum(r > 0.5 for r in rel)}")

"""Strong-emission widths and ratios, sector by sector, at the couplings fitted
on the light isovector sector alone (GI's choice of sector), PDG-mass
kinematics. Reads comparison_isovector.csv (assemble.py "light isovector only"
comparison_isovector.csv). Prints one block per parent sector.

    python3 -I pdg/predict.py
"""
import csv, json, math, os, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
jobs = {j['id']: j for j in json.load(open(os.path.join(HERE, 'jobs.json')))}
rows = [r for r in csv.DictReader(open(os.path.join(HERE, 'comparison_isovector.csv'))) if r['cls'] in ('strong', 'strong/strong')]
NAMES = {'ud': 'light isovector (fit)', 'iso': 'light isoscalar', 'K': 'strange', 'D': 'charm', 'Ds': 'charm-strange',
         'B': 'bottom', 'Bs': 'bottom-strange'}
def sector(r):
    j = jobs[r['id']]
    return (j['parent'] if 'parent' in j else j['num']['parent'])['sector']
seen = set()
for sec in NAMES:
    sel = [r for r in rows if sector(r) == sec]
    if not sel: continue
    ok = [r for r in sel if r['status'] == 'ok']
    lr = [math.log10(float(r['data_over_model'])) for r in ok]
    print(f"\n== {NAMES[sec]}: {len(ok)} compared of {len(sel)}; "
          + (f"F = {10**statistics.median(abs(x) for x in lr):.2f}, geometric-mean data/model = {10**statistics.mean(lr):.2f}, "
             f"within ×2: {sum(abs(x) < math.log10(2) for x in lr)}/{len(lr)}" if lr else ""))
    for r in sorted(sel, key=lambda r: (r['status'] != 'ok', r['parent'], r['desc'])):
        if r['status'] != 'ok':
            print(f"   {r['desc'][:58]:58s} {'':>24s} not compared: {r['status'][:50]}"); continue
        d, e, m = float(r['data']), float(r['data_err']), float(r['model'])
        q = 'MeV' if r['quantity'] == 'width' else ''
        print(f"   {r['desc'][:58]:58s} {d:9.4g} ± {e:<8.2g} model {m:9.4g} {q:3s}  data/model {d/m:7.3g}")

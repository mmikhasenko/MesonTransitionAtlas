"""Join jobs.json with the computed widths: data/model per decay or ratio, and
median factors per class. Strong widths use the couplings of one fit set of
couplings.csv (couplings.py). gi_row (decays GI compared with data) is a
diagnostic column. Writes comparison.csv and prints the summary.

    python3 -I pdg/assemble.py ["fit set name" [output.csv]]
"""
import json, csv, math, os, statistics, collections, sys
NOMINAL_FIT = 'global: all strong widths + ratios + b1 D/S'   # couplings_global.csv
HERE = os.path.dirname(os.path.abspath(__file__))
jobs = json.load(open(os.path.join(HERE, 'jobs.json')))
fits = {r['fit_set']: r for f in ('couplings.csv', 'couplings_global.csv') for r in csv.DictReader(open(os.path.join(HERE, f)))}
FIT = sys.argv[1] if len(sys.argv) > 1 else NOMINAL_FIT
G, H = float(fits[FIT]['g']), float(fits[FIT]['h'])
print(f"strong couplings from fit set '{FIT}': g = {G:.4f}, h = {H:.4f} GeV⁻¹")
strong = collections.defaultdict(float)
for r in csv.DictReader(open(os.path.join(HERE, 'strong_basis.tsv')), delimiter='\t'):
    a = complex(float(r['re_a']), float(r['im_a'])); c = complex(float(r['re_c']), float(r['im_c']))
    strong[r['id']] += float(r['weight']) * abs(G * a + H * c) ** 2
res = {}
for line in open(os.path.join(HERE, 'widths.tsv')):
    i, w, st = line.rstrip('\n').split('\t')
    w = float(w)
    if st.startswith('ok') and math.isnan(w): w = strong.get(i, 0.0)   # strong: from the basis (0 if exact zero)
    res[i] = (w, st)
HEAVY = {'cc', 'bb'}
def width(jid):
    return res.get(jid, (math.nan, 'not run'))
def group(j):
    """Class label; radiative decays of c c̄ / b b̄ to light hadrons need a flavor admixture."""
    c = j['cls']
    if j['quantity'] == 'width' and c == 'radiative' and j['parent']['sector'] in HEAVY and \
            j['daughters'][0]['sector'] not in HEAVY:
        return 'radiative via flavor admixture'
    return c
rows = []
for j in jobs:
    if j['quantity'] == 'width':
        m, st = width(j['id'])
    else:
        (a, sa), (b, sb) = width(j['id'] + 'n'), width(j['id'] + 'd')
        m = a / b if b and not math.isnan(a) and not math.isnan(b) else math.nan
        st = sa if not sa.startswith('ok') else sb
    ok = st.startswith('ok') and not math.isnan(m) and m > 1e-20 * max(1, j['data'])
    status = 'ok' if ok else ('forbidden (model zero)' if st.startswith('ok') else st)
    r = j['data'] / m if ok else math.nan
    rows.append(dict(id=j['id'], quantity=j['quantity'], cls=group(j), gi_row=j['gi_row'], parent=j['parent_name'],
                     desc=j['desc'], data=j['data'], data_err=j['data_err'], model=m if ok else math.nan,
                     data_over_model=r, err=j['data_err'] / m if ok else math.nan, status=status))
with open(os.path.join(HERE, sys.argv[2] if len(sys.argv) > 2 else 'comparison.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def F(rs):
    rs = [r for r in rs if r > 0 and not math.isnan(r)]
    return (10 ** statistics.median(abs(math.log10(r)) for r in rs), len(rs)) if rs else (math.nan, 0)
print(f"{'class':34s} {'quantity':8s} {'GI rows F (N)':>16s} {'new rows F (N)':>16s}")
for q in ('width', 'ratio'):
    for c in sorted({r['cls'] for r in rows if r['quantity'] == q}):
        sel = [r for r in rows if r['quantity'] == q and r['cls'] == c and r['status'] == 'ok']
        a, b = F([r['data_over_model'] for r in sel if r['gi_row']]), F([r['data_over_model'] for r in sel if not r['gi_row']])
        print(f"{c:34s} {q:8s} {a[0]:10.2f} ({a[1]:3d}) {b[0]:10.2f} ({b[1]:3d})")
print()
cnt = collections.Counter(r['status'].split(':')[0] for r in rows)
print('status:', dict(cnt))

"""Resolve PDG modes (pdg_modes.csv, pdg_ratios.csv) to solved atlas states.
Writes jobs.json, subjobs.tsv (read by amplitudes.jl) and unresolved.csv.

Each PDG product name becomes (sector, level key, charge realizations, PDG mass).
Parents use the level assignment in inputs/experiment_points.csv."""
import csv, json, re, os
HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, 'inputs', 'experiment_points.csv')
led = {r['name']: r for r in csv.DictReader(l for l in open(LEDGER) if not l.startswith('#')) if r['level'] and r['level'] != '1P'}
# Heavy-light 1+ states: the ledger orders them by mass, but the two solved states
# differ by 4-10 MeV, and in the solved model the lower one is the narrow
# (heavy-quark j = 3/2) state. For decays they are matched by that character:
# narrow D1(2420), Ds1(2536), B1(5721), Bs1(5830) -> lower level (key 1^1P_1);
# broad D1(2430), Ds1(2460) -> upper level (key 1^3P_1).
for n, k in (('D_1(2420)', '1^1P_1'), ('D_1(2430)', '1^3P_1'), ('D_s1(2536)', '1^1P_1'), ('D_s1(2460)', '1^3P_1'),
             ('B_1(5721)', '1^1P_1'), ('B_s1(5830)', '1^1P_1')):
    if n in led: led[n] = dict(led[n], level=k)
PANEL = {'light isovector': 'ud', 'light isoscalar': 'iso', 'kaons': 'K', 'D': 'D', 'Ds': 'Ds', 'B': 'B', 'Bs': 'Bs',
         'Bc': 'Bc', 'charmonium': 'cc', 'bottomonium': 'bb'}
REALS = {'ud': {'+': 1, '0': 0, '-': -1}, 'iso': {'0': 0}, 'K': {'+': 1, '0': 0, '-': -1, '0bar': 0},
         'D': {'0': 0, '+': 1}, 'Ds': {'+': 1}, 'B': {'+': 1, '0': 0}, 'Bs': {'0': 0}, 'Bc': {'+': 1},
         'cc': {'0': 0}, 'bb': {'0': 0}}
# charge-specific PDG masses (MeV) where thresholds make them matter
MASS = {('ud', '1^1S_0', 1): 139.57039, ('ud', '1^1S_0', 0): 134.9768, ('ud', '1^1S_0', -1): 139.57039,
        ('K', '1^1S_0', 1): 493.677, ('K', '1^1S_0', 0): 497.611, ('K', '1^1S_0', -1): 493.677,
        ('D', '1^1S_0', 0): 1864.84, ('D', '1^1S_0', 1): 1869.66, ('D', '1^3S_1', 0): 2006.85, ('D', '1^3S_1', 1): 2010.26,
        ('B', '1^1S_0', 1): 5279.41, ('B', '1^1S_0', 0): 5279.72, ('B', '1^3S_1', 1): 5324.75, ('B', '1^3S_1', 0): 5324.75,
        ('Ds', '1^3S_1', 1): 2112.2, ('Bs', '1^3S_1', 0): 5415.4}
ALIAS = {  # PDG product base name -> ledger name
    'pi': 'pi', 'K': 'K', 'Kbar': 'K', 'K0S': 'K', 'K0L': 'K', 'eta': 'eta', "eta'(958)": "eta'(958)", "eta^'(958)": "eta'(958)", "eta^'": "eta'(958)", "eta'": "eta'(958)",
    'rho': 'rho(770)', 'rho(770)': 'rho(770)', 'omega': 'omega(782)', 'omega(782)': 'omega(782)', 'phi': 'phi(1020)', 'phi(1020)': 'phi(1020)',
    'K*(892)': 'K^*(892)', 'K^*(892)': 'K^*(892)', 'D': 'D', 'D*': 'D^*', 'D^*': 'D^*', 'D*(2007)': 'D^*', 'D*(2010)': 'D^*',
    'D^*(2007)': 'D^*', 'D^*(2010)': 'D^*', 'D_s': 'D_s', 'D_s*': 'D_s^*', 'D_s^*': 'D_s^*', 'B': 'B', 'B*': 'B^*', 'B^*': 'B^*',
    'J/psi': 'J/psi(1S)', 'sigma': 'f_0(500)', 'chi_c0': 'chi_c0(1P)', 'chi_c1': 'chi_c1(1P)', 'chi_c2': 'chi_c2(1P)',
    "f_2^'(1525)": "f_2'(1525)", "f_2'(1525)": "f_2'(1525)", 'D_s0^*(2317)': 'D_s0^*(2317)', 'D_s0*(2317)': 'D_s0^*(2317)',
}
def split_charge(n):
    n = n.replace('^()', '').replace('()', '')
    m = re.match(r"^(.*?)(\+-|-\+|\+|-|0bar|0)$", n)
    if m and m.group(1) and not m.group(1).endswith('_') and not re.search(r'\(\d*$', m.group(1)):
        base, ch = m.group(1), m.group(2)
        # names such as 'rho0', 'D0', 'K0', 'pi0' end in a charge; 'K0S' handled before
        return base, {'+': 1, '-': -1, '0': 0, '+-': 1, '-+': -1, '0bar': 0}[ch], ch
    return n, None, None
def resolve(name):
    """-> dict(sector, key, reals, mass_MeV, factor, base) or None."""
    factor = 1.0
    if name in ('K0S', 'K0L'):
        return dict(sector='K', key='1^1S_0', reals=['0', '0bar'], charge=0, mass=497.611, factor=0.5, name=name)
    if name == 'Kbar0':
        return dict(sector='K', key='1^1S_0', reals=['0bar'], charge=0, mass=497.611, factor=1, name=name)
    clean = name.replace('^()', '').replace('()', '')
    if clean in ALIAS or clean in led:
        base, q, raw = clean, None, None
    else:
        base, q, raw = split_charge(name)
    lname = ALIAS.get(base, base)
    if lname not in led:
        return None
    r = led[lname]; sec = PANEL[r['panel']]; key = r['level']
    if sec == 'iso': key += ':' + ('s' if r['flavor'] == 's' else 'q')
    reals = list(REALS[sec])
    if q is not None:
        reals = [x for x in reals if REALS[sec][x] == q]
        if sec == 'K' and q == 0 and base in ('K', 'Kbar'): reals = ['0bar'] if base == 'Kbar' else ['0']
    if base == 'Kbar' and q is None: reals = ['-', '0bar']
    if base == 'K' and q is None and sec == 'K' and key == '1^1S_0': reals = ['+', '0']
    mass = MASS.get((sec, r['level'], q if q is not None else REALS[sec][reals[0]]), float(r['mass']))
    return dict(sector=sec, key=key, reals=reals, charge=q, mass=mass, factor=factor, name=name)
def parent_rep(row, ds):
    r = led[row['parent']]; sec = PANEL[r['panel']]; key = r['level']
    if sec == 'iso': key += ':' + ('s' if r['flavor'] == 's' else 'q')
    charges = [d['charge'] for d in ds if d is not None]
    q = None
    if ds and all(d is not None and (d['charge'] is not None or d['name'] in ('K0S', 'K0L')) for d in ds if d['name'] != 'gamma'):
        q = sum((d['charge'] or 0) for d in ds if d['name'] != 'gamma')
    m = re.search(r"\)?(\+-|\+|0)\s*-->", row['desc'])
    if q is None and m: q = {'+': 1, '+-': 1, '0': 0}[m.group(1)]
    if not ds: q = 0                                  # two-photon: neutral member
    reals = [x for x in REALS[sec] if q is None or REALS[sec][x] == q]
    if not reals: return None
    mass = float(row.get('parent_mass_MeV') or 0) or float(r['mass'])
    if row['parent'] == 'D^*' and q == 1: mass = 2010.26
    return dict(sector=sec, key=key, real=reals[0], mass=mass)
GAMMA = dict(name='gamma')
def build(row, d1, d2, cls):
    ds = []
    for n in (d1, d2):
        if n == 'gamma': ds.append(dict(GAMMA, charge=0)); continue
        x = resolve(n)
        if x is None: return None, f'unmapped daughter {n}'
        ds.append(x)
    # phi -> K0L K0S is K0 K0bar
    if {d1, d2} == {'K0L', 'K0S'}:
        ds = [dict(ds[0], reals=['0'], factor=1.0, charge=0), dict(ds[1], reals=['0bar'], factor=1.0, charge=0)]
    p = parent_rep(row, [d for d in ds if d['name'] != 'gamma'])
    if p is None: return None, 'no parent realization'
    return dict(kind=cls, parent=p, daughters=[d for d in ds if d['name'] != 'gamma']), None
jobs, bad = [], []
for i, row in enumerate(csv.DictReader(open(os.path.join(HERE, 'pdg_modes.csv')))):
    j, err = build(row, row['d1'], row['d2'], row['cls'])
    if j is None: bad.append((row['desc'], err)); continue
    j.update(id=f"M{i}", desc=row['desc'], cls=row['cls'], gi_row=int(row['gi_row']), parent_name=row['parent'],
             data=float(row['gamma_MeV']), data_err=float(row['gamma_err_MeV']), quantity='width')
    jobs.append(j)
for i, row in enumerate(csv.DictReader(open(os.path.join(HERE, 'pdg_ratios.csv')))):
    row = dict(row, parent_mass_MeV='')
    a, ea = build(row, row['num_d1'], row['num_d2'], row['cls'].split('/')[0])
    b, eb = build(row, row['den_d1'], row['den_d2'], row['cls'].split('/')[1])
    if a is None or b is None: bad.append((row['desc'], ea or eb)); continue
    jobs.append(dict(id=f"R{i}", desc=row['desc'], cls=row['cls'], gi_row=int(row['gi_row']), parent_name=row['parent'],
                     data=float(row['ratio']), data_err=float(row['ratio_err']), quantity='ratio', num=a, den=b))
json.dump(jobs, open(os.path.join(HERE, 'jobs.json'), 'w'), indent=1)
with open(os.path.join(HERE, 'unresolved.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['desc', 'reason']); w.writerows(bad)
print(len(jobs), 'jobs;', len(bad), 'unresolved')
for d, e in bad: print('  ', d, '|', e)

# flat list of width evaluations for evaluate.jl
def sub_rows(jid, j):
    p = j['parent']; ds = j['daughters']
    row = [jid, j['kind'], p['sector'], p['real'], p['key'], f"{p['mass']/1000:.6f}", str(len(ds))]
    for d in ds + [None] * (2 - len(ds)):
        row += ([d['sector'], d['key'], ','.join(d['reals']), f"{d['mass']/1000:.6f}", str(d['factor'])] if d else ['-'] * 5)
    return row
with open(os.path.join(HERE, 'subjobs.tsv'), 'w') as f:
    for j in jobs:
        if j['quantity'] == 'width':
            f.write('\t'.join(sub_rows(j['id'], j)) + '\n')
        else:
            f.write('\t'.join(sub_rows(j['id'] + 'n', j['num'])) + '\n')
            f.write('\t'.join(sub_rows(j['id'] + 'd', j['den'])) + '\n')

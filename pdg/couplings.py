"""Fit the strong couplings (g, h) of PseudoscalarEmission on measured widths,
using the coupling-free amplitudes of amplitudes.jl (solved GI wavefunctions).

    python3 -I pdg/couplings.py [theory_floor]

Γ(g, h) = g² Σ w |a + t c|² with t = h/g. For fixed t the best ln g² is a
weighted mean, so the fit scans t on a fine grid and is exact in g.
χ² = Σ (ln Γ_model − ln Γ_data)² / (σ_data² + σ_th²), with σ_data the relative
error and σ_th (default 0.3) a model floor so that ρ → ππ does not dominate.

Each fit set is fitted and then scored on every family (median factor
F = 10^median|log10(data/model)|). Writes couplings.csv.
"""
import csv, json, math, os, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
jobs = {j['id']: j for j in json.load(open(os.path.join(HERE, 'jobs.json')))}
status = {}
for line in open(os.path.join(HERE, 'widths.tsv')):
    i, w, st = line.rstrip('\n').split('\t')
    status[i] = st
basis = collections.defaultdict(list)   # id -> [(weight, L, a, c)]
for r in csv.DictReader(open(os.path.join(HERE, 'strong_basis.tsv')), delimiter='\t'):
    a = complex(float(r['re_a']), float(r['im_a'])); c = complex(float(r['re_c']), float(r['im_c']))
    basis[r['id']].append((float(r['weight']), int(r['L']), a, c))
LIGHT = {'ud', 'iso'}

def f(i, t):
    """Γ/g² at h/g = t (array t)."""
    return sum(w * np.abs(a + t * c) ** 2 for w, L, a, c in basis[i])
def usable(i):
    """Computed, and not forbidden: decays with a numerically zero model width
    (OZI-forbidden φ → ωπ, of order e⁻⁸⁴) cannot enter a fit in ln Γ."""
    return status.get(i, '').startswith('ok') and i in basis and \
        float(np.max(f(i, np.array([-4.0, -1.0, 0.0, 1.0, 4.0])))) > 1e-12
def lmin(i):
    return min(L for w, L, a, c in basis[i])

# --- data points --------------------------------------------------------------
# width:  ln Γ = ln g² + ln f(t);  ratio: ln r = ln f_n(t) − ln f_d(t)
points = []
seen = set()
for j in sorted(jobs.values(), key=lambda j: -j['data']):
    if j['cls'] == 'strong' and j['quantity'] == 'width' and usable(j['id']):
        # one datum per parent and daughter levels (ρ → ππ is listed three times)
        k = (j['parent_name'], tuple(sorted((d['sector'], d['key']) for d in j['daughters'])))
        if k in seen: continue
        seen.add(k)
        sec = j['parent']['sector']
        fam = ('light' if sec in LIGHT else 'strange' if sec == 'K' else 'open heavy')
        if fam != 'open heavy': fam += ' L≤1' if lmin(j['id']) <= 1 else ' L≥2'
        points.append(dict(id=j['id'], desc=j['desc'], kind='width', fam=fam, sector=sec, data=j['data'], err=j['data_err']))
    if j['cls'] == 'strong/strong' and usable(j['id'] + 'n') and usable(j['id'] + 'd'):
        points.append(dict(id=j['id'], desc=j['desc'], kind='ratio', fam='ratio', sector=j['num']['parent']['sector'], data=j['data'], err=j['data_err']))
# b1 → ωπ D/S amplitude ratio, PDG 0.277 ± 0.027 (sign in the convention where
# GI's own fit is positive)
b1 = next(j['id'] for j in jobs.values() if j['desc'] == 'b_1(1235) --> omega pi')
points.append(dict(id=b1, desc='b1 → ωπ D/S', kind='D/S', fam='b1 D/S', sector='ud', data=0.277, err=0.027))

T = np.linspace(-4, 4, 16001)
def lnmodel(p, t):
    if p['kind'] == 'width': return np.log(f(p['id'], t))
    if p['kind'] == 'ratio': return np.log(f(p['id'] + 'n', t)) - np.log(f(p['id'] + 'd', t))
    S = sum(np.sqrt(w) * (a + t * c) for w, L, a, c in basis[p['id']] if L == 0)
    D = sum(np.sqrt(w) * (a + t * c) for w, L, a, c in basis[p['id']] if L == 2)
    return np.real(D / S)
def resid(p, t, lng2):
    if p['kind'] == 'D/S': return (lnmodel(p, t) - p['data']) / p['err']
    s = math.hypot(p['err'] / p['data'], FLOOR)
    return (lnmodel(p, t) + (lng2 if p['kind'] == 'width' else 0) - math.log(p['data'])) / s

def fit(sel):
    W = [p for p in sel if p['kind'] == 'width']
    best = None
    for t in (T,):
        if W:
            wt = np.array([1 / (p['err'] ** 2 / p['data'] ** 2 + FLOOR ** 2) for p in W])
            dev = np.array([math.log(p['data']) - lnmodel(p, t) for p in W])
            lng2 = (wt[:, None] * dev).sum(0) / wt.sum()
        else:
            lng2 = np.zeros_like(t)
        chi2 = sum(resid(p, t, lng2) ** 2 for p in sel)
        k = int(np.nanargmin(chi2))
        # 1σ interval in t: Δχ² = 1
        ok = T[chi2 <= chi2[k] + 1]
        best = (T[k], math.exp(lng2[k] / 2), chi2[k], ok.min(), ok.max())
    return best

def score(t, g):
    out = {}
    for fam in sorted({p['fam'] for p in points}):
        rs = []
        for p in points:
            if p['fam'] != fam: continue
            if p['kind'] == 'D/S':
                rs.append(p['data'] / lnmodel(p, t)); continue
            m = math.exp(lnmodel(p, t) + (2 * math.log(g) if p['kind'] == 'width' else 0))
            rs.append(p['data'] / m)
        rs = [abs(r) for r in rs if r and not math.isnan(r)]
        out[fam] = (10 ** float(np.median([abs(math.log10(r)) for r in rs])), len(rs))
    return out

rho = next(p for p in points if p['desc'].startswith('rho(770) --> pi'))
SETS = {
    'GI anchors: ρ→ππ, b1→ωπ, D/S': [rho, next(p for p in points if p['desc'] == 'b_1(1235) --> omega pi'),
                                     next(p for p in points if p['kind'] == 'D/S')],
    'light + strange widths': [p for p in points if p['kind'] == 'width' and p['fam'] != 'open heavy'],
    'light + strange + ratios + b1 D/S': [p for p in points if p['fam'] != 'open heavy'],
    'light widths': [p for p in points if p['fam'].startswith('light')],
    'strange widths': [p for p in points if p['fam'].startswith('strange')],
    'L≤1 widths (light, strange)': [p for p in points if p['fam'].endswith('L≤1')],
    'L≥2 widths (light, strange)': [p for p in points if p['fam'].endswith('L≥2')],
    'open-heavy widths': [p for p in points if p['fam'] == 'open heavy'],
    'all widths + ratios + b1 D/S': points,
}
fams = sorted({p['fam'] for p in points})
counts = collections.Counter(p['fam'] for p in points)
print(f"model floor σ_th = {FLOOR}; points per family: " + ", ".join(f"{k} {counts[k]}" for k in fams))
print(f"{'fit set':34s} {'N':>3s} {'g':>6s} {'h/g':>6s} {'h/g 1σ':>15s} {'χ²/N':>6s} | " + " ".join(f"{k[:11]:>11s}" for k in fams))
rows = []
for name, sel in SETS.items():
    t, g, chi2, lo, hi = fit(sel)
    sc = score(t, g)
    print(f"{name:34s} {len(sel):3d} {g:6.3f} {t:6.3f} [{lo:6.2f},{hi:6.2f}] {chi2/len(sel):6.2f} | " + " ".join(f"{sc[k][0]:11.2f}" for k in fams))
    rows.append(dict(fit_set=name, n=len(sel), g=g, h=g * t, h_over_g=t, h_over_g_lo=lo, h_over_g_hi=hi,
                     chi2_per_n=chi2 / len(sel), **{f'F[{k}]': sc[k][0] for k in fams}))
with open(os.path.join(HERE, 'couplings.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

# --- global fit: model spread set by χ²/ndf = 1 -------------------------------
# Two free parameters (g, h); every computed, non-forbidden measurement enters.
# The floor σ_th that makes χ²/(N − 2) = 1 is the model's intrinsic spread in
# ln Γ; the 1σ errors come from Δχ² = 1 in the (g, h/g) plane at that floor.
def global_fit(sel, label):
    global FLOOR
    lo, hi = 0.01, 5.0
    for _ in range(50):
        FLOOR = 0.5 * (lo + hi)
        t, g, chi2, _, _ = fit(sel)
        lo, hi = (FLOOR, hi) if chi2 / (len(sel) - 2) > 1 else (lo, FLOOR)
    t, g, chi2, _, _ = fit(sel)
    # 2D scan around the minimum in (h/g, ln g)
    tt = np.linspace(t - 0.6, t + 0.6, 601)
    lg = np.linspace(math.log(g) - 0.4, math.log(g) + 0.4, 401)
    W = [p for p in sel]
    base_ln = {id(p): lnmodel(p, tt) for p in W}
    chi = np.zeros((len(lg), len(tt)))
    for p in W:
        if p['kind'] == 'D/S':
            chi += ((base_ln[id(p)] - p['data']) / p['err'])[None, :] ** 2
            continue
        s = math.hypot(p['err'] / p['data'], FLOOR)
        off = 2 * lg[:, None] if p['kind'] == 'width' else 0
        chi += ((base_ln[id(p)][None, :] + off - math.log(p['data'])) / s) ** 2
    m = chi <= chi.min() + 1
    T2, G2 = np.meshgrid(tt, np.exp(lg))
    H2 = T2 * G2
    k = np.unravel_index(np.argmin(chi), chi.shape)
    gb, tb = math.exp(lg[k[0]]), tt[k[1]]
    print(f"\n{label}: N = {len(sel)}, free parameters 2, model spread σ_th = {FLOOR:.2f} "
          f"(factor {math.exp(FLOOR):.2f}), χ²/ndf = 1")
    print(f"  g   = {gb:.2f}  [{G2[m].min():.2f}, {G2[m].max():.2f}]")
    print(f"  h   = {gb*tb:.2f}  [{H2[m].min():.2f}, {H2[m].max():.2f}] GeV⁻¹")
    print(f"  h/g = {tb:.3f} [{T2[m].min():.3f}, {T2[m].max():.3f}]")
    sc = score(tb, gb)
    print("  F per family: " + ", ".join(f"{k} {sc[k][0]:.2f} ({sc[k][1]})" for k in fams))
    return dict(fit_set=label, n=len(sel), g=gb, h=gb * tb, h_over_g=tb, h_over_g_lo=T2[m].min(), h_over_g_hi=T2[m].max(),
                chi2_per_n=(len(sel) - 2) / len(sel), **{f'F[{k}]': sc[k][0] for k in fams}, floor=FLOOR,
                g_lo=G2[m].min(), g_hi=G2[m].max(), h_lo=H2[m].min(), h_hi=H2[m].max())

FLOOR0 = FLOOR
G_ALL = global_fit(points, 'global: all strong widths + ratios + b1 D/S')
G_NOHEAVY = global_fit([p for p in points if p['fam'] != 'open heavy'], 'global without open-flavor heavy')
# GI's choice of sector: light isovector only (all its widths, ratios and b1 D/S),
# with its own model spread; every other sector is then a prediction.
G_ISOV = global_fit([p for p in points if p.get('sector') == 'ud'], 'light isovector only')
FLOOR = FLOOR0
with open(os.path.join(HERE, 'couplings_global.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(G_ALL)); w.writeheader(); w.writerows([G_ALL, G_NOHEAVY, G_ISOV])

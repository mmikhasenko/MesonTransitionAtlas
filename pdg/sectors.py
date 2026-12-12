"""Per-sector breakdown of the strong-emission fit (PDG-mass kinematics):
measurements per parent sector, the (g, h) each sector prefers on its own, and
the deviations at the sector's own couplings and at the global ones.

    python3 -I pdg/sectors.py        (after couplings.py)

Every sector fit uses the global model spread σ_th (couplings_global.csv), so
the intervals (Δχ² = 1) and χ²/N are comparable across sectors and with the
global fit. Writes sectors.csv.
"""
import contextlib, csv, io, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ns = {'__file__': os.path.join(HERE, 'couplings.py')}
sys.argv = ['couplings.py']
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(open(ns['__file__']).read(), ns['__file__'], 'exec'), ns)
glob = next(csv.DictReader(open(os.path.join(HERE, 'couplings_global.csv'))))
ns['FLOOR'] = FLOOR = float(glob['floor'])
G0, T0 = float(glob['g']), float(glob['h_over_g'])
points, lnmodel = ns['points'], ns['lnmodel']

def resid(p, t, lng):
    """Residual at h/g = t and ln g = lng (arrays broadcast)."""
    if p['kind'] == 'D/S':
        return (lnmodel(p, t) - p['data']) / p['err'] + 0 * lng
    s = math.hypot(p['err'] / p['data'], FLOOR)
    off = 2 * lng if p['kind'] == 'width' else 0 * lng
    return (lnmodel(p, t) + off - math.log(p['data'])) / s
def ratio(p, t, g):
    """data/model (or data/model of D/S)."""
    if p['kind'] == 'D/S': return p['data'] / float(lnmodel(p, np.array([t]))[0])
    return p['data'] / math.exp(float(lnmodel(p, np.array([t]))[0]) + (2 * math.log(g) if p['kind'] == 'width' else 0))
def F(rs):
    rs = [abs(r) for r in rs if r]
    return 10 ** float(np.median([abs(math.log10(r)) for r in rs])) if rs else math.nan

tt = np.linspace(-4, 4, 1601)
lg = np.linspace(math.log(0.5), math.log(40), 600)
NAMES = {'ud': 'light isovector', 'iso': 'light isoscalar', 'K': 'strange', 'D': 'charm', 'Ds': 'charm-strange',
         'B': 'bottom', 'Bs': 'bottom-strange'}
rows = []
print(f"PDG-mass kinematics; model spread σ_th = {FLOOR:.2f} (global); global g = {G0:.2f}, h = {G0*T0:.2f}, h/g = {T0:.3f}\n")
print(f"{'sector':16s} {'widths':>6s} {'ratios':>6s} | {'g':>17s} {'h (GeV⁻¹)':>17s} {'h/g':>19s} {'χ²/N own':>8s} | "
      f"{'F own':>5s} {'F glob':>6s} {'χ²/N glob':>9s} | worst at global couplings")
for sec in ('ud', 'iso', 'K', 'D', 'Ds', 'B', 'Bs'):
    sel = [p for p in points if p['sector'] == sec]
    if not sel: continue
    nw = sum(p['kind'] == 'width' for p in sel); nr = len(sel) - nw
    chi = sum(resid(p, tt[None, :], lg[:, None]) ** 2 for p in sel)
    k = np.unravel_index(np.argmin(chi), chi.shape)
    gb, tb = math.exp(lg[k[0]]), tt[k[1]]
    m = chi <= chi.min() + 1
    T2, G2 = np.meshgrid(tt, np.exp(lg)); H2 = T2 * G2
    def iv(A, edge_lo, edge_hi):
        lo, hi = A[m].min(), A[m].max()
        return f"[{'≤' if lo <= edge_lo else ''}{lo:.2f}, {'≥' if hi >= edge_hi else ''}{hi:.2f}]"
    free_g = nw > 0
    chi_own = float(chi.min()) / len(sel)
    chi_glob = sum(float(resid(p, np.array([T0]), np.array([math.log(G0)]))[0]) ** 2 for p in sel) / len(sel)
    r_own = [ratio(p, tb, gb) for p in sel]; r_glob = [ratio(p, T0, G0) for p in sel]
    w = max(zip(r_glob, sel), key=lambda x: abs(math.log10(abs(x[0]))) if x[0] else 0)
    gs = f"{gb:5.2f} {iv(G2, 0.51, 39):11s}" if free_g else f"{'—':>5s} {'(ratios only)':11s}"
    hs = f"{gb*tb:5.2f} {iv(H2, -1e9, 1e9):11s}" if free_g else f"{'—':>5s} {'':11s}"
    print(f"{NAMES[sec]:16s} {nw:6d} {nr:6d} | {gs:>17s} {hs:>17s} {tb:6.2f} {iv(T2, -3.99, 3.99):12s} {chi_own:8.2f} | "
          f"{F(r_own):5.2f} {F(r_glob):6.2f} {chi_glob:9.2f} | {w[1]['desc'][:46]} ×{1/abs(w[0]) if abs(w[0]) < 1 else abs(w[0]):.1f} {'(model high)' if abs(w[0]) < 1 else '(model low)'}")
    rows.append(dict(sector=NAMES[sec], widths=nw, ratios=nr, g=gb if free_g else math.nan, g_lo=G2[m].min(), g_hi=G2[m].max(),
                     h=gb * tb if free_g else math.nan, h_lo=H2[m].min(), h_hi=H2[m].max(), h_over_g=tb, h_over_g_lo=T2[m].min(),
                     h_over_g_hi=T2[m].max(), chi2_per_n_own=chi_own, F_own=F(r_own), F_global=F(r_glob), chi2_per_n_global=chi_glob,
                     worst=w[1]['desc'], worst_data_over_model=w[0]))
with open(os.path.join(HERE, 'sectors.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

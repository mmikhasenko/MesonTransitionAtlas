"""Measured two-body PDG 2026 modes of the assigned qq̄ states that the GI operators
cover (strong emission of pi/K/eta/eta', radiative, two-photon). Writes pdg_modes.csv.

  python3 -I pdg/pdg_modes.py [/path/to/pdgall-2026.0.sqlite]
The database defaults to $PDG_SQLITE, then to the copy inside the Particle
Library app (see README.md for its checksum). Reads the level assignment in
inputs/experiment_points.csv and flags the PDG ids GI compared with data
(inputs/gi_compared_pdg_ids.txt, a diagnostic column only)."""
import sqlite3, sys, csv, re, glob, math, os
HERE = os.path.dirname(os.path.abspath(__file__))
APP_DB = '/Applications/Particle Library.app/Contents/Frameworks/App.framework/Versions/A/Resources/flutter_assets/assets/pdgall-2026.0.sqlite'
db = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PDG_SQLITE', APP_DB)
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
LEDGER = os.path.join(HERE, 'inputs', 'experiment_points.csv')
gi = {l.strip() for l in open(os.path.join(HERE, 'inputs', 'gi_compared_pdg_ids.txt')) if l.strip() and not l.startswith('#')}
par = [r for r in csv.DictReader(l for l in open(LEDGER) if not l.startswith('#')) if r['level'] and r['level'] != '1P']
HEAVY = {'charmonium', 'bottomonium', 'Bc'}
GROUND = ('light isovector', 'kaons', 'D', 'Ds', 'B', 'Bs', 'Bc')
LIGHTP = re.compile(r"^(pi|K|eta|eta\^?'?)")
def best(pid):
    rows = con.execute("select value, error_positive, error_negative, limit_type, in_summary_table, unit_text, value_type "
                       "from pdgdata where pdgid=? and edition='2026' order by in_summary_table desc", (pid,)).fetchall()
    for v, ep, en, lt, st, u, vt in rows:
        if lt or v is None: continue
        return v, ((ep or 0) + (en or 0)) / 2, u
    return None
def scale(u):
    return {'MeV': 1.0, 'keV': 1e-3, 'eV': 1e-6, 'GeV': 1e3}.get(u.strip(), None)
def subtree(pid):
    out, todo = [], [pid]
    while todo:
        x = todo.pop()
        for q, d, dt in con.execute("select pdgid, description, data_type from pdgid where parent_pdgid=?", (x,)):
            out.append((q, d, dt)); todo.append(q)
    return out
EXTRA = {'D^*': ['M062']}
# modes the PDG lists as "seen" that carry the width (b1: omega pi with D/S measured)
DOMINANT = {'b_1(1235)': 'M011.1'}
def approx_full(pid):
    r = con.execute("select display_value_text from pdgdata where pdgid=? and edition='2026'", (pid,)).fetchone()
    return bool(r) and r[0].replace(' ', '') in ('(~100)', '~100')   # D*(2010)+ next to the ledger's D*(2007)0
def products(desc):
    """'X --> a b' -> [a, b] for a two-body mode text, else None."""
    if '-->' not in desc: return None
    rhs = desc.split('-->', 1)[1].strip()
    if '-->' in rhs: return None
    parts = rhs.split()
    return parts if len(parts) == 2 else None
def classify(names, panel):
    if any(re.match(r'^(e|mu|tau)[+\-]|^nu|^[0-9]', n) for n in names): return None
    g = names.count('gamma')
    if g == 2: return 'two-photon'
    if g == 1: return 'radiative'
    if any(LIGHTP.match(n) for n in names) and panel not in HEAVY: return 'strong'
    return None
out = []
ratios = []
catalog = []   # every two-body strong-emission mode, whatever the PDG gives for it
PSEUDO = re.compile(r"^(pi|K|Kbar|eta)([+\-0]|\+-|-\+|0bar|0S|0L|bar)?$|^eta\^?'\(958\)$")
def measurement(pid):
    rows = con.execute("select value, limit_type, display_value_text from pdgdata where pdgid=? and edition='2026' "
                       "order by in_summary_table desc", (pid,)).fetchall()
    if not rows: return 'no entry'
    if any(v is not None and not lt for v, lt, t in rows): return 'value'
    if approx_full(pid): return 'value (~100%)'
    if any(lt for v, lt, t in rows): return 'limit'
    t = rows[0][2].strip().lower()
    return t if t in ('seen', 'possibly seen', 'not seen', 'dominant') else 'text: ' + rows[0][2].strip()
for p in par:
    pid = p['pdgid'].split(';')[0].strip()
    if not pid: continue
    if p['level'] == '1^1S_0' and p['panel'] in GROUND: continue        # weak decays
    width = None; mass = None
    nodes = subtree(pid)
    for x in EXTRA.get(p['name'], []):
        nodes += [(x, con.execute("select description from pdgid where pdgid=?", (x,)).fetchone()[0], 'PART')] + subtree(x)
    wsec = {q for q, desc, dt in nodes if dt == 'SEC' and 'WIDTH' in desc.upper()}
    parent_of = {q: con.execute("select parent_pdgid from pdgid where pdgid=?", (q,)).fetchone()[0] for q, _, _ in nodes}
    for q, desc, dt in nodes:
        # the width is a G node, labelled WIDTH or placed in the WIDTH section (labelled by mode, e.g. "2pi MODE")
        if dt == 'G' and width is None and '-->' not in desc and ('WIDTH' in desc.upper() or parent_of[q] in wsec):
            b = best(q)
            if b and scale(b[2]): width = (b[0] * scale(b[2]), b[1] * scale(b[2]))
        if dt == 'M' and mass is None and 'MASS' in desc.upper():
            b = best(q)
            if b and scale(b[2]): mass = b[0] * scale(b[2])
    for q, desc, dt in nodes:
        if dt != 'BR' or not desc.startswith('G(') or desc.count('/G(') != 1 or 'total' in desc: continue
        a, b = re.match(r"G\((.*)\)/G\((.*)\)$", desc).groups() if re.match(r"G\((.*)\)/G\((.*)\)$", desc) else (None, None)
        if a is None: continue
        na, nb = products(a), products(b)
        if not na or not nb: continue
        ca, cb = classify(na, p['panel']), classify(nb, p['panel'])
        if not ca or not cb: continue
        v = best(q)
        if v is None: continue
        ratios.append(dict(parent=p['name'], panel=p['panel'], level=p['level'], flavor=p['flavor'], node=q, desc=desc,
                           num_d1=na[0], num_d2=na[1], den_d1=nb[0], den_d2=nb[1], cls=ca + '/' + cb,
                           ratio=v[0], ratio_err=v[1], gi_row=int(q in gi)))
    for mode, desc, dt in nodes:
        if not dt.startswith('BF'): continue
        if desc.count('-->') > 1: continue
        prods = [(n, m) for n, o, m in con.execute("select name,is_outgoing,multiplier from pdgdecay where pdgid=?", (mode,)) if o]
        if len(prods) != 2 or any(m != 1 for _, m in prods): continue
        names = [n for n, _ in prods]
        if any(re.match(r'^(e|mu|tau)[+\-]|^nu|^[0-9]', n) for n in names): continue
        if p['panel'] not in HEAVY and 'gamma' not in names and any(PSEUDO.match(n) for n in names):
            catalog.append(dict(parent=p['name'], panel=p['panel'], level=p['level'], mode=mode, desc=desc,
                                d1=names[0], d2=names[1], pdg=measurement(mode), width_known=int(width is not None)))
        g = names.count('gamma')
        if g == 2: cls = 'two-photon'
        elif g == 1: cls = 'radiative'
        elif any(LIGHTP.match(n) for n in names) and p['panel'] not in HEAVY: cls = 'strong'
        else: continue
        b = best(mode)
        if b is None and (approx_full(mode) or DOMINANT.get(p['name']) == mode):
            b = (1.0, 0.0, '')    # PDG "~100%" (or dominant): the mode carries the total width
        if b is None or b[2].strip() not in ('', '%'): continue
        br, brerr = b[0], b[1]
        if b[2].strip() == '%': br, brerr = br / 100, brerr / 100
        if width is None: continue
        G = br * width[0]
        dG = G * math.hypot(brerr / br if br else 0, width[1] / width[0] if width[0] else 0)
        out.append(dict(parent=p['name'], panel=p['panel'], level=p['level'], flavor=p['flavor'], parent_pdgid=pid,
                        mode=mode, desc=desc, d1=names[0], d2=names[1], cls=cls, br=br, br_err=brerr,
                        gamma_tot_MeV=width[0], gamma_tot_err_MeV=width[1], gamma_MeV=G, gamma_err_MeV=dG,
                        parent_mass_MeV=mass, gi_row=int(mode in gi)))
with open(os.path.join(HERE, 'pdg_modes.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
with open(os.path.join(HERE, 'pdg_ratios.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(ratios[0])); w.writeheader(); w.writerows(ratios)
with open(os.path.join(HERE, 'strong_catalog.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(catalog[0])); w.writeheader(); w.writerows(catalog)
import collections
print('ratios', len(ratios))
print('strong-emission catalog', len(catalog), dict(collections.Counter(r['pdg'] for r in catalog)))
import collections
c = collections.Counter((r['cls'], r['gi_row']) for r in out)
print(len(out), dict(c))

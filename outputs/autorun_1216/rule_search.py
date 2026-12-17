"""Small-droplet rule on the work fields: t2 for every graded run, gates, intervals against r8.
The held-back fields are dropped on load and never scored here.
    .venv/bin/python outputs/autorun_1216/rule_search.py NAME [NAME ...]   (NAME may be A,B for seeds averaged)
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from mashpath.hitl.floorcal import context_rule, T_LOW, T_GRID
P = 'outputs/hitl/floorcal_sel_fir/'
def load(n):
    d = pd.read_pickle(P + n + '.pkl'); return d[d.set != 'expert'].reset_index(drop=True)
def gates(d):
    c = d[d.set == 'ccl4'].groupby('slide')[['fat_0.5_150', 'tissue_px']].sum(); cc = (100 * c['fat_0.5_150'] / c.tissue_px).max()
    r = d[d.set == 'reserved'].groupby(['fold', 'slide', 'diet'])[['fat_0.5_150', 'tissue_px']].sum().reset_index(); r['p'] = 100 * r['fat_0.5_150'] / r.tissue_px
    a = min((g[g.diet == 'nash'].p.min() > g[g.diet == 'chow'].p.max()) for _, g in r.groupby('fold'))
    return cc, r[r.diet == 'chow'].p.max(), bool(a)
def arr(d):
    w = d[d.set == 'work'].sort_values('tile_id'); return w['fat_0.5_150'].values.astype(float), w['int_0.5_150'].values.astype(float), w.ref_px.values.astype(float)
base = [load(n) for n in ('r8', 'r8_s1', 'r8_corr_s2', 'r8_corr_s3')]
w = base[0]; w = w[w.set == 'work'].sort_values('tile_id'); sl = pd.factorize(w.slide)[0]; n = sl.max() + 1
C = np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=10000)[:, sl].astype(float); one = np.ones((1, len(sl)))
pool = lambda Z, c: np.mean([2 * (c @ i) / (c @ f + c @ r) for f, i, r in Z], axis=0)
B2, B4 = [arr(d) for d in base[:2]], [arr(d) for d in base]
for name in sys.argv[1:]:
    ds = [load(x) for x in name.split(',')]
    print(f"\n{name}: standard {pool([arr(d) for d in ds], one)[0]:.3f}")
    for t2 in [t for t in (*T_LOW, *T_GRID) if t <= .5 and f'fat_{t}_0' in ds[0]]:
        for a2 in (0, 50):
            q = [context_rule(d, t2=t2, a2=a2) for d in ds]; Z = [arr(d) for d in q]; g = [gates(d) for d in q]
            e = pool(Z, one)[0]; F, I, R = (np.mean([z[k].sum() for z in Z]) for k in (0, 1, 2))
            s = ' '.join(f"{e - pool(b, one)[0]:+.3f} [{np.percentile(pool(Z, C) - pool(b, C), 2.5):+.3f},{np.percentile(pool(Z, C) - pool(b, C), 97.5):+.3f}]" for b in (B2, B4))
            print(f"  t2 {t2:<4} a2 {a2:<3} Dice {e:.3f} missed {1 - I / R:.3f} wrong {1 - I / F:.3f} | CCl4 {max(x[0] for x in g):.3f} chow {max(x[1] for x in g):.3f} sep {all(x[2] for x in g)} | vs r8 x2, x4: {s}")

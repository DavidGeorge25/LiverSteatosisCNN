"""The one held-back test (protocol, 'The pick'): r8ens + small-droplet rule against r8 seeds 0 and 1.
    .venv/bin/python outputs/autorun_1216/final_test.py
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
from mashpath.hitl.floorcal import context_rule
P = 'outputs/hitl/floorcal_sel_fir/'
ld = lambda n: pd.read_pickle(P + n + '.pkl')
F, I = 'fat_0.5_150', 'int_0.5_150'
def ex(d):
    e = d[d.set == 'expert'].sort_values('tile_id').reset_index(drop=True); s = e[F] + e.ref_px
    e['dice'] = np.where(s == 0, 1.0, 2 * e[I] / s.where(s > 0, 1)); return e
def ccl4(d):
    c = d[d.set == 'ccl4'].groupby('slide')[[F, 'tissue_px']].sum(); return (100 * c[F] / c.tissue_px).max()
def stats(e, m=None):
    e = e if m is None else e[m]
    return dict(field=e.dice.mean(), pooled=2 * e[I].sum() / (e[F].sum() + e.ref_px.sum()),
                missed=100 * (1 - e[I].sum() / e.ref_px.sum()), wrong=100 * (1 - e[I].sum() / max(e[F].sum(), 1)))
r8 = [ld(n) for n in ('r8', 'r8_s1', 'r8_corr_s2', 'r8_corr_s3')]; cand_raw = ld('r8ens'); cand = context_rule(cand_raw, t2=0.3, a2=0, c=0.02)
E8 = [ex(d) for d in r8]; Ec, Er = ex(cand), ex(cand_raw)
assert all((e.tile_id.values == Ec.tile_id.values).all() for e in E8), 'tiles differ'
print(f"held-back fields: {len(Ec)}, slides: {Ec.slide.nunique()}")
hi = (E8[0].ref_px / E8[0].tissue_px >= .05).values
rows = {'r8 seed 0': (E8[0], r8[0]), 'r8 seed 1': (E8[1], r8[1]), 'r8 seed 2': (E8[2], r8[2]), 'r8 seed 3': (E8[3], r8[3]),
        'candidate, no rule': (Er, cand_raw), 'CANDIDATE (rule)': (Ec, cand)}
print(f"{'':20} field  pooled missed wrong  CCl4 | >=5% fat field/pooled ({hi.sum()}) | <5% ({(~hi).sum()})")
for k, (e, d) in rows.items():
    a, b, c = stats(e), stats(e, hi), stats(e, ~hi)
    print(f"{k:20} {a['field']:.3f} {a['pooled']:.3f} {a['missed']:5.1f} {a['wrong']:5.1f} {ccl4(d):.2f} | {b['field']:.3f} {b['pooled']:.3f} | {c['field']:.3f} {c['pooled']:.3f}")
m2 = {k: np.mean([stats(e)[k] for e in E8[:2]]) for k in ('field', 'pooled', 'missed', 'wrong')}
m4 = {k: np.mean([stats(e)[k] for e in E8]) for k in ('field', 'pooled', 'missed', 'wrong')}
print('r8 seeds 0-1 mean    ' + ' '.join(f"{m2[k]:.3f}" for k in ('field', 'pooled')) + f" {m2['missed']:5.1f} {m2['wrong']:5.1f}")
print('r8 seeds 0-3 mean    ' + ' '.join(f"{m4[k]:.3f}" for k in ('field', 'pooled')) + f" {m4['missed']:5.1f} {m4['wrong']:5.1f}")
sl = pd.factorize(Ec.slide)[0]; n = sl.max() + 1
W = np.random.default_rng(0).multinomial(n, np.ones(n) / n, size=10000)[:, sl].astype(float)
def boot(E, base):
    d = E.dice.values - np.mean([b.dice.values for b in base], axis=0)
    fd = (W @ d) / W.sum(1)
    pc = lambda e, w: 2 * (w @ e[I].values) / (w @ e[F].values + w @ e.ref_px.values)
    pd_ = pc(E, W) - np.mean([pc(b, W) for b in base], axis=0)
    return d.mean(), np.percentile(fd, [2.5, 97.5]), pc(E, np.ones(len(E))) - np.mean([pc(b, np.ones(len(E))) for b in base]), np.percentile(pd_, [2.5, 97.5]), (d > 0).sum(), (d < 0).sum()
for lab, E in (('candidate (rule)', Ec), ('candidate, no rule', Er)):
    for bl, base in (('r8 seeds 0-1', E8[:2]), ('r8 seeds 0-3', E8)):
        a, ca, p, cp, up, dn = boot(E, base)
        print(f"{lab:20} vs {bl}: field Δ {a:+.3f} [{ca[0]:+.3f},{ca[1]:+.3f}] ({up} better, {dn} worse)  pooled Δ {p:+.3f} [{cp[0]:+.3f},{cp[1]:+.3f}]")
w = stats(Ec)['wrong']; a, ca, *_ = boot(Ec, E8[:2])
A = w < stats(E8[0])['wrong'] and w < stats(E8[1])['wrong']; B = ca[0] > -0.01; C = ccl4(cand) <= 0.35
print(f"\nDecision rule: (a) wrong fat below both r8 seeds {A}; (b) field Δ lower bound > -0.01 {B}; (c) CCl4 <= 0.35 {C}  ->  {'CANDIDATE REPLACES r8' if A and B and C else 'r8 STAYS'}")

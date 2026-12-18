"""Supplementary Table 1 (legends/tableS1.md), written from the source data of Figures 2 and 3."""
import pandas as pd

import nstyle as N

D = N.DATA
P = pd.read_csv(D / "source_fig2_b_pooled.csv")
C = pd.read_csv(D / "source_fig2_b_change.csv")
E = pd.read_csv(D / "source_fig3_e.csv")
S = pd.read_csv(D / "source_fig3_e_by_fat_level.csv")
KEY = {"dice": "Dice", "missed": "missed (%)", "wrong": "wrong (%)"}
STAGE = {"pseudo": "Pseudo-labels", "unet": "U-Net before correction", "round1": "U-Net after round 1", "round2": "U-Net after round 2"}


def f(v, m, sign=False):
    t = f"{v:{'+' if sign else ''}.{2 if m == 'Dice' else 1}f}"
    return (t[1:] if float(t) == 0 else t).replace("-", "−") if t[0] in "+-" else t


def cell(e, lo, hi, m, sign=False):
    return f"{f(e, m, sign)} [{f(lo, m)}, {f(hi, m)}]"


out = ["Comparison | Fields | Dice coefficient | False-negative rate (%) | False-discovery rate (%)"]
add = lambda name, n, cells: out.append(" | ".join([name, str(n), *cells]))
for n in (36, 35):
    for s, nm in STAGE.items():
        q = P[(P.n_fields == n) & (P.stage == s)].set_index("metric")
        add(nm, n, [cell(*q.loc[k, ["pooled", "ci_low", "ci_high"]], m) for k, m in KEY.items()])
    if n == 36:
        for nm in ("Liver-Quant", "Pixel classifier"):
            q = E[E.method == nm].set_index("statistic")
            add(nm, n, [cell(*q.loc[m, ["estimate", "ci_low", "ci_high"]], m) for m in KEY.values()])
for tag, lab in (("at least 5% fat", "≥5% steatosis"), ("under 5% fat", "<5% steatosis")):
    q = S[S.fields_with == tag]
    for nm, show in (("U-Net", "U-Net after round 2"), ("pseudo-labels", "Pseudo-labels"), ("Liver-Quant", "Liver-Quant"), ("pixclf", "Pixel classifier"), ("Pixel classifier", "Pixel classifier")):
        r = q[q.method == nm].set_index("statistic")
        if len(r):
            add(f"{show}, fields with {lab}", r.fields.iloc[0], [cell(*r.loc[m, ["estimate", "ci_low", "ci_high"]], m) for m in KEY.values()])
add("**Paired differences**", "", ["", "", ""])
for n in (36, 35):
    for c, nm in (("pseudo to round2", "Round 2 minus pseudo-labels"), ("unet to round2", "Round 2 minus U-Net before correction"), ("round1 to round2", "Round 2 minus round 1")):
        q = C[(C.n_fields == n) & (C.change == c)].set_index("metric")
        add(nm, n, [cell(*q.loc[k, ["difference", "ci_low", "ci_high"]], m, True) for k, m in KEY.items()])
for nm, n in (("U-Net minus Liver-Quant", 36), ("U-Net minus Liver-Quant, 35 liver fields", 35)):
    q = E[E.method == nm].set_index("statistic")
    add("U-Net minus Liver-Quant", n, [cell(*q.loc[m, ["estimate", "ci_low", "ci_high"]], m, True) for m in KEY.values()])
for tag, lab in (("at least 5% fat", "≥5% steatosis"), ("under 5% fat", "<5% steatosis")):
    r = S[(S.fields_with == tag) & (S.method == "U-Net minus Liver-Quant")].set_index("statistic")
    add(f"U-Net minus Liver-Quant, fields with {lab}", r.fields.iloc[0], [cell(*r.loc[m, ["estimate", "ci_low", "ci_high"]], m, True) for m in KEY.values()])
(N.HERE / "legends/tableS1.md").write_text("\n".join(out) + "\n")
print("\n".join(out))

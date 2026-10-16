# Pseudo-label audit: what the detector gets wrong, object by object

Started 2026-10-06. A running record of the improve-and-check loop: every
change is judged on (a) objects labelled by eye and (b) the cohort contrast
(14 MASH vs 37 CCl4, 60 random tiles each), and the removed objects are
rendered and looked at before anything ships. Evidence: `outputs/pseudolabel_iter/`.
Background reading: `reports/Liver HE confusable structures.md`.

## Iteration 0 — the audit

239 white components drawn from the 51 local slides, stratified by the
detector's verdict and weighted by area (so counts approximate area), rendered
blind with only an ID (`audit/gallery_*.jpg`) and labelled by eye
(`audit/labels.txt`): F fat, M fused fat, V vessel/sinusoid, O cytoplasmic
clearing, A artifact, ? unsure.

| verdict | MASH | CCl4 |
| --- | --- | --- |
| accepted as macro | **40 / 40 fat** | 3 fat, **19 vessel/sinusoid, 15 clearing**, 3 other |
| rejected `elongated` | **14 / 20 actually fat** — 13 of the 14 touch the tile border | — |
| rejected `low_circularity` | 15 fused fat, 1 fat, 8 clearing, 6 vessel | mostly vessel/clearing |
| rejected `low_solidity` | 7 fused, 2 fat, 10 clearing | — |
| `micro` band (20–40 µm²) | **11 / 20 real small droplets** | 17 / 20 clearing |
| `too_large` | 16 / 19 vessel (correct) | 14 / 15 vessel (correct) |

Four error patterns, in order of how cheaply they can be fixed:

1. **Tile-edge clipping** turns whole droplets into elongated fragments that
   are then rejected. Fix exists: `tiling.own_centre` with stride 256
   (measured earlier: MASH +4.1%, CCl4 −20.8%, ratio 55→72.5) at 4× tiles.
2. **Fused droplets** fail circularity/solidity. Fix exists: watershed.
3. **The CCl4 floor is mostly small vessels/sinusoids and cytoplasmic
   clearing**, not fat — consistent with the literature: chronic CCl4 mice
   harvested ≥48 h after dosing score steatosis 0.
4. **Small real droplets (20–40 µm²) sit in the excluded micro band**, mixed
   with clearings.

## Iteration 1 — interior evidence (NOT shipped)

Cue: a droplet is optically empty. Within MASH only (same stain), interior
grey std separates fat from vessels at AUC 0.96 and from clearing at 0.83;
enclosed non-white "content" separates fat from vessels at 0.92.

| variant | MASH mean | CCl4 mean | worst-case ratio | MASH worst slide kept |
| --- | --- | --- | --- | --- |
| base (`tuned + vessel`) | 9.35% | 0.146% | 10.8:1 | — |
| std > 7 or content > 0.002 | −20.8% | −32.8% | 8.0:1 | 49.5% (R25-264-34) |
| std > 8 only | −4.7% | −18.8% | 8.9:1 | 79.6% (R25-264-34) |

Rejected both. Rendering what was removed on R25-264-34
(`audit/removed_34*.jpg`): large cell-sized clear spaces with ragged edges
and faint wisps inside. They may be poorly extracted droplets or swollen,
cleared hepatocytes; that call belongs to a pathologist
(`outputs/pathology_meeting_2026-10-06/6_*`). The 40-droplet audit missed this
population because it sampled across 14 slides and few came from R25-264-34 —
**an audit must be stratified by slide, not only by verdict**, or one slide's
peculiar population is invisible until the cohort run.

The rules stay in the code, off by default (`reject_interior_std`,
`reject_interior_content`, `configs/interior.yaml`, `tests/test_interior.py`).

## Iteration 2 — fused droplets and tile clipping

Tool: `python -m mashpath.labelview.variant_diff` renders, per slide, the
tiles where two configs disagree most (green = only B, magenta = only A), on
**identical** tiles. The survey alone could not settle `own_centre`: its
stride-256 sampling draws different tiles from the baseline, so sampling noise
and the change were mixed (survey said CCl4 +7.9%; matched tiles say −15% to
+30% depending on slide).

| variant (over `tuned + vessel`) | MASH | CCl4 floor | mean ratio | worst case |
| --- | --- | --- | --- | --- |
| base | 9.35% | 0.146% | 64.2:1 | 10.8:1 |
| watershed (as shipped in `watershed.yaml`) | +13.9% | +34.2% | 54.5:1 | 8.9:1 |
| **watershed_strict** | **+10.9%** | **+5.4%** | **67.6:1** | 9.7:1 |

**What the plain watershed added on CCl4** (`diff_ws/`): droplet-shaped pieces
carved out of non-droplet spaces — a portal vessel lumen, the gap beside a
bile duct, a tear at the tissue edge — plus, on R26-122-33, a smooth elongated
lumen cut cleanly in half.

Fixes, each tested then rendered again:
1. *Size cap* (split nothing ≥ 3,000 µm²): **no effect** — those parents were
   small or tile-clipped. Removed.
2. `watershed_require_all_round`: keep a split only if every piece passes the
   macro shape tests. A fused pair splits into round pieces; a vessel bay
   splits into one round piece and a ragged remainder. CCl4 R26-122-13
   +70% → +0%, R26-122-34 +26% → +0%.
3. `watershed_max_neck_ratio` 0.7: the cut must run through a waist (cut
   length ≤ 0.7 × the smaller piece's diameter). A halved ellipse is cut at
   full width. R26-122-33 +14.5% → +3.9%, while MASH R25-264-1 keeps +20.1%.

What remains: the worst-case ratio is held down by **R26-122-33** (0.342 →
0.392%), the CCl4 slide whose inflammatory foci contain genuine-looking
vacuole clusters — the watershed splits them exactly as it does MASH fat.
Whether that is a defect depends on whether those vacuoles are lipid
(meeting question 5). `configs/watershed_strict.yaml`, tests in
`tests/test_watershed.py`. **Candidate to ship, pending that answer.**

**Tile clipping (`own_centre`): not shipped.** On matched tiles it recovers
+0.3% to +1.4% MASH fat — real, but small; the 13/14 clipped droplets in the
audit were a small share of area. On CCl4 it mostly flips vessel lumens at the
tile edge: seen whole, a lumen can be round enough to pass (R26-122-13, +30%);
a passing clipped fragment can disappear (R26-122-19, −15%). The underlying
defect is droplet-sized vessel lumens passing as fat — iteration 3.

## Iteration 3 — endothelial lining (in progress)

Cue (pathology, and Nativ 2013's "adjacent nucleus" check): a vessel is lined
by endothelium, so several nuclei sit against its wall; a droplet sits inside
one hepatocyte with at most the crescent nucleus it displaced. Measured on the
audit set with a colour-threshold nucleus detector: wall nucleus count
separates fat (median 0) from vessels (median 8) at AUC 0.94 within MASH; on
accepted objects, ≥ 3 wall nuclei removes 9/19 vessels for 1/43 droplets.

Cohort (`tuned + vessel + watershed_strict + endothelium`): CCl4 floor −29%,
mean ratio **86:1**, worst case **11.3:1** — the best of any variant — but
MASH −9.9%, and **R25-264-1 −28.5%**. Rendered (`diff_endo/`): every removed
object there is plainly fat. Cause: on that darker-stained, densely packed
slide the colour test fires on the purple septa between droplets and on
cytoplasmic granules — hundreds of false "nuclei" per tile (`nuc_check*.jpg`).
A stricter threshold and a colour-deconvolution (H channel) detector both
still misfire and both miss pale hepatocyte nuclei.

**Not shipped.** The cue is right and the nucleus detector is wrong. Next:
StarDist nuclei (already in `core/segmentation.py` for ballooning and
inflammation), restricted to crops around macro-sized candidates to bound cost.

**Lesson, again:** the audit's 40 MASH droplets were drawn across 14 slides,
so the one slide whose stain breaks a colour rule contributes ~3 of them.
Every rule is now judged slide by slide (`variant_diff`) before the cohort mean
is believed.

# Limitations of the pseudo-labeling pipeline

Written to be usable as a draft Limitations section. Every claim here is backed
by an artifact in `outputs/`; where a number is quoted, the file is named.

The pipeline is a **weakly supervised** design: pseudo-labels are generated
programmatically because no pixel-level annotations exist for this dataset and
none are expected. That is the premise, not a defect. But it bounds what can be
claimed, and the bounds below should be stated rather than discovered by a
reviewer.

---

## 1. No annotation-based accuracy metric exists

**What this means.** There is no reference segmentation, so Dice, IoU, and
per-droplet precision/recall cannot be computed. No statement of the form "the
pseudo-labels are X% accurate" is supported by anything in this repository.

**Why it bites harder than it looks.** Parameter selection has no ground truth
to optimise against. A 360-cell parameter sweep over 14 steatotic and 37
fat-free slides (`outputs/sweep_ecc_14v37_per_slide.csv`) found that **all 360
cells separate the two cohorts perfectly** — slide-level AUC = 1.000, in-sample
and on every one of 200 held-out splits (`outputs/holdout_repeats.csv`). Yet
those same cells report mean fat fraction anywhere from **6.82% to 10.91%**
(1.6x), and the weakest slide from 1.67% to 5.16% (3.1x).

So the negative control confirms the pipeline does not invent fat on fat-free
tissue, but it **cannot identify which setting measures fat correctly**. The
separation metric is saturated and carries no information for choosing
parameters.

**Consequence for reporting.** Absolute fat fractions from this pipeline are
uncalibrated. Relative comparisons between slides processed with identical
parameters are far better supported than any absolute value. A reported
percentage should carry the parameter-sensitivity range alongside it.

**Mitigation applied.** Rather than pick one setting and conceal the choice,
the exported labels are a consensus of 9 members spanning the plausible
parameter region, with a per-pixel confidence map (`steatosis/ensemble.py`).
This does not create ground truth; it makes the uncertainty explicit and
usable as a loss weight.

**What would remove this limitation.** 20–40 annotated tiles. A ready-to-
annotate, stratified package is at `outputs/annotation_set_v1/` (40 tiles,
0.31%–22.2% predicted fat, prefilled masks, written criteria). This is the
single highest-value missing input.

## 2. Specificity is measured; sensitivity is not

The CCl4 cohort supports a false-positive estimate because tissue known to be
fat-free should yield nothing. There is **no corresponding way to measure false
negatives.** A droplet class that the pipeline systematically misses — small,
pale-rimmed, or merged into neighbours — would be invisible to every check
currently in place, including the negative control.

Sensitivity is therefore assumed from visual inspection only.

## 3. The negative control's validity is assumed, not verified

Treating the CCl4 cohort as fat-free rests on the model type (carbon
tetrachloride is a fibrosis/centrilobular-necrosis model) and on visual review
of QC overlays. **No study metadata was available** to confirm diet, treatment
arm, or timepoint for these animals.

If any of those animals also received a steatogenic diet, the false-positive
estimates are inflated and the tuning derived from them is biased. Since the
entire specificity argument rests on this cohort, the assumption is
load-bearing and should be confirmed before publication.

**Partly answered 2026-08-29** ([docs/STEATOSIS_NINE_BATCHES.md](docs/STEATOSIS_NINE_BATCHES.md) §1).
Four untreated chow-fed animals from a different accession and a different
staining run read **0.07-0.20% macro fat**, inside the CCl4 range of
0.04-0.34%. Two negatives of unrelated kinds — a fibrosis model and a normal
liver — land in the same place, so the floor is not a peculiarity of CCl4
biology. The metadata question for the CCl4 cohort itself is still open and
still worth asking.

**Evidence against the assumption, 2026-09-18**
([docs/STEATOSIS_VESSELS.md](docs/STEATOSIS_VESSELS.md) §6). The highest-reading
CCl4 slide, `R26-122-33_HE_92` at 0.342%, does not move under any of the new
vessel or size rules, and its top tiles were read by eye: they show round,
sharply bounded, optically empty vacuoles in a field, at the size and spacing
of macrovesicular droplets — one tile at 7.09%. Carbon tetrachloride causes
centrilobular **fatty change** as well as necrosis, by inhibiting lipoprotein
secretion, so this is what the model predicts rather than a surprise.

Nothing has been tuned to suppress those vacuoles and nothing should be: tuning
a detector against a negative control that is not negative bakes the error into
every parameter chosen afterwards, and this cohort is what half the specificity
argument rests on. It makes the metadata request below worth more, not less.

## 4. Small number of biological replicates

14 steatotic and 37 fat-free slides. Tile counts are large (42,335 and 41,040)
but tiles within a slide are not independent — they share staining, scanner
state, and tissue.

Resampling **slides** (the correct independent unit) gives a wide interval:
mean macro fat **9.37%, 95% CI [7.18, 11.40]**
(`outputs/bootstrap_shipped_config.csv`). Any per-group biological claim from
14 animals will be underpowered.

**Partly answered 2026-09-18** ([docs/STEATOSIS_VESSELS.md](docs/STEATOSIS_VESSELS.md) §5a).
Re-labelling the collection with vessel and lumen rejection on cuts the
sub-1% slides of `2025-04-29` by **14.0%** while moving that batch as a whole
by 1.8%, and `2025-07-09_Evelyn`'s sub-1% slides by 11.3%. So a meaningful
share of those near-zero readings was vessel lumen rather than fat. That does
not make them untreated controls — only the diet key can — but it moves the
estimate that way, and it means the floor on them is lower than the shipped
numbers say.

**Largely removed 2026-08-29** ([docs/STEATOSIS_NINE_BATCHES.md](docs/STEATOSIS_NINE_BATCHES.md) §2).
All 260 slides of the collection turned out to be available locally; 259 were
surveyed under the unchanged tuned config. **~109 slides read above 5% macro
and ~81 below 1%, across 9 staining batches** — against 14 and 37 in 2. Six of
the nine batches contain both a slide under 1% and one over 5%, so severity is
no longer confounded with staining run, which is the condition every
batch-aware claim in `docs/BATCH_EFFECTS.md` was waiting on.

## 5. Parameter selection used all available slides

Parameters were chosen by scoring every cell on every slide, then reporting the
winner's score on those same slides — circular in principle.

Held-out analysis (`steatosis/validate.py`) shows the practical impact is
small: selection is stable (one cell wins 72% of 200 splits; only 8 of 360 are
ever selected) and held-out AUC is 1.000 in every split. **But** the `margin`
metric (min positive − max negative) is a min/max statistic and therefore
sample-size dependent; held-out margin came out *higher* than tune margin
(4.75 vs 3.72), which is an artifact of fewer slides in the test set, not
evidence of generalisation. **Do not quote `margin` as a generalisation
estimate.** Report AUC or a mean-based effect size.

Note also that the shipped configuration (`configs/tuned.yaml`) ranks 9th of
360 by margin and was never the top pick in any split. The differences are
within noise — which is exactly the point of limitation 1.

## 6. A systematic false positive remains

Pale or rarefied cytoplasm — glycogen accumulation, hydropic/ballooning change
— is the dominant residual artifact. It was diagnosed directly: on the fat-free
cohort the detector fires on angular cytoplasmic clearing rather than on
droplets (`outputs/R26-122-10_HE_79/qc/tiles/`).

This error is **systematic, not random**, which matters for the weakly
supervised premise. Random label noise is averaged out by a CNN trained over
many tiles; a reproducible error is learned faithfully. A model trained on
these labels will learn some amount of "pale cytoplasm = fat."

Consensus voting reduces but does not eliminate it (see §9 for the measured
reduction).

## 7. Droplet merging is not addressed

Confluent droplets merge into a single connected component. This inflates mean
droplet size, deflates droplet counts, and distorts the size distribution.
Area-based fat fraction is affected less than count-based statistics.

**Implemented and measured 2026-08-29; deliberately not enabled.** A
distance-transform watershed with h-maxima seeding (`fat.watershed`,
`configs/watershed.yaml`) does separate merged droplets — MASH droplet counts
+20%, mean size −4%, macro fat +14.9%, all 40 slides gaining. But the CCl4
false-positive floor rises +61.8% (0.165% → 0.267%, worst slide 0.499%), and
the ratio is roughly 4:1 against at every setting tried. CCl4's mean droplet
size *rises* as its count rises, which identifies what is being recovered:
vessel and sinusoidal lumens cut into pieces round enough to pass
`max_eccentricity`, not fat. Full table in the README's "Tested and rejected".

So the limitation stands, and now has a measured size: **merging costs on the
order of 9-15% of macro area on steatotic slides**, and the obvious fix cannot
be adopted without ground truth to say whether what it recovers is fat. That
makes §1 the blocker for §7 as well.

**The trade has moved, 2026-09-18**
([docs/STEATOSIS_VESSELS.md](docs/STEATOSIS_VESSELS.md) §4). The August
diagnosis named what the watershed was recovering on fat-free tissue — vessel
and sinusoidal lumens cut into pieces round enough to pass `max_eccentricity`
— and `configs/vessel.yaml` and `configs/hepatocyte_cap.yaml` now reject those
directly. With them on, the watershed's cost falls from **+61.8%** on the CCl4
floor to roughly zero at depth 2.0, and at depth 4-5 the mean floor is 12-13%
*below* baseline while droplet area is 2-4% above it. The ratio is no longer
4:1 against at every setting.

It is still off by default, because the *worst* CCl4 slide rises at every depth
tried (+4% at depth 5, +21% at depth 2) and that slide is the one §3 now
questions. But "the obvious fix cannot be adopted" is too strong for what is
measured today: what it cannot be adopted *without* is a decision about the
worst case, not new ground truth.

## 8. Tile-border effects

12.7–19.0% of detected fat area touches a tile edge. `exclude_border` is
disabled because enabling it removes legitimate droplets clipped by tiling;
overlapping tiles (`--stride` < `--tile-size`) are supported but were not used
for the reported runs. Droplets spanning tile boundaries are therefore counted
as two partial droplets.

**Quantified 2026-09-21, and the cohorts are not alike.** Accepted components,
6 slides each:

| | border components | interior components | border share of accepted area |
| --- | --- | --- | --- |
| MASH | median 146 µm² (13.6 µm) | median 115 µm² (12.1 µm) | 13.0% |
| CCl4 | median **339 µm²** (20.8 µm), p90 **1603** | median 60 µm² (8.8 µm), p90 143 | **39.9%** |

On MASH, border-touching objects are the same size as interior ones and their
share of component count (11%) matches the 9% geometry predicts for a 12 µm
droplet placed at random in a 254 µm tile — ordinary droplets, clipped. On CCl4
they are 5.6× larger by median: cropped vessels.

**Consequence, and it is a trap.** Enabling `exclude_border` gives the best
mean ratio (69.4 vs 53.7) and best worst-case ratio (8.5 vs 6.9) of any variant
tested anywhere in this project — because it corrects the control cohort while
costing the disease cohort 13% of real signal. The metric rewards it; it is
still wrong. See `docs/STEATOSIS_WHAT_IS_MISSED.md` §4.

**`--stride` alone does NOT fix this** — an earlier version of this section
said it did, and that was wrong. `iter_tiles` emits overlapping tiles and
**nothing deduplicates them**: `Tally.__iadd__` sums areas across tiles, so at
stride 256 every interior pixel is scored four times. A droplet clipped by one
tile's edge is still clipped in that tile, and the whole copy in the neighbour
is *added to* the partial rather than replacing it. Measured on a 2048 px
window of R25-264-1:

| | tiles | tissue µm² | fat% | border-touching |
| --- | --- | --- | --- | --- |
| stride 512 (shipped) | 16 | 1,028,955 | 15.381 | 12% |
| stride 256, as-is | 49 | 3,151,176 | 15.605 | **13%** |
| stride 256 + centroid ownership | 49 | 787,794 | **15.815** | **0%** |

Tissue area inflates 3.06× and the border-touching share does not move. The
fat *fraction* is roughly preserved because numerator and denominator inflate
together, which makes this a **silent** failure rather than an obvious one.
"Supported" in the sentence above means supported by the tiler, not by the
aggregator.

**The missing piece is an ownership rule, and it is small.** Give each tile the
central `stride × stride` box and count a component only if its **centroid**
falls inside it. Every slide pixel then belongs to exactly one tile, so nothing
is double counted — and because the owned box is inset `(512−256)/2 = 128 px`
from the tile edge, a component owned by a tile cannot reach that tile's border
unless it is over 256 px (127 µm) across, far beyond `max_area_um2`. Clipping
and double counting fall out together. The repo already uses this pattern:
`ballooning/segment.py:266` decides ownership by nucleus for the same reason.

**Validated, on two deliberately-chosen windows — direction only, not
magnitude.** Border-touching goes to **0%** in both cohorts. MASH fat rises
15.381% → 15.815% (+2.8% relative) as clipped droplets become whole; on a CCl4
window containing the worst known false positive (a vascular space cropped by a
tile edge, split by the watershed, and accepted) fat falls **0.365% → 0.149%**,
because the fragment is no longer owned by the tile that clipped it and *is*
`too_large` in the tile that sees it whole.

Signal up and floor down together — the opposite trade from `exclude_border`,
and the only change this audit has found that improves the measurement rather
than moving area between cohorts.

### Swept at cohort scale, 14 MASH + 37 CCl4 (`mashpath.labelview.stride_sweep`)

| variant | MASH | CCl4 floor | mean ratio | worst CCl4 | worst ratio | border |
| --- | --- | --- | --- | --- | --- | --- |
| **stride 512 (shipped)** | 10.847% | 0.197% | 55.0 | 0.655% | 5.7 | 12% |
| stride 256, no ownership | 10.824% | 0.207% | 52.2 | 0.664% | 5.7 | 11% |
| **stride 256 + ownership** | **11.293%** | **0.156%** | **72.5** | **0.575%** | **6.7** | **0%** |

**Plain `--stride 256` does nothing** — MASH, floor, worst case and
border-touching share all sit within noise of the shipped configuration, which
is the cohort-scale confirmation that overlapping tiles without an ownership
rule only add duplicate views.

**With ownership, every metric improves at once:** MASH **+4.1%** relative,
floor **−20.8%**, mean ratio 55.0 → **72.5**, worst-case ratio 5.7 → **6.7**,
border-touching 12% → **0%**.

**This is not the `exclude_border` trap, and the discriminator is the sign on
MASH.** `exclude_border` reached ratio 69.4 by *removing* 13% of MASH signal;
ownership reaches 72.5 by *adding* 4.1%. One discards measurement area, the
other recovers droplets that tiling had broken.

Checks run before believing it:

- **Comparable area.** Measured tissue is 35.5 / 35.8 / 35.5 mm² (MASH) and
  92.5 / 93.7 / 92.3 mm² (CCl4) across the three arms — the ownership arm
  samples 4× the tiles because an owned box is a quarter the area, so the
  comparison is not between different amounts of tissue.
- **Broad, not a few slides.** MASH rises on **11 of 14** slides, median
  +5.4%; the control floor falls on **24 of 37**, median −24.4%.
- **Ranking preserved.** Spearman **ρ = 0.9956** (p = 1e-13) across MASH
  slides, 2 of 14 changing position — tighter than the ws+vessel change's
  0.978.
- **Mechanism is coherent in both directions.** A droplet split by a boundary
  yields two partials that are smaller and less round, so clipping causes
  outright *rejection*, not just halving — ownership recovers the whole object.
  The same rule costs signal on 3 of 14 MASH slides, where two fragments each
  under `max_area_um2` both passed and the reunited object is `too_large`.

  **The negative tail, traced (2026-09-21).** Per-slide the effect runs −8.8%
  to +21.7%, and it tracks `glass_pct` (ρ = +0.62, p = 0.02) rather than
  baseline fat (ρ = −0.13) — more tears means more edges means more for
  ownership to repair. On the worst loser, R25-264-13, fat falls 13.396% →
  12.220% while `too_large` rises 0.146% → **1.152%**: the rise accounts for
  **86%** of the loss, confirming the mechanism rather than inferring it.

  **That loss is probably a correction, not a cost.** The reunited object
  genuinely is wider than 50 µm; at stride 512 it was counted as two sub-ceiling
  droplets *because tiling had cut it in half*. Which reading is right is
  exactly the confluent-fat-versus-vessel question §2 of
  `docs/STEATOSIS_WHAT_IS_MISSED.md` says shape cannot settle — but "accepted
  only because a tile boundary happened to fall across it" is not a defensible
  reason to have counted it. Ownership is exposing an artifact of the old
  scheme, not introducing one.

**Recommended, with three conditions.** (1) Compute cost is **4× the tiles**
for the same tissue. (2) Everything above is one staining run — the 9-batch
confirmation applies here as it does to `ws+vessel`. (3) It is not implemented
in the shipping path: `stride_sweep.py` does ownership in the analysis layer on
purpose, so the core aggregation is untouched. Shipping needs
`tiling.own_centre`, an owned box on `Tile`, `tally`/`build_result` honouring
it, and the margin behaviour pinned in `tests/test_tileset.py` — the margin
case drops the outer rim of every section **without changing the fat
fraction**, so only a test will catch a regression.

## 9. Microvesicular steatosis is not measured at all, and the channel named
## after it is misnamed

The code calls its 3–40 µm² class `MICRO` / `include_microvesicular`, and until
now the viewer labelled it "Microvesicular". **That name is wrong and the claim
it implies was never true.** Two separate facts, and only the second is a
reason to exclude the channel:

**It is not microvesicular steatosis.** The band is 3–40 µm², i.e. 2.0–7.1 µm
across. True microvesicular steatosis is sub-1 µm droplets diffusely filling
the cytoplasm around a *central* nucleus — an order of magnitude below anything
this detector resolves, and defined by nuclear displacement, which the detector
never looks at. What is actually in the band is mostly **small-droplet
macrovesicular** steatosis (counted as *macro*vesicular in both the human and
rodent systems, and clinically meaningful on its own: >15% Sd-MaS reduces
donor-graft survival) mixed with sinusoidal space. So the pipeline does not
under-report microvesicular steatosis — it has never measured it.

**It carries no signal, which is why it is excluded.** Across 14 steatotic and
37 fat-free slides the channel separates the cohorts only ~1.4–1.6:1 (1.94% on
MASH against 1.80% on fat-free CCl4), versus ~55:1 for macrovesicular; before
tuning it read *higher* on fat-free tissue (0.85:1). Small fat droplets cannot
be separated from sinusoidal space at that size.

**Scope consequence:** this pipeline quantifies **macrovesicular steatosis
only**, and it silently omits an unknown amount of small-droplet
macrovesicular fat along with true microvesicular change. Both are biologically
relevant in MASH — and note that the *rodent* scoring system scores
microvesicular separately 0–3 into its 0–9 total, so the human-biopsy defence
("the NAS grade counts macrovesicular only") does not apply to a mouse study.
State the exclusion explicitly in any methods description.

**Do not say** "pathologists don't count it." **Do say** "we do not report that
band because it reads 1.9% in MASH and 1.8% in fat-free control — we cannot
separate small fat droplets from sinusoidal space at that size, so we report
macrovesicular only." See `docs/STEATOSIS_WHAT_IS_MISSED.md` §2.

**Tried and failed, 2026-10-05** ([docs/STEATOSIS_ZONATION.md](docs/STEATOSIS_ZONATION.md) §4).
Three classical measurements of *true* microvesicular change (foamy cytoplasm
around a central nucleus): bright-cytoplasm fraction, sub-3 µm blob density,
and a per-nucleus vacuole count. None separates MASH from CCl4 once macro fat
is held fixed; the per-nucleus count reads *higher* on CCl4. The confounder is
glycogen / hydropic perinuclear clearing, which is visible on fat-free tissue
and indistinguishable at 0.5 µm/px by intensity or blob statistics.
Microvesicular steatosis needs pathologist labels, not programmatic ones.

The internal constant is still `MICRO`; only the user-facing labels have been
corrected (`mashpath/labelview/export.py`, where the layer is now "Small white
objects (3–40 µm²)"). Renaming the constant, the config key and the CSV columns
is a separate change that would break stored outputs.

## 10. The tissue mask counts glass between tissue folds as tissue

Tissue detection runs at pyramid level 2 (16x downsample). A 512 px tile covers
only ~32x32 mask pixels, so the tissue boundary inside a tile is
block-resolution.

**That resolution is not what causes the problem, and this section used to say
it was.** Rendering the largest `oversize` components on R26-122-10_HE_79
(2026-09-21) showed four tiles whose amber region is plainly glass beyond a
tissue edge — and all four are tiles the mask calls **100% tissue**, so this is
not confined to edge tiles either. Re-running detection at level 1 (4x
downsample, a 4x finer mask) changes nothing: slide coverage 43.1% → 43.4%, and
all four tiles stay at 100%.

The mechanism is the morphology, which is specified in microns and therefore
behaves identically at any level — which is exactly why the level test was a
null. Isolating the steps on those four tiles:

| variant | slide coverage | tissue area | tissue-px share of the four tiles |
| --- | --- | --- | --- |
| shipped | 43.1% | 70.3 mm² | 100% · 100% · 100% · 100% |
| `max_hole_area_um2: 0` | 42.6% | 69.4 mm² | 59% · 73% · 74% · 83% |
| `close_radius_um: 0` | 42.4% | 69.0 mm² | 100% · 72% · 100% · 100% |
| both off | 39.3% | 64.0 mm² | 48% · 69% · 70% · 73% |

**`max_hole_area_um2` is the cause.** It fills any enclosed background region
under 200,000 µm² — a square ~450 µm on a side — and the glass band between two
folds of a section is enclosed and comfortably under that. The 20 µm closing
contributes on one tile of the four.

**Consequence:** tissue area is overstated, so the fat fraction is understated,
and not uniformly — sections that fragment or fold during processing accumulate
more of it. On the worst tiles the overstatement is 17–41% of tile tissue area;
at slide level the hole fill alone accounts for ~1% of tissue area (43.1% →
42.6% coverage). The per-tile figures come from deliberately-selected worst
cases and are not an estimate of the cohort effect.

**The cohort asymmetry, now measured** (2026-09-21, all 51 sections,
`outputs/section_quality.csv`). Glass bridged by the fill, as a share of
claimed tissue:

| cohort | n | median | mean |
| --- | --- | --- | --- |
| MASH | 14 | 0.767% | 0.712% |
| CCl4 | 37 | **1.885%** | 1.809% |

**2.5×, Mann-Whitney p = 7.4e-07.** The control cohort really does carry more
tear-and-fold glass, so the bias is genuinely asymmetric and does flatter the
separation. An earlier version of this section put the asymmetry at ~6.7× from
**one slide per cohort**; the cohort figure is 2.5×, so the direction held and
the magnitude was overstated about threefold. One slide per cohort is not a
cohort comparison.

**Do not simply lower the threshold.** The hole fill exists so that genuine
intra-tissue space — vessel lumens, portal tracts — counts as tissue rather
than punching holes in the section. Lowering it would exclude real vascular
space from the denominator too. That is, note, exactly what §14 wants and could
not find a way to do, so the two should be worked as one question rather than
separately.

### Swept at cohort scale, 14 MASH + 37 CCl4, 40 tiles each

`mashpath.labelview.holefill_sweep`, raw in `outputs/holefill/`:

| `max_hole_area_um2` | MASH | CCl4 floor | mean ratio | worst CCl4 | worst ratio |
| --- | --- | --- | --- | --- | --- |
| **200,000 (shipped)** | 10.847% | 0.197% | **55.0** | 0.655% | 5.7 |
| 100,000 | 11.005% | 0.203% | 54.1 | 0.574% | 6.0 |
| 50,000 | 11.142% | 0.212% | 52.6 | 0.589% | 5.9 |
| 20,000 | 11.146% | 0.227% | 49.1 | 0.594% | 5.9 |
| 0 | 11.136% | 0.232% | 48.1 | 0.634% | 5.6 |

The asymmetry predicted above holds: across the range MASH rises **+2.7%**
relative and the CCl4 floor rises **+17.8%** — the floor moves ~6.5× faster,
matching the ~6.7× tissue-area asymmetry measured on one slide per cohort.

**The mean ratio is not the arbiter here, and this is the only change in this
repo where that is true.** Every other tested change — the shape gates, the
watershed depth, the lumen guard — was optional, so "does it beat 55:1" was the
right question and the answer was no. This one *corrects a known bias*: the
glass is real, it is in the denominator, and it deflates the CCl4 floor more
than it deflates MASH signal. That the corrected number looks worse is not a
reason to keep the bias.

**What this actually means for the headline.** The 55:1 mean separation is
inflated by counting glass as tissue. The honest statement is a band, not a
point: **mean separation is 48–55:1 depending on a mask parameter that has
never been tuned** — `max_hole_area_um2` carries a plausibility comment in
`core/config.py` and, unlike `white_threshold`, `circularity_min` and the rest
of `configs/tuned.yaml`, no measurement behind its value.

**What is not threatened.** The worst-case ratio — which `gate_sweep` calls
"the number that actually decides whether a cohort can be separated" — is flat
across the whole range: 5.7 / 6.0 / 5.9 / 5.9 / 5.6. The mean moves 13%, the
worst case moves ~2%. Cohort separability does not depend on this parameter;
only the flattering size of the mean does.

**The default is unchanged, and 0 is not the answer.** Rendering the mask at
each setting shows elongated slits opening in the section interior from 50,000
downward — at the low end real intra-tissue vascular space leaves the
denominator too, which would show up in the ratio as an *improvement*. The
true value is interior to the range and picking it needs a reference
segmentation, not another sweep.

## 11. Single stain, scanner, and site

All 51 slides are Aperio SVS, 20x, 0.4953 µm/px, H&E, from one source. There is
**no evidence of robustness** to other scanners, magnifications, stain
protocols, or laboratories. Thresholds specified in absolute grayscale units
(`white_threshold`) are the most likely component to fail under stain
variation; the physical-unit filters (µm²) should transfer better.

**Stain, partly answered 2026-08-29** ([docs/STEATOSIS_NINE_BATCHES.md](docs/STEATOSIS_NINE_BATCHES.md) §2-3).
The tuned config was run unchanged on **seven staining runs it had never seen**,
spanning 2025-03-07 to 2026-04-20. `white_threshold` 210 did not degenerate on
any of them: no batch collapses to zero and none saturates, every batch lands
inside the 0.04-16% range the tuned cohorts occupy, and the CCl4 floor
reproduces at 0.165% against the earlier 0.173%. A separate control switched
per-slide Otsu tissue detection off entirely in favour of one fixed threshold
for all 259 slides and moved the per-slide estimate by a median 0.6%
(Spearman 0.9966). **Scanner and site are still single**; stain is not.

## 12. One slide is unreadable

`R26-122-14_HE.svs` is truncated — its TIFF header points to an image directory
at byte 258,784,520 in a 258,503,100-byte file. It is excluded from all
analyses, so the negative cohort is 37 of 38 slides.

## 13. The confidence map is informative but weak and uncalibrated

Per-pixel confidence is the fraction of ensemble members voting for a pixel.
Measured across all 51 slides (`outputs/agreement_analysis.csv`, 20 tiles each):

| | steatotic (n=14) | fat-free (n=37) |
| --- | --- | --- |
| unanimous share of flagged area | 57.6% | 19.3% |
| contested share of exported label | 23.9% | 49.5% |

So agreement does carry signal — half the false-positive label area is
contested versus a quarter on genuinely steatotic tissue — but the effect is
**modest: a 3.0:1 ratio, slide-level AUC 0.973 on unanimity alone.** It is not
a substitute for the fat-fraction measurement itself (AUC 1.000).

Consensus voting versus a single configuration: **false positives on fat-free
tissue fall 9.8%** at a cost of **2.1% of signal** on steatotic tissue. A
favourable but small trade — this is a refinement, not a fix for §6.

The map is **not a calibrated probability**. A confidence of 0.5 does not mean
a 50% chance the pixel is fat. Use it for relative loss weighting only.

*Caution on sampling:* an early 4-slide pilot put fat-free unanimity at 3.2%,
implying an 18:1 ratio. The full 51-slide measurement gives 19.3% and 3.0:1.
The pilot was badly optimistic; the full-cohort numbers above are the ones to
cite.

## 14. Vascular space is in the denominator, which both scoring systems exclude

`fat_fraction` divides accepted droplet area by `tissue_area_um2` — the tissue
mask. Vessel and sinusoidal lumen sit inside that mask, so they are excluded
from the numerator and **kept in the denominator**. Every vein therefore dilutes
the reported fat fraction, and dilutes it more in vessel-rich tissue than in
parenchyma. Both scoring systems evaluate "only hepatocyte sheets while
excluding vascular and portal structures"
(`docs/STEATOSIS_WHAT_IS_MISSED.md:45`); this pipeline applies that rule to the
numerator and has never applied it to the denominator.

**Measured, 14 MASH + 37 CCl4, 60 tiles each** (2026-09-21,
`mashpath.labelview.denominator`, raw in `outputs/denominator/`). Reported as a
ladder because the obvious correction is not valid — see below:

| denominator | MASH | vs shipped | CCl4 floor | vs shipped |
| --- | --- | --- | --- | --- |
| tissue mask (**shipped**) | 10.791% | — | 0.202% | — |
| minus erythrocyte-positive | 10.822% | +0.3% | 0.204% | +1.2% |
| also minus large irregular | 10.856% | +0.6% | 0.205% | +1.9% |
| minus the whole vessel layer (**upper bound**) | 10.899% | +1.0% | 0.208% | +3.2% |

**The effect is bounded at +1.0% relative on MASH and it is not worth having.**
The floor rises proportionally faster than the signal (+3.2% against +1.0%), so
the cohort separation slightly *degrades*: 53.4:1 → 52.4:1. Ranking is
untouched — Spearman ρ = 1.0000 and **0 of 14** MASH slides change position
under every rung, so no cohort claim in this repo depends on it.

**Why there is no correction to ship, only a bound.** `-amber` is an upper
bound, not a proposal: a visual audit of the vessel layer found that it also
holds real macrovesicular fat — on R25-264-1 x10752 y12288 a cluster of plainly
fat droplets is drawn amber, 15.91% of that tile. Subtracting the layer removes
fat-bearing area from the base, and that fat is not in the numerator either.

And the conservative rung cannot be tightened into a real correction, because
**`erythrocyte_fraction` does not measure vessel area.** It is the mean of the
erythrocyte mask over a component's own pixels, and the component is a *white*
object — red cells are not white, so the white component is the plasma threading
*between* them. A clean central vein reads 0.00% because it is washed clear of
blood; a vein visibly packed with erythrocytes reads 0.64% against 9.70% of
vessel area. The rule fires only where red pixels fall inside the thresholded
white region, which is enough to *reject* a component and useless for measuring
how much space it occupies.

**Consequence:** excluding vascular space from the denominator needs a vessel
segmentation, not a per-component evidence flag. Until there is one, the
deviation from the scoring standard stands, bounded at +1.0% relative, with
ranking provably unaffected. State it; do not correct it.

**Earlier per-tile figures overstated this.** Three gallery tiles gave +11% to
+28% relative. Gallery tiles reserve slots for the highest-vessel tiles on each
slide (`labelview/export.py`), so they are extreme by construction — the
slide-level bound is 10–25× smaller. A per-tile number from a stratified gallery
is not an estimate of anything.

---

## 15. One staining batch has lung on every slide, counted as liver

**Found 2026-10-05** by the zonation vessel audit
([docs/STEATOSIS_ZONATION.md](docs/STEATOSIS_ZONATION.md)). On
`R25-223-15_HE` the detector called 648 "central veins", against 50-150 on
other slides. The gallery showed alveolar air spaces and bronchioles: the
slide carries **two lung lobes beside the liver**. A thumbnail sheet of the
whole `2025-07-09_Evelyn_HE` batch shows the same on **all 23 slides**, at
roughly a quarter to a third of the tissue. Six random slides from each of the
other eight batches show liver only.

Nothing in the pipeline knows which organ it is looking at. The tissue mask
is a saturation threshold, so lung is tissue, and every number for this batch
carries it:

- **fat fraction**: lung sits in the denominator, so Evelyn reads low. Its
  1.22% batch mean, the lowest positive batch in `STEATOSIS_TRAINING.md` §1,
  is diluted by an unknown but large factor;
- **cohort derivation**: "under 1% exported fat = negative" was applied to
  diluted numbers, so some Evelyn slides may be labelled negative because of
  lung area rather than an absence of fat;
- **`dataset_v2` and the U-Net folds**: lung tiles were exported as liver
  tiles with mostly empty labels, and the Evelyn fold scored them as liver.

Not yet fixed. The fix is a per-slide organ mask, either a hand-drawn region
per slide (23 slides, minutes each) or a liver/lung tile classifier (alveolar
texture is very different from hepatocyte plates). Until then, quote Evelyn
numbers as lower bounds, or leave the batch out.

## What the design does support

- **Relative ranking** of slides by macrovesicular steatosis burden, with
  perfect cohort-level separation that survives held-out validation.
- **Specificity**: a measured false-positive rate on tissue known to be
  fat-free (0.17% mean, worst slide 0.44%).
- **Confidence-weighted weak supervision**: labels plus an explicit per-pixel
  uncertainty signal (modest but measurable, §13), rather than pseudo-labels
  presented as ground truth.
- **Reproducibility**: every output directory carries the resolved config,
  seeds, package versions and git state (`steatosis/provenance.py`).

## Priority order for removing these limitations

1. Annotate the 40-tile package → removes §1, quantifies §2 and §6. **Still the
   gate on every accuracy claim, and still unsent** — `outputs/annotation_set_v1/`
   has been ready since 2026-08-06 (40 tiles, prefilled masks, written criteria,
   44 MB, an hour or two of a pathologist's time).
2. **The diet and cohort key for the 182 slides that have none** → would turn
   §1's 4-animal diet validation into a ~30-animal one, confirm §3's CCl4 design,
   and settle whether `2025-04-29`'s 23 sub-1% slides are untreated controls or a
   detector failure. Costs an email. Promoted above the pixel work because
   2026-08-29 made it worth several times what it was.
3. Pathologist steatosis grades (NAS 0–3) per animal → orthogonal validation of
   §1 without pixel work.
4. Watershed separation → removes §7.
5. ~~More biological replicates~~ → **done 2026-08-29**, 51 slides → 259, see §4.

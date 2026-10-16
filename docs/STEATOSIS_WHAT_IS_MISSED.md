# What the pseudo-label leaves out, and whether it matters

Prompted by looking at `share/labelview` and seeing large amounts of obviously
white, obviously round material that the label does not claim. Three different
things are being left out and they have three different verdicts, so they have
to be argued separately. Lumping them together as "we miss fat" is wrong in one
direction and complacent in another.

Measured over 3 MASH and 3 CCl4 slides, 120 tiles each, `configs/tuned.yaml` +
`configs/vessel.yaml`, area as a fraction of tissue:

| layer | MASH | CCl4 (fat-free) | MASH : CCl4 | verdict |
| --- | --- | --- | --- | --- |
| **macro** — the label | 14.03% | 0.25% | **55.7 : 1** | working |
| **shape-rejected** (grey) | **9.09%** | 1.64% | 5.5 : 1 | **a real problem** |
| **micro** (cyan) | 1.94% | 1.80% | 1.1 : 1 | not measurable; exclude |
| **vessel / lumen** (amber) | 0.85% | 3.17% | 0.27 : 1 | working as designed |
| below every floor | 0.005% | 0.005% | — | irrelevant |

The ratio column is the whole argument. A layer that is real fat must be far
more common in MASH than in a fibrosis model with no steatosis. `macro` is
56:1. `vessel` is *inverted* at 0.27:1 — three times more common in fat-free
tissue, which is exactly what a working vessel detector looks like. `micro` is
1.1:1, i.e. indistinguishable. `shape` is 5.5:1, which is the problem.

## 1. The amber layer is fine — and is over-represented in the gallery

The big amber blobs are visually dominant and easy to mistake for discarded
fat. They are not. Decomposing why each amber component was called vascular:

| why | MASH area | CCl4 area |
| --- | --- | --- |
| contains erythrocytes | 0.298% | 1.591% |
| too large to be a droplet | 0.491% | 1.538% |
| floods into a lumen | 0.056% | 0.028% |
| fused to a lumen | 0.005% | 0.008% |

Only **10% of the amber area in MASH** is round, convex and free of red cells —
i.e. could plausibly be confluent fat rather than a space — and that subset is
**0.081% of tissue**. Against a 14% label that is nothing. In CCl4 the fat-like
fraction is 6%. The rest is irregular, blood-filled, or larger than any single
hepatocyte could be: the `too_large` components have median circularity 0.24 in
MASH and a median diameter of 65 µm, against a hepatocyte diameter of 20–30 µm.

Both scoring systems explicitly exclude this material: the rodent NAFLD system
evaluates "only hepatocyte sheets while excluding vascular and portal
structures".

**One caveat about the gallery itself.** `mashpath/labelview/export.py`
deliberately reserves up to 3 of each slide's tiles for the *highest vessel
area* on the slide, so that the amber layer is demonstrable at all. Those tiles
are not representative by construction. A tile that is half amber is in the
gallery because it is extreme, not because it is typical.

## 2. The micro band is not microvesicular steatosis, and cannot be measured

Excluding it is the right call, but **not for the reason it is tempting to give
Dongdong.** Two things are true and they point opposite ways.

**The measurement argument (holds).** The band reads 1.94% on MASH and 1.80% on
fat-free CCl4 — a ratio of 1.1:1. Whatever is in there, it is not differentially
present in steatotic tissue, so it cannot contribute signal. It is dominated by
sinusoidal space, processing chatter and stain dropout. Excluding it from the
exported label is correct.

**The pathology argument (does NOT hold — do not use it).**

- The band is 3–40 µm², i.e. **2.0–7.1 µm in diameter**. True microvesicular
  steatosis is droplets **under 1 µm**, diffusely filling the cytoplasm and
  giving it a foamy appearance with a *central* nucleus. Nothing in this band is
  microvesicular steatosis by that definition. The class is misnamed.
- What is actually in that size range is largely **small-droplet macrovesicular
  steatosis** — "few and discrete fat vacuoles smaller than half of the cell
  that do not displace the nucleus". Sd-MaS counts as **macrovesicular** in both
  the human and rodent systems, and is clinically meaningful in its own right:
  donor livers with >15% Sd-MaS show reduced graft survival.
- The real pathological distinction is **nuclear displacement**, not droplet
  size: "the difference between macrovesicular and microvesicular steatosis was
  defined by whether the vacuoles displaced the nucleus to the side or not."
  The detector never looks at the nucleus. It thresholds white area and filters
  on shape, so its macro/micro split at 40 µm² is not the same quantity a
  pathologist means by those words in either system.
- **This is a mouse study, and the rodent system scores microvesicular
  steatosis separately, 0–3, as a component of the total 0–9 score.** So the
  human-biopsy defence — "the NAS steatosis grade counts macrovesicular only,
  microvesicular is recorded separately" — is true of Kleiner but does *not*
  license dropping it here.

**What to say:** "we do not report that band because it reads 1.9% in MASH and
1.8% in fat-free control — we cannot separate small fat droplets from
sinusoidal space at that size, so we report macrovesicular only and say so."
That is honest and defensible. "Pathologists don't count it" is not.

**Done (2026-09-21).** The viewer no longer calls the layer "Microvesicular";
it is **"Small white objects (3–40 µm²)"**, with the note above attached. The
label was the part of this that could actively mislead — a pathologist reading
"Microvesicular · 128" on a tile concludes we measured microvesicular
steatosis and found a lot of it. The internal `MICRO` constant is unchanged
(renaming it would break stored CSVs); `LIMITATIONS.md` §9 records the split
between the naming error and the measurement argument.

## 3. The grey layer is a real problem

> **Corrected 2026-09-21 — the headline below is measured on three slides and
> overstates the cohort by roughly 2×.** Those three (R25-264-1, -11, -30) are
> among the highest-fat and highest-grey in the set; R25-264-1 alone carries
> the largest shape-rejected fraction of all 14 MASH slides. Re-measured on 40
> random tiles from each of 14 MASH and 37 CCl4 slides, same
> `tuned + vessel` config (`outputs/grey_census_baseline.csv`):
>
> | | this section (3 slides) | 14 slides, random |
> | --- | --- | --- |
> | MASH label | 14.03% | **9.58%** |
> | MASH grey | 9.09% | **4.92%** |
> | grey ÷ label | 0.65 | **0.51** |
>
> And under the shipping candidate `ws + vessel`, grey is **3.65%** against a
> **10.85%** label — **ratio 0.34**. The grey layer is about a third of the
> label, not two-thirds. Per-slide it ranges 0.86%–10.30%, a 12× spread, so any
> single-slide figure is close to meaningless.
>
> Everything below about *mechanism* stands. Only the magnitudes are inflated,
> and §4's "six sevenths" follows them down — see the note there.

**9.09% of MASH tissue is thrown away on shape, against a 14.03% label**, at a
MASH:CCl4 ratio of 5.5:1. Median component 94 µm² — 11 µm across, squarely
droplet-sized, not speckle. Subtracting the 1.64% CCl4 floor as a
non-fat baseline still leaves roughly 7.5 points of MASH-specific, droplet-sized,
round-enough-to-see material being discarded for having the wrong shape.

The mechanism is known and already written down in `configs/watershed.yaml`: in
dense tissue adjacent droplets threshold into one component, and since
`max_eccentricity` arrived a fused pair is rejected outright rather than merely
mis-sized. Enabling the watershed recovers part of it — on tile x7680 y13824 of
R25-264-1, fat goes 20.14% → 23.31% and grey 11.02% → 7.67% — so the watershed
is **part** of the answer and not all of it; `circularity_min` and
`solidity_min` are rejecting real droplets too.

### What "rejected on shape" actually means

A component lands in the grey layer when it **passed the size band** (40–2000
µm², so it is droplet-sized) and then failed one of three geometry gates, tested
in this order by `classify`:

| gate | what it measures | fails when |
| --- | --- | --- |
| `circularity_min` 0.55 | 4πA/P² — boundary *raggedness* | the outline is scalloped or lobed |
| `solidity_min` 0.85 | area ÷ convex-hull area — *concavity* | the outline has a waist or bay |
| `max_eccentricity` 0.80 | best-fit ellipse elongation | it is stretched |

Which gate fires, area-weighted, MASH — with each gate's MASH : CCl4 ratio,
the test of whether that gate is discarding fat or noise:

| firing gate | MASH | CCl4 | MASH : CCl4 |
| --- | --- | --- | --- |
| `low_circularity` | 7.43% | 1.16% | 6.4 : 1 |
| `elongated` | 1.06% | 0.18% | 6.0 : 1 |
| `low_solidity` | 0.60% | 0.31% | 1.95 : 1 |

All three fire far more often on steatotic tissue. Only `low_solidity` — at
1.95 : 1, the closest to no-signal — looks like it is mostly catching non-fat.

**The viewer now shows this split (2026-09-21).** The single grey "Rejected on
shape" layer was the largest thing on the page — 22.9% of tissue on a tile
carrying a 7.6% label — and one blanket over three gates answered "how much"
while hiding "why", which is the whole point of the gallery. It is now three
layers, coloured separately, with their total still shown as one row so the
headline number is not lost:

| layer | gate | colour |
| --- | --- | --- |
| Rejected: ragged edge | `circularity_min` | grey |
| Rejected: notched / fused | `solidity_min` | steel blue |
| Rejected: elongated | `max_eccentricity` | plum |

Press `s` to toggle all three together. Over the 20 MASH tiles in the gallery
the split reproduces the table above — ragged 8.92%, elongated 1.10%, notched
0.68% of tissue — i.e. **the grey layer is overwhelmingly a circularity
rejection**, and `low_solidity`, the one gate whose 1.95 : 1 says it is mostly
catching non-fat, is also the smallest. Comparing `share/labelview` against
`share/labelview_recommended` on the same tiles, the watershed moves ragged
8.92% → 4.62% while notched and elongated barely move, so what the splitter
actually fixes is *clusters whose fused outline destroys circularity*, not the
concavity the solidity gate is named for. (Gallery tiles are stratified toward
extremes — treat these as mechanism, not as cohort estimates; §4's survey over
14 + 37 slides is the number to quote.)

### Is the grey a perimeter artifact? No — tested and rejected (2026-09-21)

Worth ruling out explicitly, because it is the most plausible innocent
explanation and it would have had a *principled* fix rather than a gate
loosening. Circularity is 4πA/P², and P is notoriously inflated by the pixel
staircase of a thresholded boundary — so a genuinely round droplet whose rim
thresholds raggedly at grey ≥ 210 would score low for reasons that are about
the raster, not the biology. Fix the perimeter estimate and the fat comes back,
with no gate touched.

Measured on the 43 residual ragged components of R25-264-30 x24576 y13824
(watershed on, the worst dense tile in the gallery):

| measure | median | uses perimeter? |
| --- | --- | --- |
| circularity, raw | 0.43 | yes |
| circularity, `approxPolyDP`-simplified contour | 0.40 | yes, smoothed |
| roundness 4A/(π·major²) | 0.41 | **no** |
| solidity (area ÷ convex hull) | 0.75 | **no** |

Smoothing the contour moves circularity by −0.03 — the wrong way — and **1 of
43** components would pass all three gates with it, 0.37% of tissue against a
7.07% label. Two measures that never compute a perimeter agree with the two
that do.

The grey is not a raster artifact. It is irregular, multi-lobed clearing that
the watershed did not split, and this is a third independent line of evidence
for §4's conclusion that roughly six sevenths of it is unreachable by any
parameter in this detector. **Do not pursue contour smoothing.**

### Is it defensible? Not as an outcome

**The obvious hypothesis is wrong.** "These are real droplets whose edge is a
bit ragged, so loosen `circularity_min`" does not survive the arithmetic.
Lowering the circularity gate, with solidity and eccentricity still enforced:

| circularity gate | grey that becomes fat |
| --- | --- |
| 0.55 (shipped) | — |
| 0.45 | +0.561% of tissue |
| 0.35 | +0.693% |
| 0.25 | +0.698% |

It **plateaus at 0.7 points out of 9.09**, because ~92% of the grey also fails
solidity or eccentricity. This material is not round-with-a-rough-edge. It is
genuinely non-convex and elongated — which is the geometry of **several
droplets merged into one component**, not of one droplet.

Splitting the grey by *why* it failed makes this visible.
`figures/Fig_shape_rejection.png`, tile x10752 y23040 of R25-264-1:

| | as shipped | + watershed |
| --- | --- | --- |
| fat (accepted) | 7.60% | 11.53% |
| **concave — fused cluster** | **19.14%** | **13.01%** |
| ragged only (round, convex) | 2.54% | 3.00% |
| elongated | 1.18% | 2.56% |

Nineteen percent of that tile is concave clusters, and in the figure they are
unmistakable: grape-bunch outlines of four to eight adjacent droplets that
thresholded into one object. Calling that "not a droplet" is correct
per-component and wrong as a measurement — it is several droplets, and their
area is real fat.

**So: the rule is defensible, the outcome is not.** Each gate is individually
sensible and each is doing real work against the negative control. What is not
defensible is the *consequence*: on dense tissue the dominant failure mode is
confluence, and a filter that rejects a fused cluster discards every droplet in
it. The fix is to **split** the cluster, not to loosen the gates — which is
exactly what §4 measures, and why loosening tested badly there.

**The honest bound.** At 5.5 : 1 overall, roughly one part in five of the MASH
grey is the same material the CCl4 grey is made of, i.e. not fat. So "9.09% is
being discarded" should be read as "up to ~7.5 points of it is plausibly fat",
not as a correction to apply.

### Why this matters more than its size suggests

The loss is **not proportional to severity**, which is what makes it dangerous.
Per-tile, the grey area is roughly constant at 6–10% no matter how much fat the
tile has (Spearman ρ = −0.09 against the label):

| labelled fat | n tiles | mean label | mean grey | grey as % of candidate fat |
| --- | --- | --- | --- | --- |
| 0–5% | 16 | 3.17% | 8.15% | **72%** |
| 5–10% | 55 | 8.12% | 9.90% | 55% |
| 10–15% | 132 | 12.57% | 9.63% | 43% |
| 15–20% | 124 | 17.16% | 8.67% | 34% |
| 20–25% | 30 | 21.98% | 6.33% | 22% |

A near-constant absolute loss means the *proportional* loss is worst on the
mildest tissue, which inflates apparent fold-changes at the bottom of the range.
It also varies between animals with nearly identical reported fat:

| slide | label | label + grey | grey / label |
| --- | --- | --- | --- |
| R25-264-1 | 13.98% | 28.23% | 1.02 |
| R25-264-11 | 14.80% | 19.51% | 0.32 |
| R25-264-30 | 13.32% | 21.49% | 0.61 |

Three slides the pipeline calls 13.3 / 14.0 / 14.8 — a 1.5-point spread,
effectively a tie — carry discarded fractions differing by a factor of three.

### The worst-case separation is not grey-limited (2026-09-21)

`gate_sweep` calls the worst-case ratio — weakest MASH slide over worst control
slide — "the number that actually decides whether a cohort can be separated".
It is worth knowing which slides set it, and whether the grey layer is what
holds them back. Neither answer is the obvious one.

**The same two slides set it at every setting tested** — R25-264-36 (weakest
MASH) and R26-122-10_HE_79 (worst control), across stride 512 ± watershed and
stride 256 + ownership ± watershed. So the metric is not a lottery among
near-ties.

**R25-264-36 is weak because it genuinely has little fat, not because the gates
are eating it.** Its grey ÷ label is **0.25**, *below* the cohort's 0.34, and
random tiles show scattered discrete droplets in otherwise normal parenchyma
with 0.3–1.8% shape-rejected per tile. Compare R25-264-34, whose grey ÷ label
is **1.24** at almost identical fat (3.88% vs 3.73%) — the slide with by far
the worst gate tax is *not* the one that sets the worst case.

**And recovering the grey would make the worst case dramatically worse.**
Taking `label + grey` per slide as the upper bound:

| | now | if all grey were recovered |
| --- | --- | --- |
| weakest MASH | 3.73% | 4.65% |
| worst control | 0.655% | **3.448%** |
| **worst-case ratio** | **5.7** | **1.3** |

The control cohort has proportionally far more to gain from the bound than the
weakest MASH slide does. That is a sharper form of the argument below: it is
not merely that the bound "assumes every shape-rejected component is fat" — it
is that acting on the assumption would collapse the separation the whole
project rests on, from 5.7 : 1 to 1.3 : 1. Independent support for §4's
conclusion that most of the grey is not fat, and for the contour-smoothing test
above, which found the residual components genuinely irregular by three
measures that do not share an assumption.

**And the worst control slide is a hard case, not a bad section.**
R26-122-10_HE_79 sets the control end at every setting, and since iteration 6
found tear glass on it, the obvious suspicion was that the metric was reporting
how the section was cut. Measured against the other 36 controls
(`outputs/section_quality.csv`):

| measure | R26-122-10_HE_79 | rank | cohort median |
| --- | --- | --- | --- |
| glass (hole-fill bridged) | 1.327% | **31/37** | 1.885% |
| tissue fragments | 4 | 2/37 | 1 |
| section area | 70.3 mm² | 17/37 | 69.7 mm² |
| **false-positive rate** | **0.655%** | **1/37** | 0.178% |

It has **less** tear glass than most controls — below median — and is
unremarkable in size. Only fragmentation is elevated. And across all 37
controls **no section-quality measure predicts the false-positive rate**:
glass ρ = +0.20 (p = 0.23), fragments ρ = +0.16 (p = 0.34), area ρ = +0.10
(p = 0.55).

So the worst-case ratio is reporting **detector** behaviour, not slide quality,
and can be cited as such. The suspicion was reasonable and wrong: a mechanism
seen on one slide said nothing about whether that slide was an outlier for it.

**Consequence for priorities:** work on the shape gates cannot improve the
metric that decides separability, because the slide setting that metric is not
gate-limited. It would improve the *reported fat fraction* on slides like
R25-264-34. Those are different goals and should not be argued for with the
same number.

**How far this can be pushed, and how far it actually goes.** `label + grey`
is an upper bound, not a proposal: it assumes every shape-rejected component is
fat, which the 5.5 : 1 ratio says is false. Ranking the three slides by that
bound does reverse their order — but they were within 1.5 points of each other,
and §4 below measures what a *realizable* config change does instead. The
answer there is that ranking is preserved at ρ = 0.978. **Do not present the
bound as a prediction.**

This is also the same gap Liver-Quant independently found —
`docs/STEATOSIS_BASELINE_LIVERQUANT.md` §3 — reading 3.1 points higher than us
on MASH with the deficit concentrated in dense tissue. Two independent lines of
evidence, one external tool and one internal audit, point at the same filter.

## 4. Which gate settings actually help — measured, 14 MASH + 37 CCl4

`configs/watershed.yaml` raises the CCl4 floor, which is the test it sets
itself and fails. `configs/vessel.yaml` pushes the floor the other way. Nobody
had run them together. Run now over every local slide, 80 tiles each, 9 gate
combinations — `mashpath.labelview.gate_sweep`, full table in
`outputs/gate_sweep/summary.csv`:

| variant | MASH | CCl4 floor | mean ratio | worst ratio | Δ MASH | Δ floor |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` (tuned.yaml) | 9.574% | 0.173% | 55.3 | 8.1 | — | — |
| **`+vessel`** | 9.554% | **0.153%** | **62.5** | 8.1 | −0.02 | −0.020 |
| `+watershed` | 10.902% | 0.279% | 39.0 | 6.4 | +1.33 | +0.106 |
| **`+watershed +vessel`** | **10.844%** | 0.195% | 55.7 | 7.4 | **+1.27** | +0.022 |
| `+ws +vessel +circ .45` | 11.039% | 0.203% | 54.5 | 7.2 | +1.47 | +0.030 |
| `+ws +vessel +sol .80` | 11.093% | 0.215% | 51.5 | 6.4 | +1.52 | +0.042 |
| `+ws +vessel +ecc .85` | 11.261% | 0.253% | 44.5 | 6.2 | +1.69 | +0.080 |
| `+ws +vessel +circ +sol` | 11.562% | 0.235% | 49.1 | 5.8 | +1.99 | +0.062 |
| `+ws +vessel, all loose` | 12.122% | 0.318% | 38.1 | 4.7 | +2.55 | +0.145 |

Three conclusions, and one of them is a negative result worth as much as the
positives.

**The vessel rules pay for the watershed.** On its own the watershed costs
+0.106 pp of floor and drops the mean ratio from 55.3 to 39.0 — a clear
regression, exactly as `watershed.yaml` warned. Adding the vessel rules absorbs
almost all of it: +0.022 pp of floor and a mean ratio of 55.7, indistinguishable
from the 55.3 baseline, while keeping +1.27 pp of MASH signal (+13% relative).
The count of CCl4 slides reading over 0.4% is **2 at baseline, 6 with the
watershed alone, and back to 2 with the vessel rules on.**

The mechanism is why this works and why nobody would have guessed it from the
two configs separately: the watershed manufactures round components out of
sinusoidal and vascular space, and round-but-vascular is precisely the case the
lumen rules exist to catch. Each config is weak alone — `+vessel` by itself
moves the floor only 0.173 → 0.153, because `classify` runs the shape gates
first and a vessel is usually rejected on shape before the lumen rules are
consulted — and they are complementary together.

**`+vessel` on its own is free and should ship regardless.** It costs 0.02 pp of
MASH signal, which is noise, and buys the best mean separation in the table
(62.5 against 55.3). There is no argument against it.

**The lumen guard does not work either. Tested and rejected (2026-09-21).**
Prompted by the gallery rather than by a number: on R25-264-1 x10752 y12288 an
entire cluster of plainly macrovesicular droplets is drawn amber, and one of the
rejected components is 107 µm² at circularity 0.90, solidity 0.95, 11.7 µm
across, with no red cells in it. `fused_to_lumen` and `floods_to_lumen` judge a
component by its *neighbourhood* — that is how they reach a round vein, and it
is how they reject a droplet sitting beside confluent fat. `configs/lumen_guard.yaml`
lets direct evidence about the object override neighbourhood evidence.

| variant | MASH | CCl4 floor | mean ratio | marginal rate |
| --- | --- | --- | --- | --- |
| `ws+vessel` (reference) | 10.844% | 0.195% | **55.7** | — |
| `+guard700` | 10.848% | 0.196% | 55.5 | 4 : 1 |
| `+guard1400` | 10.848% | 0.197% | 55.2 | 2 : 1 |
| `+guard2000` | 10.848% | 0.198% | 54.9 | 1.3 : 1 |
| `+guard1400+circ.70` | 10.853% | 0.204% | 53.3 | 1 : 1 |

**+0.004 pp of MASH signal.** Against a measurement that already separates at
55 : 1, trading at 1–4 : 1 is a clear reject, and every variant lowers the mean
ratio.

Two things worth keeping from the negative result. **The area ceiling was never
the question** — 700 and 2000 give identical MASH to three decimals, so
`lumen_guard_circularity` at 0.80 is the binding constraint, not the size bound
this was swept for. And **the amber on that tile has four causes, not one**: of
its 15.02%, only 6.04% is a lumen rejection at all — 4.77% is `low_circularity`
drawn amber because the component also carries flood evidence, and 4.21% is a
single 58.7 µm `too_large` component that `classify` rejects on the size band
before the lumen branch is ever reached. The guard was aimed at one mechanism of
four. That 58.7 µm component is round (0.75), convex (0.96) and bloodless, and
whether it is confluent fat or a small vein is precisely the ambiguity §2 says
shape cannot settle.

The mislabel is real and the correction is not affordable. Say the second.

**`exclude_border` gives the best ratio in this entire document and must not be
adopted. (2026-09-21)**

| variant | MASH | CCl4 floor | mean ratio | worst ratio |
| --- | --- | --- | --- | --- |
| `ws+vessel` | 10.794% | 0.201% | 53.7 | 6.9 |
| **`ws+vessel+exclude_border`** | 9.353% | 0.135% | **69.4** | **8.5** |
| **`vessel+exclude_border`** | 8.168% | 0.106% | **76.8** | **9.2** |

Every metric this repo judges on improves, and by a wide margin — mean ratio
53.7 → 69.4, worst-case ratio 6.9 → 8.5. By the rule applied everywhere else in
this document, it is the clear winner. It is also wrong, and the reason is a
warning about the rule.

**What it removes, by cohort** — accepted components, 6 slides each:

| | border components | interior components | border share of accepted area |
| --- | --- | --- | --- |
| MASH | median 146 µm² (13.6 µm) | median 115 µm² (12.1 µm) | 13.0% |
| CCl4 | median **339 µm²** (20.8 µm), p90 **1603** | median 60 µm² (8.8 µm), p90 143 | **39.9%** |

On MASH the border-touching objects are **the same size as the interior ones**,
and their share of component *count* (11%) matches the 9% that pure geometry
predicts for a 12 µm droplet dropped at random in a 254 µm tile. They are
ordinary droplets that happen to lie on a tile edge. On CCl4 they are 5.6×
larger by median and 11× at p90 — cropped vessels, exactly the object that
makes `ws+vessel` manufacture 3.24% fat on a fat-free tile.

So one flag does two different things: a genuine correction on the control
cohort, and a **systematic 13% loss of real signal** on the disease cohort. The
ratio improves because the cohorts differ, not because the measurement got
better. *A method that measures only the interior of each tile and reports a
better ratio has not become more accurate; it has discarded area in a way that
happens to flatter the metric.*

**Two better routes, neither of which costs signal.**

1. **Gate the rule on size.** CCl4 border false positives are median 339 µm²
   with p90 1603; MASH border droplets are median 146 µm². Rejecting
   border-touching components only *above* roughly 400 µm² would take most of
   the false-positive area and little of the signal. Cheap to test, not yet
   tested — do not quote it until it is.
2. **Overlapping tiles plus an ownership rule.** *Corrected 2026-09-21: this
   item originally said `--stride` alone was the fix and "needs no new rule at
   all". It does need one.* `iter_tiles` emits overlapping tiles but nothing
   deduplicates them, so stride 256 scores every interior pixel four times and
   leaves the border-touching share **unchanged at 12–13%** — a silent failure,
   since the fat fraction is preserved while the clipping is not fixed.

   Adding centroid ownership — each tile owns its central `stride × stride`
   box, a component counts only if its centroid lands there — drives
   border-touching to **0%** and, on two deliberately-chosen windows, raises
   MASH fat 15.381% → 15.815% while dropping a CCl4 window's false positive
   0.365% → 0.149%. Signal up *and* floor down, which is the opposite of
   `exclude_border` and the only such result in this audit. Full detail and the
   caveats in `LIMITATIONS.md` §8; not implemented, not swept, and those two
   windows are not cohort estimates.

**The general warning.** This is the second place in this audit where the
standing "judge on the ratio" rule gives the wrong answer — the other is
`LIMITATIONS.md` §10, where the ratio says keep a known bias. The rule is sound
for *optional* changes competing on equal terms. It fails when a change alters
what is being measured rather than how well: there, the ratio can be improved by
measuring less, or worsened by removing a bias. Check which kind of change is on
the table before letting the number decide.

**Loosening the shape gates does not work. Tested and rejected.** Every
relaxation buys MASH signal and loses more in specificity: `circ .45` costs 1.2
points of mean ratio, `sol .80` costs 4.2, `ecc .85` costs 11.2, and all three
together drop the worst-case ratio from 7.4 to 4.7. The recommendation to sweep
these, made earlier in this document's history, is now answered: no.

**Splitting harder does not work either.** The watershed leaves most clusters
intact — on the tile above, concave-rejected area only falls 19.1% → 13.0% — so
the obvious follow-up is a shallower `watershed_min_depth_um`, which decides how
deep a notch must be before `h_maxima` calls one blob two. Sweeping it
(`outputs/gate_sweep_depth/`) is monotonic in the wrong direction:

| depth (µm) | MASH | CCl4 floor | mean ratio | worst ratio |
| --- | --- | --- | --- | --- |
| **1.5 (shipped)** | 10.844% | 0.195% | **55.7** | **7.4** |
| 1.0 | 11.187% | 0.223% | 50.2 | 6.4 |
| 0.75 | 11.369% | 0.244% | 46.6 | 6.0 |
| 0.5 | 11.580% | 0.276% | 41.9 | 5.7 |
| 0.25 | 11.898% | 0.334% | 35.6 | 5.3 |

Lowering the floor on what is offered to the watershed
(`watershed_min_area_um2` 80 → 60) adds nothing over depth 0.5 alone.

**The clean way to state all of this** is as a rate: the baseline already
separates the cohorts at 55 : 1, so any change that buys MASH signal by
spending false-positive floor must trade at better than 55 : 1 or it makes the
measurement worse. Marginal rates:

| step | MASH gained | floor spent | rate | |
| --- | --- | --- | --- | --- |
| baseline → ws+vessel | +1.270 pp | +0.022 pp | **57.7 : 1** | improves |
| → depth 1.0 | +0.343 pp | +0.028 pp | 12.2 : 1 | degrades |
| → depth 0.75 | +0.182 pp | +0.021 pp | 8.7 : 1 | degrades |
| → depth 0.5 | +0.211 pp | +0.032 pp | 6.6 : 1 | degrades |
| → depth 0.25 | +0.318 pp | +0.058 pp | 5.5 : 1 | degrades |

**Exactly one available move beats the baseline rate, and it is the one being
recommended.** Everything else — looser gates, shallower splitting, a lower
splitting floor — trades at 5–12 : 1, five to ten times worse than the
measurement already achieves. The shipped `watershed_min_depth_um` of 1.5 is at
its optimum and should not be touched.

**The sobering part.** The watershed recovers 1.33 pp of the 9.09 pp of grey,
and nothing else recovers any of it at an acceptable price. **Roughly six
sevenths of the shape-rejected area is not reachable by any parameter in this
detector** — not the shape gates, not the splitter, not the splitting floor.

> **Corrected 2026-09-21.** The 9.09 pp denominator is a three-slide figure;
> see the note at the head of §3. On 14 MASH slides, 40 random tiles each, the
> watershed takes grey from **4.92% → 3.65%** and adds **+1.27 pp** of label —
> so it recovers **26% of the grey, not 15%**, and what remains unreachable is
> **about three quarters, not six sevenths.**
>
> Two details the coarser figure hid. The watershed removes **1.49 pp of
> `ragged`** but total grey falls only 1.27 pp, because `notched` (+0.07) and
> `elongated` (+0.15) *rise* — splitting manufactures some new irregular
> fragments even as it fixes others. And `ragged` alone is **64%** of the
> remaining grey under `ws+vessel`, so the unreachable residue is
> overwhelmingly a circularity rejection, consistent with the contour-smoothing
> test above.
>
> The conclusion is unchanged in kind and smaller in size: most of the grey is
> still beyond any parameter here, and still needs a reference segmentation to
> resolve.

**The loss is broad, not concentrated — which decides the remedy.** Measured
per tile on random sampling, `ws+vessel`:

| | MASH | CCl4 |
| --- | --- | --- |
| tiles with any shape rejection | **100%** | 91% |
| median grey per tile | 2.97% | 0.46% |
| p90 / max | 7.46% / 18.57% | 2.64% / 15.12% |
| top 10% of tiles carry | 29% of grey | 40% of grey |

Contrast the watershed's *cost*, where the top 10% of control tiles carry
**100%** of the floor increase. That is a find-and-fix problem. This is not:
every MASH tile pays, the median tile pays 2.97%, and no small set of fields
dominates. A broad tax points at the gate rather than at the cases — and §4
has already measured that loosening the gates trades at 5–12:1 against a
55:1 baseline. Both routes are now closed by measurement.
Either most of it is not fat, or it is fat that shape alone cannot separate
from non-fat. No sweep can tell those apart; only a reference segmentation can.
That is now the binding constraint on the whole measurement.

### Does the watershed still earn its place once ownership is on? (2026-09-21)

Tile ownership (`LIMITATIONS.md` §8) removes border-cropped objects, and the
watershed's single worst false positive was exactly that — a vascular space
clipped by a tile edge, split, and accepted, turning a fat-free tile from 0.00%
to 3.24%. So part of the +1.27 pp credited to the watershed might belong to a
fix now applied anyway. Measured four ways, 14 MASH + 37 CCl4:

| variant | MASH | CCl4 floor | ratio | worst ratio | border |
| --- | --- | --- | --- | --- | --- |
| stride 512 | 9.579% | 0.161% | 59.4 | 6.2 | 13% |
| stride 512 + ws | 10.847% | 0.197% | 55.0 | 5.7 | 12% |
| stride 256 + ownership | 9.893% | **0.126%** | **78.5** | **8.5** | 0% |
| stride 256 + ownership + ws | **11.293%** | 0.156% | 72.5 | 6.7 | 0% |

**The hypothesis was wrong, and precisely so.** On the tile that prompted it,
ownership removes the false positive completely — with the watershed still on,
that window reads 0.149% either way, against 0.365% at stride 512 + ws. But
cohort-wide the watershed's floor cost falls only +0.036 → +0.030 pp. Border-
cropped vessels were a *small share* of its total cost; the rest is
over-splitting elsewhere. A real mechanism, correctly identified, and a minor
contributor.

**Ownership and the watershed are independent.** Ownership improves the ratio
by ~32% whether the watershed is on (55.0 → 72.5) or off (59.4 → 78.5), and
takes border-touching to 0% in both. Nothing here argues for coupling them.

**But ownership makes the watershed harder to justify, not easier.** Its
marginal rate improves — +1.268/+0.036 = 35:1 becomes +1.400/+0.030 = **47:1**
— yet the bar it has to clear, the ratio without it, rises further: 59.4 → 78.5.
The watershed degraded the ratio before (59.4 → 55.0) and degrades it by more
after (78.5 → 72.5).

**Do not settle this on the ratio alone.** Running without the watershed is not
a neutral choice: fused droplets are then systematically rejected, which is the
grey layer §3 is about, and it is a known under-measurement of the numerator.
The ratio rewards measuring less — the failure mode recorded at
`LIMITATIONS.md` §10 and §8. The discriminator that survives those cases is
*which direction the disease cohort moves*, and the watershed moves MASH **up**
by 1.4 pp, which is the honest direction.

The defensible statement: **ownership should be adopted on its own merits and
does not depend on the watershed decision; the watershed remains a genuine
judgment between separation and completeness, with better numbers now on both
sides of it.**

### The watershed as a distribution, not a mean (2026-09-21)

`+1.27 pp` is a mean, and a mean is the wrong summary for an intervention that
does nothing to most tiles. Per tile, both arms scored on identical tissue with
the lumen evidence on in each — `mashpath.labelview.tile_delta`, 560 MASH and
1,480 CCl4 tiles, raw in `outputs/tile_delta/`:

| | MASH | CCl4 |
| --- | --- | --- |
| tiles that move at all | **77%** | **10%** |
| median Δ | +0.462 pp | +0.000 pp |
| p90 Δ | +3.763 pp | +0.000 pp |
| max Δ | +14.037 pp | +3.333 pp |
| top 10% of tiles carry | 44% of the gain | **100%** of the gain |
| tiles that move *down* | 49 | 10 |

**The cost is far more concentrated than the benefit.** The watershed touches
77% of MASH tiles and 10% of CCl4 tiles, and the entire floor increase comes
from the top 10% of control tiles — 88% of it from the top 5%. The benefit is
broad; the cost is a handful of fields.

**Relative gain is flat above 5% baseline fat, which the two hand-picked tiles
hid.** By baseline fat band:

| baseline fat | n | Δ pp | Δ relative |
| --- | --- | --- | --- |
| <1% | 11 | +0.231 | +46.1% |
| 1–5% | 143 | +0.169 | +5.0% |
| 5–10% | 168 | +0.909 | +12.4% |
| 10–20% | 216 | +2.161 | +14.9% |
| >20% | 22 | +2.734 | +12.0% |

Absolute gain rises with density; **relative gain plateaus at 12–15%** and does
not keep climbing. The earlier per-tile observations of +31% and +148% were
outliers *within their own density bands* (the +148% tile sits in the 1–5%
band, which averages +5.0%), not evidence that dense tiles gain more in
proportion. A roughly uniform relative scaling is also the simplest explanation
for ranking surviving at ρ = 0.978.

**What the worst control tile looks like.** R26-122-13_HE_83 x20992 y14336 goes
from **0.00% to 3.24%** — a fat-free tile acquiring 3.24% fat. Rendering it: a
vascular space crossing the tile edge is cropped by the boundary into a partial
object, the watershed splits it once more, and both fragments (1440 µm² at
circularity 0.59, 644 µm² at 0.80) pass every gate. Both `touches_border`.
Neither carries erythrocyte evidence — the visible red cell sits *outside* the
white component, for the reason in `LIMITATIONS.md` §14.

This is exactly the failure `configs/watershed.yaml` warns about in its own
header. It is now localised: **border-cropped vascular space**, not
over-splitting of droplets in general.

**For the 9-batch confirmation run:** report the distribution, not the mean.
The numbers to carry forward are *77% of MASH tiles move* and *the whole floor
cost sits in 5–10% of control tiles* — if the second does not reproduce on a
new staining run, the watershed's cost is batch-specific rather than
methodological, and that is a different decision.

**Ranking is preserved.** Adopting `ws+vessel` moves per-slide fat by between
+1% and +29% relative, so the change is genuinely non-uniform — but across the
14 MASH slides Spearman ρ = 0.978 (p = 1.6e-9). Only 4 of 14 slides move at
all, never more than 2 places, and only among slides within 0.6 pp of each
other. The earlier concern that a non-uniform correction would scramble animal
ranking is real in principle and small in practice.

## What to do

1. **Turn on `configs/vessel.yaml` now.** Free specificity, no signal cost.
2. **Adopt `configs/watershed.yaml` + `configs/vessel.yaml` together**, never
   the watershed alone. +13% relative MASH signal, mean separation held,
   slide-level floor unchanged, ranking preserved at ρ = 0.978. The one real
   cost is worst-case ratio 8.1 → 7.4.
   ```bash
   --config configs/tuned.yaml --config configs/watershed.yaml --config configs/vessel.yaml
   ```
3. **Confirm on the 9 staining batches before it ships.** Everything above is
   two cohorts from one staining run; `LIMITATIONS.md` §11 is about precisely
   this class of result failing on a run it was not tuned on, and the
   erythrocyte test reads colour, so it is the component most at risk.
4. **Do not loosen the shape gates.** Measured, §4.
5. **Annotate the grey layer.** `outputs/annotation_set_v1/` is the existing
   pathologist package. The question is specifically "of the grey components,
   what fraction are fat" — the one number that would convert "9.09% of tissue
   is discarded" into "we under-report by X", and the only remaining way to
   reach the six sevenths the gates cannot.
6. **Do not present the current number as a measurement of steatosis without
   the caveat.** It measures *round, isolated, 40–2000 µm² white objects* — a
   defensible proxy, biased low in dense tissue, and not the same quantity as a
   pathologist's macrovesicular grade.

## Sources

- Kleiner et al., *Design and validation of a histological scoring system for
  nonalcoholic fatty liver disease*, Hepatology 2005 —
  <https://pubmed.ncbi.nlm.nih.gov/15915461/>
- Liang et al., *Establishment of a general NAFLD scoring system for rodent
  models and comparison to human liver pathology*, PLOS One 2014 —
  <https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0115922>
  (rodent system: macrovesicular **and** microvesicular scored separately, 0–3
  each, into a 0–9 total; macro/micro defined by nuclear displacement;
  evaluation excludes vascular and portal structures)
- *Non-alcoholic fatty liver disease: the pathologist's perspective*, Clin Mol
  Hepatol 2023 — <https://www.e-cmh.org/journal/view.php?doi=10.3350/cmh.2022.0329>
  (NAS steatosis grade applies to macrovesicular only; microvesicular =
  numerous tiny droplets with a central nucleus)
- Cesaretti et al., *Donor small-droplet macrovesicular steatosis affects liver
  transplant outcome in HCV-negative recipients*, 2019 —
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6521523/> (Sd-MaS definition and
  its separation from true microvesicular steatosis)

## Reproducing

Every table above comes from one command; the per-component and per-tile CSVs
it writes are in `outputs/label_audit/` so further questions can be asked
without re-reading the slides.

```bash
.venv/bin/python -m mashpath.labelview.audit \
    --mash data/R25-264_MASH_HE/R25-264-1.svs \
    --mash data/R25-264_MASH_HE/R25-264-11.svs \
    --mash data/R25-264_MASH_HE/R25-264-30.svs \
    --control data/2026-04-20_CCl4_HE/R26-122-1_HE_70.svs \
    --control data/2026-04-20_CCl4_HE/R26-122-10_HE_79.svs \
    --control data/2026-04-20_CCl4_HE/R26-122-12_HE_81.svs \
    --config configs/tuned.yaml --config configs/vessel.yaml \
    --tiles 120 --out outputs/label_audit
```

The visual counterpart is `mashpath.labelview.export`, which writes the
browsable gallery these numbers were prompted by.

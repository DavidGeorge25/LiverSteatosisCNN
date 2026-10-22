# Large-droplet, small-droplet and microvesicular steatosis, and where each one sits in the lobule

Design record for `mashpath/features/steatosis/subtype.py`, `configs/subtype.yaml`
and `tests/test_subtype.py`, written 2026-10-16 in response to Dongdong:

> I think it is important to distinguish between macrovesicular and
> microvesicular steatosis and to quantify their respective zonal
> distributions if that is possible.

This follows docs/STEATOSIS_ZONATION.md, which established that macro fat is
panlobular and that the old `MICRO` class is not microvesicular steatosis. It
does two new things: it splits the macro fat the detector already finds into
the two kinds pathologists distinguish, and it tests whether microvesicular
change can be labelled from these images at all.

Evidence is in `outputs/subtypes/` (gitignored): the Fir survey
(`subtype_9batches_{base,ws}.{csv,npz,meta.json}`), the displacement table and
fit, the per-slide table, and the scripts that made every number and figure
below (`analyze.py`, `displacement.py`, `displacement_fit.py`, `micro_prep.py`,
`figures.py`). The micro calls are under
`outputs/hitl/rounds/r0_micro_feasibility/`.

---

## 1. Summary

The pathology has three classes, and only two of them can be measured here:

| class | definition | state | where in the lobule |
| --- | --- | --- | --- |
| **large-droplet macro (Ld-MaS)** | one vacuole larger than ~half the hepatocyte, nucleus pushed to the edge | **measured**: droplet ≥ 12 µm across. The cut is checked against nuclear displacement, which starts at 11.8 µm (95% CI 8.8–13.5) | **panlobular.** Core ratio 0.97 (IQR 0.86–1.06), 151 slides, 7 batches |
| **small-droplet macro (Sd-MaS)** | discrete vacuoles under half the cell, nucleus in place | **measured**: droplet 7.1–12 µm. Droplets under 7 µm are not counted (§6) | **panlobular.** Core ratio 1.02 (IQR 0.95–1.09) |
| **microvesicular** | foamy cytoplasm of sub-micron droplets, nucleus central | **not measurable**, by classical features (ZONATION §4) or by vision-model calls (§5) | **unknown**: needs pathologist tile calls |

- **About three quarters of macro fat area is Ld** (median 77%, 10th–90th
  percentile 63–86% per slide). Every batch is between 74% and 84%.
- **Ld and Sd do not differ zonally in any way that matters.** Over the
  cohort, Ld sits about 7% lower than Sd in the central half of the core,
  relative to the portal half. That is consistent (p = 7×10⁻⁵, 62% of slides
  in that direction, absent from the null map) but too small to read on any
  one slide, and it is in the **opposite** direction to the classic
  "Ld pericentral, Sd periportal" pattern. The classic pattern is not
  present in these mice.
- **The answer does not depend on the cut.** At every cut from 8 to 20 µm,
  both subtypes stay inside 0.93–1.03 and the Ld−Sd difference stays at
  −0.05 to −0.10 (log). The Ld share itself does depend on the cut: 96% of
  macro area at 8 µm, 38% at 20 µm.
- **Microvesicular cannot be labelled from these images by a vision model.**
  My blind calls track macro fat (Spearman ρ 0.81). Test-retest κ is 0.56 on
  none/focal/diffuse, with "focal" and "diffuse" swapping 8 times out of 18.
  At matched, near-zero macro fat, MASH tiles get **0 of 7** micro calls and
  CCl4 tiles **2 of 55**. That is the same failure as the three classical
  detectors: whatever I call "micro" is mostly Sd droplets and flocculent
  cytoplasm next to macro fat, and I cannot tell foam from glycogen at
  0.5 µm/px.

---

## 2. What the pathology distinction is, and the cut

Three definitions, which agree with each other and with
`STEATOSIS_WHAT_IS_MISSED.md` §2:

- **Ld-MaS:** a single vacuole larger than half the cell, displacing the nucleus.
- **Sd-MaS:** "few and discrete fat vacuoles smaller than half of the cell that
  do not displace the nucleus". Counted as **macro**vesicular in the
  donor-liver literature.
- **Microvesicular:** cytoplasm filled with droplets under 1 µm, foamy, with a
  central nucleus.

**One place the systems disagree, for the pathologist to settle.** The rodent
NAFLD score (Liang et al. 2014, the system LIMITATIONS.md §9 cites) separates
macro from micro by **nuclear position**. By that rule, Sd-MaS (discrete
vacuoles, nucleus not displaced) would be scored *micro*vesicular, not macro.
So what a mouse pathologist calls "micro" may be partly the Sd class measured
here. That is my reading of the paper, not something checked against it here,
and it decides which column of the table above answers Dongdong's question.

### The cut: half the hepatocyte, on diameter

`large_diameter_um: 12.0` (configs/subtype.yaml). The mouse hepatocyte on
these slides is **23.5 µm** across: median territory 433 µm², measured by the
ballooning watershed on R25-264-1 at upscale 2
(`features/ballooning/config.py`), inside the textbook 20–30 µm. Half of
that, read on diameter the way a pathologist judges "half the cell" by eye,
is 11.75 µm, and the stored histogram's nearest edge is 12 µm. Reading it on
area instead (half the cell's area) gives 16.6 µm. That is inside the
sensitivity band of §4 and changes nothing zonal.

### Checking the cut against nuclear displacement

Displacement is the criterion, and diameter stands in for it, so the stand-in
was tested (`outputs/subtypes/displacement.py`). Setup:

- **Slides and tiles:** 180 random fatty tiles (≥ 2% macro), from 9 slides in
  7 batches. They include **R25-264-1**, the dark slide where colour nucleus
  detectors produced hundreds of false nuclei (PSEUDOLABEL_AUDIT iteration 3).
- **Nuclei:** StarDist `2D_versatile_he` at upscale 2.
- **Call:** a droplet "displaces a nucleus" when a hepatocyte-sized nucleus
  (18–120 µm²) touches its rim (≤ 1.5 µm) and is flattened (minor/major
  ≤ 0.6), with its long axis along the rim (≥ 60° from the radius). That
  shape is a crescent.
- **Null:** the same droplet mask moved to a random spot over cytoplasm in the
  same tile. This measures how often a flat, tangent nucleus touches a disc of
  that size by chance.

![displacement](../figures/subtypes_displacement.png)

| diameter, µm | 7–9 | 9–12 | 12–14 | 14–16 | 16–18 | 18–20 | 20–25 | > 25 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| droplets | 1,102 | 1,082 | 429 | 381 | 352 | 274 | 500 | 304 |
| displaced nucleus, real | 0.7% | 1.4% | 2.3% | 3.1% | 6.5% | 8.8% | 11.6% | 17.4% |
| same disc, over cytoplasm | 0.4% | 0.9% | 1.4% | 1.1% | 1.2% | 1.5% | 1.3% | 2.7% |

Below about 12 µm, real droplets look like the null. Above it, displacement
rises steadily with size. A hinge fit (chance rate + slope × max(0, d − c),
maximum likelihood, tile-cluster bootstrap) puts the onset at
**c = 11.75 µm, 95% CI 8.75–13.5**. That is the half-cell cut, found
independently of it.

**What this does not show:**

- **Recall is low by construction.** Only 17% of the largest droplets get a
  crescent call. In a 4 µm section, the displaced nucleus is often in another
  plane, and StarDist misses compressed nuclei. The curve is a shape, not a
  per-droplet classifier. Per-droplet displacement is therefore **not** used
  as the classifier: at 2–17% recall it would mostly measure section geometry.
- **The onset varies by slide** (per-slide fits 8–20 µm). R25-264-13 and -33
  fit at 16 and 20 µm, on few events. The pooled fit is the one to quote.
- **R25-264-1 behaved.** StarDist did not misfire on the dark slide: 494
  droplets, an onset at 8 µm, and an Ld displacement rate (11.5%) at the top
  of the range. The iteration-3 problem was the colour detector, not the dark
  stain.

---

## 3. Method: zonation per subtype

`subtype.survey_slide` mirrors `survey.survey_slide`: the same seeded tiles,
the same ownership rule, the same `zone_map`. It adds one thing. For every
MACRO droplet it records area and count in a **diameter bin × axis bin**
histogram (17 diameter bins with integer edges from 8 to 18 µm, plus an
off-axis column). It does this for the real zone map, for the same map
rotated 180° against the tissue (the null of ZONATION §3), and for two random
halves of the tiles. With that histogram, any cut's core ratio is a sum over a
stored array, so §4's sensitivity analysis needed no second pass over the
slides. `tests/test_subtype.py` pins that the histogram, summed over
diameter, reproduces `core.zonation.tally_tile`'s own per-bin macro numbers
exactly.

**Run:**

- Fir, job 65420212, one exclusive CPU node, 32 workers, ~7 minutes per
  variant.
- All 260 slides, 150 tiles each (60 in the earlier zoned survey).
- `tuned + vessel + zonation`, and the same with `watershed`.
- Macro % agrees with the 60-tile survey at r = 0.998, and vessel counts
  match exactly.
- R26-122-14_HE does not open (LIMITATIONS §12).

**Analysis rules:**

- Slides: Evelyn excluded (lung, LIMITATIONS §15), and only slides with
  ≥ 1% macro fat and a zone map. That leaves **151**.
- Ratios: the core-bin ratio (mean density in axis bins 5–7 over bins 2–4)
  rather than three-zone ratios, as ZONATION §3b recommends.
- Per-subtype difference: log(core ratio Ld) − log(core ratio Sd), tested
  with a Wilcoxon signed-rank across slides.

---

## 4. Results

### Per batch (`tuned + vessel`, cut 12 µm)

| batch | n | macro % | Ld % | Sd % | Ld share | core ratio macro | core ratio **Ld** | core ratio **Sd** | log(Ld/Sd), median | slides Ld > Sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-03-07 Jaya | 24 | 3.4 | 2.7 | 1.1 | 75% | 1.00 | 1.00 | 1.03 | −0.15 | 29% |
| 2025-03-28 Celina (R22-354 NASH) | 4 | 10.2 | 7.9 | 2.3 | 77% | 1.03 | 1.05 | 0.96 | +0.10 | 4 / 4 |
| 2025-04-29 | 20 | 2.7 | 2.2 | 0.9 | 77% | 0.98 | 0.96 | 1.03 | −0.03 | 45% |
| 2025-08-25 (R25-264 MASH) | 35 | 8.9 | 7.2 | 1.5 | 77% | 0.97 | 0.96 | 1.05 | −0.08 | 31% |
| 2025-09-24 | 25 | 7.1 | 5.1 | 1.8 | 74% | 0.93 | 0.89 | 1.02 | −0.17 | 20% |
| 2025-11-14 | 14 | 8.4 | 7.1 | 1.4 | 84% | 1.02 | 1.02 | 1.03 | +0.06 | 57% |
| P273 Christina | 29 | 9.1 | 7.2 | 1.8 | 78% | 0.97 | 0.98 | 1.00 | −0.04 | 45% |
| **all** | **151** | 6.8 | 5.3 | 1.5 | 77% | **0.97** (0.90–1.06) | **0.97** (0.86–1.06) | **1.02** (0.95–1.09) | **−0.07** | 38% |
| *null map (rotated)* | 151 | | | | | | *1.00* | *1.02* | *+0.01* (p 0.58) | |

![batches](../figures/subtypes_batches.png)

### Median profile per subtype

Fat density in each axis bin relative to the slide's own mean, median over
151 slides, portal (0) to central (9):

```
macro  0.65  1.10  1.15  1.18  1.16  1.14  1.14  1.11  0.85  0.35
Ld     0.57  1.15  1.18  1.22  1.18  1.16  1.16  1.12  0.81  0.26
Sd     0.74  0.96  1.06  1.07  1.10  1.08  1.08  1.08  1.05  0.65
null   flat at 0.94–1.03 for both
```

![profiles](../figures/subtypes_profiles.png)

**Both subtypes are panlobular.** Across bins 1–7, each profile is flat to
within ±10%. Against the null they look like the macro profile did in
ZONATION §3: structure at the vessel walls, nothing in between.

**The one shape difference is at the walls, and it is probably method.** Sd
holds up closer to the central vein (bin 8: Sd 1.05, Ld 0.81) and closer to
the portal tract (bin 0: 0.74 against 0.57). Three possible causes:

- **Perivenular sparing of large droplets.** This would be biology.
- **Geometry.** A 7–12 µm droplet fits in the 1–2 hepatocyte rows against a
  vessel wall, and a 25 µm droplet has to sit farther in. A droplet's
  centroid, which assigns its bin, is therefore pushed away from the wall in
  proportion to its radius.
- **Detector rules.** Large droplets beside a lumen are more often rejected
  as `fused_to_lumen` / `floods_to_lumen`.

The second and third causes produce this pattern with no biology at all, so
**it is not reported as a finding**. The core ratio leaves these bins out for
exactly this reason.

### Tests

| | value | p |
| --- | --- | --- |
| Ld core ratio vs 1 | 0.97 | 0.002 |
| Sd core ratio vs 1 | 1.02 | 0.10 |
| log(Ld/Sd), real map | −0.071 | 7×10⁻⁵ |
| log(Ld/Sd), null map | +0.010 | 0.58 |
| split-half agreement of per-slide log(Ld/Sd) | r = 0.03 | — |
| split-half per-slide Ld core ratio, median abs diff | 0.17 | — |

Across the cohort, there is a reproducible shift of about 7%: Ld leans
periportal relative to Sd. On any one slide it is noise: the two halves of a
slide's own tiles agree at r = 0.03, and per-slide precision (±0.17) is more
than twice the effect. So:

- **"Ld and Sd have the same zonal distribution"** is supported, to within
  ~7%, with a cohort-level tilt *against* the classic pattern.
- **"Ld is pericentral and Sd periportal"** is not supported in any batch. The
  only batch medians leaning that way are R22-354 NASH (4 slides, +0.10) and
  2025-11-14 (+0.06, p 0.90).
- Portal/central swaps (ZONATION §2) pull every ratio towards 1. A true
  gradient could be larger than measured, but swaps cannot reverse its
  direction.

### Sensitivity to the cut (`outputs/subtypes/tables_base.json`)

| cut, µm | 8 | 10 | 12 | 14 | 16 | 18 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ld share of macro area | 96% | 87% | 77% | 68% | 58% | 48% | 38% |
| core ratio Ld | 0.97 | 0.97 | 0.97 | 0.95 | 0.93 | 0.93 | 0.93 |
| core ratio Sd | 1.02 | 1.03 | 1.02 | 1.01 | 1.01 | 1.00 | 1.00 |
| log(Ld/Sd) | −0.05 | −0.07 | −0.07 | −0.07 | −0.08 | −0.10 | −0.08 |

![sensitivity](../figures/subtypes_sensitivity.png)

**Other sensitivity checks** (`tables_*.json`), none of which moves the
conclusion:

- **Fat threshold.** Ld 0.96–0.97, Sd 1.02–1.03, difference −0.06 to −0.07
  at every macro floor from 0.5% to 5% (98–159 slides), and with ≥ 1% of
  each subtype required (113 slides).
- **Watershed** (fused droplets split, ~+1 point macro). Ld share 75%; Ld
  0.98, Sd 1.03, difference −0.07 (p 2×10⁻⁴), null +0.01.
- **Cut-free version.** The area-weighted mean droplet diameter is ~18.6 µm
  everywhere in the core. It is 0.28 µm smaller in the central core than in
  the portal core (p 10⁻⁴; null −0.15, p 0.31), which is the same tilt. Both
  ends shrink (15.8 µm at bin 0, 14.0 µm at bin 9), which is the same wall
  effect.

### R22-354, the batch with a known diet

All four NASH animals are panlobular for both subtypes (Ld 0.99–1.17, Sd
0.95–0.97), with 76–79% of fat as Ld. The chow animals carry 0.05–0.17% fat.
Their ratios run 0.35–7.5, which is noise on near-zero fat, as predicted.

### What the two subtypes look like

Native 0.5 µm/px crops, 128 µm field. The bottom row shows the detector's
macro droplets: blue Ld ≥ 12 µm, orange Sd.

![examples](../figures/subtypes_examples.png)

- **Panel 1:** Ld-dominant MASH. The large vacuoles fill their cells, and the
  nuclei are at the cell edge.
- **Panel 2:** Christina tile with 61% of macro area as Sd: many discrete
  4–10 µm vacuoles in otherwise dense cytoplasm, nuclei central.
- **Panel 3:** the tile I called "textbook foamy, diffuse micro". The
  detector finds one droplet. The flocculent clearing between droplets is
  exactly the material neither method can classify.
- **Panel 4:** fat-free CCl4 with glycogen-type perinuclear clearing. This is
  the confounder, and the detector correctly finds nothing.

---

## 5. Microvesicular: can a vision model label it?

**Setup (`outputs/subtypes/micro_prep.py`):**

- **Tiles:** 145, drawn by stratum from `outputs/dataset_v4_local`:
  - MASH (R25-264) at < 1.5% (20), 2–8% (15) and > 10% (15) macro;
  - 50 random CCl4;
  - 30 random from five other positive batches;
  - the ZONATION §4 confounders (the top bright-cytoplasm tiles at < 3%
    macro): 10 CCl4 and 5 MASH. The other 5 MASH confounder slides were not
    on local disk.
- **Blinding:** tiles were shuffled, renamed b001–b145 and written as 2×
  Lanczos upsamples, so 0.25 µm per screen pixel.
- **Calls:** I called each one micro ∈ {none, focal, diffuse}, with Ld/Sd
  presence and a confidence, before opening the key.
- **Retest:** 40 random tiles were re-copied as r01–r40 in a new order and
  re-called at the end of the session.

Calls are in the shared schema (`mashpath/hitl/schema.py`,
`reviewer_kind='model'`, `round='r0_micro_feasibility'`):

- `model_claude-opus-5.5_micro.jsonl`: 145 records;
- `model_claude-opus-5.5_micro_retest.jsonl`: 40 records, filed under a
  separate reviewer id so `schema.latest` does not let the retest supersede
  the first pass.

![micro](../figures/subtypes_micro_feasibility.png)

| | result |
| --- | --- |
| **test-retest, 3-way** | 29/40 agree, **κ = 0.56** (linear-weighted 0.61) |
| test-retest, any micro vs none | κ = 0.85 |
| where it fails | 8 of 18 first-pass "focal" became "diffuse"; that boundary is arbitrary |
| micro call vs tile macro fat | Spearman **ρ = 0.81**; called on 3% of tiles under 0.5% macro, 38% at 0.5–1.5%, 76% at 1.5–5%, 100% above 5% |
| **MASH vs CCl4, macro < 0.5%** | **MASH 0/7, CCl4 2/55**: no separation, and the wrong way |
| MASH vs CCl4, macro 0.3–1.5% | MASH 6/15, CCl4 0/5: not matched in practice (MASH median 0.93%, CCl4 0.66%), and the MASH tiles visibly carry Sd |
| confounder tiles | all 10 CCl4 called none; 3 of 5 MASH called focal or diffuse, at 1.6–2.9% macro |
| confidence | 1 (low) on 28 of 145; nearly every one is a "glycogen vs foam" note |

**The honest reading:**

1. **I cannot see sub-micron droplets.** A 1 µm droplet is two pixels at
   0.5 µm/px. Upsampling interpolates those pixels and adds no information.
   What I called "foamy" is cytoplasm with flocculent, cotton-like clearing
   and 1–3 µm vacuoles. That is the *Sd end of macro* plus texture, not
   resolved microvesicles.
2. **My calls are a macro-fat detector with extra noise.** Every tile above
   5% macro was called micro and almost none under 0.5%. That is the pattern
   the classical clump feature showed in ZONATION §4, which turned out to be
   a proxy for droplet edges.
3. **Blinding was imperfect by nature.** Visible macro droplets reveal a
   steatotic cohort, so a cohort contrast on fatty tiles is not a test. The
   matched-fat comparison is the test, and it shows nothing.
4. **The confounder is real, and I resolve it the same way every time,** not
   necessarily correctly. Glycogen-type perinuclear lacy clearing in CCl4 was
   reliably called "none". But a few MASH tiles with diffuse pale rarefied
   cytoplasm (b001, b057, b134, retest r35) were exactly the cases I flagged
   "glycogen vs foam", and I split them both ways.

**So there is no usable signal**, and a micro classifier trained on these
calls would learn macro fat. Deliverable 4 (a micro classifier) is therefore
not built. The plan in §7 is what to do once pathologist labels exist.

---

## 6. What is and is not established

**Established:**

- **Ld/Sd split.** The detector's macro fat splits into Ld and Sd by a cut that
  matches the half-cell definition. That cut agrees with where nuclear
  displacement begins (11.8 µm, CI 8.8–13.5), measured independently with
  StarDist against a null.
- **Ld share.** About 77% of macro fat area is Ld, stable across batches
  (74–84%) and robust to the watershed.
- **Zonation.** Both subtypes are panlobular across the lobule core in every
  batch, at every cut from 8 to 20 µm, and against a null map. The classic
  "Ld pericentral, Sd periportal" pattern is not present. There is a ~7%
  cohort-level tilt the other way, below per-slide precision.

**Provisional:**

- **Ld share depends on the cut** (38–96% across 8–20 µm). Quote 77% *with*
  the cut, never alone.
- **Sd is only the visible part of the class.** It is counted from 7.1 µm
  (the 40 µm² macro floor). Discrete vacuoles of 2–7 µm sit in the
  3–40 µm² band, which reads 1.1:1 MASH:CCl4 and cannot be separated from
  sinusoids (LIMITATIONS §9). Sd is therefore **under-counted**, and the Ld
  share is an upper bound.
- **Fused clusters.** Fused Sd clusters that pass the shape gates are counted
  as one large droplet, which inflates Ld. The ones that fail them are lost to
  the shape-rejected layer. The watershed variant moves the Ld share by only
  2 points.
- **The wall-bin difference** (Sd closer to vessel walls) has method
  explanations that have not been ruled out.
- **Vessel calls** carry the ZONATION §2 caveats: portal/central swaps on
  ~4 of 18 vessels on the worst slides, and 25–56% of tissue zoned.

**Needs pathologists:**

1. **Microvesicular, at all.** Tile calls none/focal/diffuse on ~150–300
   tiles, through the expert-in-the-loop app. Include CCl4 glycogen tiles and
   MASH tiles at matched low macro. The 145 blind tiles here
   (`outputs/subtypes/micro_feasibility/key.csv`, ids in the hitl round) are
   a ready starting set, and the model calls give an agreement baseline to
   beat. The schema already has `tile_calls.micro`.
2. **Which convention to use.** If the lab scores with the rodent system
   (Liang 2014), Sd may count as micro. The pathologist should say which
   column of §1 answers the question.
3. **Ld/Sd validation.** `tile_calls.macro_large_present` /
   `macro_small_present` on the same tiles, to check the 12 µm cut against
   eyes rather than StarDist.
4. **The wall bins.** Whether large droplets are genuinely spared around
   central veins.

---

## 7. If pathologist micro labels arrive: the classifier and its zonation

Not built, deliberately: §5 shows model labels would teach it macro fat.

- **Input:** the 512 px tile at level 0, plus the macro mask as a second input
  channel, so that macro fat is *given* to the model and not something it can
  learn as a shortcut.
- **Model:** a small head on the frozen U-Net encoder (`train/`), with
  3-way ordinal output (none < focal < diffuse).
- **Evaluation:**
  - leave-one-batch-out;
  - the gate is matched-macro AUC: MASH vs CCl4 within 0–0.5% macro;
  - agreement with the pathologist must beat my κ 0.56 baseline, and approach
    the pathologist's own test-retest, which would also need measuring.
- **Zonation:**
  - tile-level P(micro) is assigned to the tile's area by axis bin, through
    `ZoneMap.tile_bins` and the same `SizeAxisTally` columns used here;
  - it is reported as the core ratio of micro-positive area over the null
    map, like Ld/Sd;
  - a tile is 254 µm, a third of a porto-central length, so tile-level
    zonation is coarse. A sliding 128 µm window or a dense per-pixel head
    would be needed to read a gradient inside the core, and the decision
    between them should wait until the labels show whether micro is focal
    enough to matter.

---

## Figures

- `figures/subtypes_slide_summary.png`: **slide-ready**. Median profile per
  subtype, with the numbers and the measured / not-measured split.
- `figures/subtypes_examples.png`: **slide-ready**. Native-resolution Ld,
  Sd, "foamy" and glycogen examples with detector outlines.
- `figures/subtypes_displacement.png`: nuclear displacement against droplet
  diameter, real and null.
- `figures/subtypes_profiles.png`: real and null profiles with IQR.
- `figures/subtypes_batches.png`: per-slide core ratio by batch.
- `figures/subtypes_sensitivity.png`: core ratio and Ld share against the cut.
- `figures/subtypes_micro_feasibility.png`: micro calls against macro fat,
  and the retest matrix.

---

## 8. What the model reviewers called micro, rounds 1–2 (2026-10-22)

Section 5 answered the micro question with 145 blind tiles and one reviewer
read twice. The two correction rounds since then carry the same tile call on
a far larger set: every record of `r1_model` and `r2_model` could set
`tile_calls.micro ∈ {none, focal, diffuse}` (schema.py `TILE_CALLS`), and the
400 REFERENCE tiles of round 1 were read by two independent chunks
(`reference_A_*`, `reference_B_*`). `mashpath/hitl/microcalls.py` collects
those calls; `tests/test_microcalls.py` pins the dedupe rule, the Wilson
interval and the kappa. Output is in `outputs/hitl/microcalls/` (gitignored):
`tile_calls.csv`, `micro_by_batch.csv`, `micro_by_slide.csv`,
`reference_agreement.json`, `micro_vs_fat.csv`, `notes_vocabulary.csv`,
`summary.json`, and the montage below.

    .venv/bin/python -m mashpath.hitl.microcalls --rounds r1_model r2_model

**What was counted.** 3,600 reads of 3,200 tiles (round 1: 1,600 REFINE
tiles once and 400 REFERENCE tiles twice; round 2: 1,200 tiles once).
Within a chunk a re-submitted tile is superseded by its last record as a
whole (`schema.latest`): 28 such re-reads. `micro` is optional in the
protocol ("omit a key rather than guess") and was set on **2,581 reads
(72%)**. The omission is not random: 69–71% of round-1 reads of `quality:
ok` carry it and 91% of round-2's, but only 10–26% of reads called
`nonliver`, and 51–59% of reads at zero teacher fat against 82–84% above 5%.
Rates below are over the reads that carry the call, with the lower bound
(every uncalled read counted as `none`) given where it matters.

### Per batch

Fraction of called reads, both rounds pooled, Wilson 95% CI on
focal + diffuse. The random slice is round 2's `random` role only (180
tiles, uniform within batch, `select.py`): the one slice of either round
that is not fat-stratified or uncertainty-selected.

| batch | reads called | none | focal | diffuse | **focal + diffuse** | random slice (n) | Ld present | Sd present |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-03-07 Jaya | 346 | 17% | 42% | 42% | **84%** [79, 87] | 68% (19) | 64% | 87% |
| 2025-04-29 | 343 | 35% | 21% | 44% | **65%** [60, 70] | 44% (18) | 34% | 63% |
| 2025-07-09 Evelyn (lung, LIMITATIONS §15) | 164 | 83% | 11% | 6% | **17%** [12, 24] | 22% (18) | 0.5% | 8% |
| 2025-08-25 (R25-264 MASH) | 366 | 9% | 36% | 54% | **91%** [87, 93] | 100% (21) | 76% | 91% |
| 2025-09-24 (R22--063) | 411 | 1% | 21% | 78% | **99%** [98, 100] | 100% (22) | 76% | 98% |
| 2025-11-14 | 341 | 19% | 32% | 49% | **81%** [76, 85] | 47% (17) | 80% | 93% |
| 2026-04-20 CCl4 | 261 | 86% | 5% | 9% | **14%** [11, 19] | 24% (17) | 1.4% | 3.5% |
| P273 Christina | 349 | 9% | 49% | 42% | **91%** [88, 94] | 94% (17) | 83% | 94% |
| **positive cohort** | 1,987 | 11% | 34% | 55% | **89%** [87, 90] | 80% (109) | 70% | 86% |
| **negative cohort** | 594 | 76% | 13% | 11% | **24%** [21, 28] | 23% (40) | 7% | 20% |
| **all** | 2,581 | 26% | 29% | 45% | **74%** [72, 76] | **64%** [57, 72] (149) | 51% | 68% |
| *all, uncalled = none* | 3,600 | | | | *53%* [51, 55] | *53%* [46, 61] (180) | | |

So the reviewers call micro on three quarters of the tiles they chose to
call, on nine tenths of positive-cohort tiles, and on **64% of the random
slice** (53% counting omissions as none). Within a batch the negative
cohort is always lower (2025-04-29: 35% vs 91%; Jaya 56% vs 88%; 2025-08-25
38% vs 97%; 2025-11-14 0/18 vs 85%; Christina 0/13 vs 95%), and the two
batches with no steatosis (CCl4, Evelyn) sit at 14–17%. **2025-09-24 is
called micro on 99% of reads, 78% diffuse**, including 10 of its 12 called
reads at zero teacher fat; its R22--063 slides fill the top of
`micro_by_slide.csv` (251 slides, 127 with ≥ 10 called reads; several
negative slides at 0 of 10–18).

### Two reads of one tile: the REFERENCE set

| call | tiles both called | % agree | Cohen κ | note |
| --- | ---: | ---: | ---: | --- |
| `micro`, 3-class | 202 of 400 | 82.2% | **0.72** (linear-weighted 0.76) | A only 56, B only 58, neither 84 |
| `micro`, focal + diffuse vs none | 202 | 96.0% | **0.88** | |
| `macro_large_present` | 360 | 96.7% | 0.93 | |
| `macro_small_present` | 352 | 99.1% | 0.98 | |
| `quality` | 396 | 95.2% | 0.82 | 7 ok/edge, 4 edge/nonliver |

The 3×3 table: none/none 40, focal/focal 45, diffuse/diffuse 81; **28 of the
36 disagreements are focal ↔ diffuse** (15 + 13), 8 cross the none line.
That is the same shape as §5's single-reviewer retest (κ 0.56, binary
0.85, "focal and diffuse swap"), but tighter: κ 0.72 / 0.88. Agreement on
whether micro is *present* is as good as on the Ld/Sd calls; where on the
focal–diffuse scale it falls is the soft part. Disagreeing pairs sit at a
higher teacher fat (median 6.4%) than agreeing ones (4.9%). Both reads are
the same model in different chunks and company, so this is
self-consistency, not inter-rater agreement.

### Micro against the teacher's macro fat

| teacher fat | reads called | focal + diffuse, all | positive | negative | random slice |
| --- | ---: | ---: | ---: | ---: | ---: |
| exactly 0 | 235 | **20%** [15, 25] | 40% (67) | 11% (168) | 17% (29) |
| < 1% | 413 | 42% [37, 47] | 63% (189) | 24% (224) | 44% (27) |
| 1–5% | 611 | 74% [70, 77] | 89% (432) | 37% (179) | 75% (36) |
| > 5% | 1,322 | 94% [92, 95] | 95% (1,299) | 26% (23) | 91% (57) |

In §5's bins, for the direct comparison: **< 0.5% macro: 28% called (§5:
3%)**; 0.5–1.5%: 61% (38%); 1.5–5%: 77% (76%); > 5%: 94% (100%). The
rounds' reviewers call micro far more often at low macro fat than the §5
reviewer did on blinded tiles, and the call still rises monotonically with
macro fat (Spearman ρ 0.37 on the 3-level call, 0.52 on the random slice;
§5's 0.81 was on a set designed to span the fat range, so the number is not
comparable, the shape is). Two things differ from §5:

1. **At zero teacher fat there is a cohort contrast: positive 27/67 (40%),
   negative 19/168 (11%)**; on `quality: ok` reads only, 23/55 vs 15/143.
   §5 found MASH 0/7 vs CCl4 2/55. Within batches the direction holds on
   small counts (Jaya 4/10 vs 2/9, 2025-11-14 3/6 vs 0/7, Christina 3/4 vs
   0/5, Evelyn 4/29 vs 4/19), but the positive side is **mostly one batch:
   2025-09-24, 10 of 12**. And these reviewers were **not blind**: the
   review kit header prints batch, slide and cohort (`review_kit.py`), and
   the protocol itself says the CCl4 batch has no steatosis. §5's tiles
   were renamed. A cohort contrast from a reviewer who knows the cohort is
   not evidence.
2. **The reviewers' word for it.** `notes_vocabulary.csv`: notes on
   `diffuse` reads contain "foam" 66%, "clearing" 42%, "lacy" 36%,
   "microvesicular" 30%, "ballooning" 9%, "hydropic" 8%, "glycogen" 2%.
   Notes on `none` reads: "clearing" 32%, **"glycogen" 19%**, "foam" 0%.
   So the reviewers draw one consistent line: lacy/foamy cytoplasm is
   micro, glycogen-type perinuclear clearing is none, and hydropic or
   ballooning clearing goes to micro one time in ten. That is §5's "glycogen
   vs foam" judgement, made the same way 2,581 times. 26 objects on 14
   reads got the `fat_micro` verdict, all on focal/diffuse tiles; no
   `fat_micro` region was painted.

### The montage

![micro calls](../figures/micro_calls_montage.jpg)

`figures/micro_calls_montage.jpg` (JPEG q92, 4.3 MB; 24 tiles at native 512 px,
true colour, so a pathologist can judge the cytoplasm at 0.495 µm/px; ids
in `outputs/hitl/microcalls/montage_picks.csv`). Rows: 8 REFERENCE tiles
both readers called `diffuse` (ordered by joint confidence, then lowest
teacher fat first), 8 both called `focal`, 8 both called `none` at the
highest teacher fat.

- **Diffuse.** Two tiles at 17–22% macro fat, then six at 0–0.5%, five of
  them R22--063 (2025-09-24) and one R25-264-22. At native resolution the
  zero-fat ones show every hepatocyte with pale, flocculent cytoplasm and
  1–3 µm clear vacuoles, nuclei central, no discrete droplet above the
  floor. That is exactly the appearance §5 called "foamy" and could not
  separate from glycogen or hydropic change. Whether it is microvesicular
  steatosis is the question for the pathologist, and those five tiles are
  the ones to ask it on.
- **Focal.** Mostly fatty tiles (6–24%) with Sd droplets and patches of
  lacy cytoplasm between them; one at 0.6% (R25-079_17) with fine
  vacuolation around scattered small droplets. "Focal" is mostly the Sd end
  of macro plus texture, as §5 said.
- **None at high fat.** Only two both-`none` REFERENCE tiles have more than
  1.2% teacher fat (Christina 7.2%, Jaya 1.2%); the other six are CCl4 at
  0.2–1.2%, where the "fat" is the teacher's vessel and clearing false
  positives: compact eosinophilic hepatocytes, granular cytoplasm, no
  vacuolation. `none` is, in practice, the no-fat call: among reference
  tiles both readers agreed on, "none with real macro fat" barely exists.

### Caveats

- **Model-reviewed, not pathology.** Same reviewer kind as §5; the 400
  A/B pairs measure its self-consistency, not accuracy.
- **"Micro" here is a texture.** The protocol defines it as "foamy
  microvesicular cells present", and the notes show it is read as
  foamy/lacy clearing. §5 showed sub-micron droplets are not resolvable at
  0.5 µm/px, so the reviewers may be conflating microvesicular change with
  hydropic/ballooning clearing or with rarefied glycogen-poor cytoplasm.
- **Not population rates.** Round 1 is flat over teacher fat bins with
  contested tiles oversampled (`sample.py`); round 2 is 70% active
  (uncertainty-selected) and 15% hard negatives. Only the random 15% of
  round 2 is unbiased: **64% of 149 called reads, 53% of 180 reads**, with
  the CI in the table.
- **Not blind to cohort or batch**, unlike §5. The zero-fat cohort contrast
  cannot be read as a micro signal.
- **Omissions are informative.** `micro` is missing on 28% of reads, less
  often on fatty tiles; "fraction of called reads" is an upper-side
  estimate and the uncalled-as-none row is the lower side.
- **One batch carries the diffuse-at-zero-fat evidence.** 2025-09-24
  (R22--063) is 99% micro and 78% diffuse, whatever the macro fat. A
  batch-wide pale cytoplasm can be diet, fixation or stain
  (docs/BATCH_EFFECTS.md); only 3 of the 145 §5 tiles are among these 3,200,
  so the two reviews never saw the same tile.

**For the planned pathologist micro calls (§6, item 1).** Start with the
five zero-fat `diffuse` montage tiles and the R22--063 slides: if the
pathologist reads them as glycogen or hydropic change, the reviewers'
"micro" is clearing and the 74% rate means nothing; if as microvesicular,
the 2025-09-24 batch is the first real micro signal and the §7 classifier
has its matched-zero-macro positives. Blind the pathologist to batch and
slide as §5 did, and add "glycogen / hydropic clearing" as an explicit
alternative call so the conflation is measured rather than assumed. The 400
REFERENCE tiles already carry two model reads, so the agreement baseline
the pathologist's calls are compared against is now κ 0.72 (binary 0.88),
not §5's 0.56.

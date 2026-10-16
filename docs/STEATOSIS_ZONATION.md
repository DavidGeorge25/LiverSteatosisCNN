# Macro vs micro, and where in the lobule the fat is

Design record for `mashpath/core/zonation.py`, `configs/zonation.yaml` and the
microvesicular investigation, written 2026-10-05 in response to Dongdong's
review:

> distinguish between macrovesicular and microvesicular steatosis and quantify
> their respective zonal distributions if that is possible … add one more step
> after the training … expert-in-the-loop … using pathologist feedback.

This document covers the first two, at the pseudo-labelling stage only. The
expert-in-the-loop step comes after training and is not started — but §4 is
why it is now needed earlier than planned.

Evidence lives in `outputs/zonation/` (gitignored): the survey CSV, the three
micro feature tables, the scripts that produced them, and the figures named
below.

---

## 1. Summary

| asked for | state | headline |
| --- | --- | --- |
| zonal distribution of macro fat | **working**, behind `configs/zonation.yaml`; run on all 260 slides on Fir (§3b) | **panlobular in every batch**: across the core of the porto-central axis the pericentral/periportal fat ratio is median **0.99** (IQR 0.89–1.10) over 162 steatotic liver-only slides, and no batch median is outside 0.91–1.05. Fat falls off only against the vessel walls |
| microvesicular, separately from macro | **not measurable from pseudo-labels** — three independent methods, none separates MASH from fat-free tissue once macro fat is controlled | needs pathologist labels; §4 |
| zonal distribution of micro | blocked on the row above | — |

The headline steatosis numbers are unchanged: `tests/regression_steatosis.py`
passes with every per-tile column identical, the local zoned survey reproduces
MASH 9.48% / CCl4 0.15%, and the Fir survey matches the earlier
`survey_9batches_vessel.csv` with a max difference of exactly 0.0 on
`macro_pct`, `micro_pct`, `macro_n` and `sampled` across all 260 slides.

**Found on the way, and bigger than zonation:** every slide in the
2025-07-09 Evelyn batch carries two lung lobes beside the liver, counted as
liver tissue by every number the pipeline has produced for it. See
LIMITATIONS.md §15.

---

## 2. Zonation: method

`zone_map(slide, tissue, cfg)` runs once per slide, ~10–20 s, on level 1
(1.98 µm/px):

1. **Lumens.** White (≥ 215), holes filled, ≥ 2,500 µm², solidity ≥ 0.70, not
   touching the tissue edge, and three further tests that each remove one
   kind of impostor:
   - **one space at level 0**: re-read at full resolution, its largest single
     white component must hold ≥ 60% of its area (packed droplet clusters);
   - **not empty**: under 6,000 µm², it must enclose ≥ 0.3% non-white
     material, i.e. red cells, plasma or debris. A droplet is optically empty
     (giant single droplets);
   - **not walled by blood**: its collar may not be > 30% blood-coloured
     **and** > 3× the slide's parenchyma (holes in a haemorrhage or clot).
2. **Portal or central.** Nuclear (hematoxylin) density in a 40 µm collar,
   divided by the density 100–200 µm out around **the same vessel**. Portal
   tracts carry bile ducts, arteries, stroma and resident lymphocytes;
   a central vein's wall is the hepatocyte plate. The cut is the slide's own
   Otsu split of the log ratios, floored at 1.25.
3. **Axis.** On a 16 µm grid, `z = d_portal / (d_portal + d_central)`;
   thirds are zones 1/2/3. Points with only one kind of vessel within 600 µm
   are placed one-sided against **the slide's own measured porto-central
   length** (645–845 µm across the 51 slides), and the one-sided share
   is reported.
4. **Accounting.** Each droplet goes to the zone of its centroid, and each
   tissue pixel to its zone, honouring `tiling.own_centre`. Outputs, per class:
   `{class}_zone{1,2,3}_fraction` (fat density per zone),
   `{class}_zone{k}_share` (where the fat is), `{class}_z3_over_z1`, and a
   10-bin profile `{class}_axis0..9`.

**Nothing in it reads fat**, so a zonal claim cannot be circular.

### Six things the galleries caught, each of which shipped wrong numbers in an earlier draft

| draft | what the overlay / gallery showed | fix |
| --- | --- | --- |
| slide-wide nuclear baseline | portal calls on one half of a section, central on the other: a **staining gradient** read as anatomy | baseline is the parenchyma around the same vessel; `test_call_survives_a_staining_gradient` |
| 2 px closing at level 1 | on R25-264-1, the fattiest slide, **every** central call in the gallery was a cluster of packed droplets; the closing bridges their 1 µm septa | no closing; level-0 confirmation |
| lower lumen floor (800 µm²) to recover small portal tracts | **2,482 "central veins"** on R25-264-1 | floor stays at 2,500; one-sided placement fills the gap instead |
| the above, on Fir's nine batches | in batches with giant droplets, single droplets over 2,500 µm² pass every test: **12 of 12** sampled central calls on R22--063-20 (2025-09-24), 8 of 12 on R25-079_14 (Jaya) | the "not empty" rule, fitted on 139 vessels labelled by eye from 8 slides: removes 33 of 34 non-vessels, loses 13 of 105 veins (leave-one-slide-out on a two-parameter variant: 25/34 and 3/105). Re-sampled gallery on R22--063-20: ~2 of 18 wrong, from 17 |
| absolute blood-colour collar rule | removed holes in a blood pool on Jaya, and also **27 of 46 real veins** on R22-354, whose eosin passes the colour test everywhere | made relative to the slide's own parenchyma: now fires only on Jaya (18 of 90), where ~11 are blood-pool holes and ~7 are real portal tracts beside the haemorrhage. Accepted: an impostor biases the axis, a lost vessel only costs coverage |
| `log(0)` in the portal split | a collar with no nuclear pixel gave ratio 0 and Otsu raised, failing **three whole Jaya slides**, plain fat numbers included | ratios floored at 1e-3; `test_collar_with_no_nuclei_does_not_crash_the_split` |

The middle row matters most. A droplet cluster called a central vein puts fat
"next to a central vein" by construction, so zone 3 reads fatty, and no
number downstream can show it.

### What is still wrong

- **Portal/central swaps.** On CCl4 R26-122-33 and Christina R26-041-25,
  about 4 of 18 sampled vessels have the wrong kind: portal tracts with ducts
  called central, and plain central veins called portal. The collar ratio
  separates the extremes well but has a broad middle (1.2–1.6). Random swaps
  pull every zonal contrast **towards 1**, so a measured gradient is a lower
  bound on the true one. They cannot manufacture a gradient, and cannot
  reverse one unless the error rate passes 50%.
- **Coverage.** After the stricter lumen rules, a median of only 25–56% of
  tissue per batch is zoned. Portal tracts with small or collapsed lumens are
  the missing population: 2025-11-14 has a median of **4** portal calls per
  slide, and 27 of 260 slides are not zoned at all (< 3 of a kind).
- **Non-liver tissue.** Lung (Evelyn, all 23 slides) and hilar adipose tissue
  with lymph node (Jaya) produce vessel calls that are not liver vessels.
  Evelyn's zonation is meaningless: median z3/z1 16.6, from ~300 "central
  veins" per slide that are alveoli.
- **No ground truth for vessel calls.** Checked by eye on ~300 vessels across
  nine batches, never against annotations.
- **A residual impostor rate of a few percent** after the fixes. That
  inflates zone 3, since impostors are called central. A `z3_over_z1 > 1` on
  a single slide still needs its gallery looked at before it is quoted. It
  was **not** fixed with a fat-based filter, because that would bring back
  the circularity.

---

## 3. Zonation: results

### Cohort, 80 random tiles per slide (`survey_14v37_zoned.csv`)

> Run before the "not empty" and blood-collar lumen rules existed (§2), so
> its vessel calls include impostors the current code removes. The
> conclusion is the same as §3b's, which used the final code on all 260
> slides; quote §3b.

| | MASH (14) | CCl4 (37) |
| --- | --- | --- |
| portal / central vessels per slide, median | 34 / 85 | 39 / 46 |
| zone-3 / zone-1 macro density, median (range) | **0.95** (0.70–1.46) | 1.10 (0.12–21.8) |
| slides with z3 > z1 | 6 / 14 | 19 / 37 |
| tissue unassigned, median | 42% | 23% |

CCl4's ratios are noise: its fat is 0.15% of tissue, and a ratio of two
near-zero numbers carries no information (same argument as
`STEATOSIS_TRAINING.md` on the chow/NASH gap).

### Can the map see zonation at all? Real vs null, 600 tiles per slide

A zone map that was noise would also return ~1.0, so "panlobular" is only a
finding if the method can detect structure. The test: profile the same
droplets against (a) the real map and (b) the same map rotated 180° against the
tissue (`null_test.py`). Macro % per axis bin, portal → central:

```
R25-264-13  real   11.7  14.4  14.2  13.4  13.3  13.5  12.8  12.5   9.0   6.8
            null   13.1  10.1  11.5  11.9  11.8  11.5  12.1  12.0  11.1  11.6
R25-264-10  real    3.6   7.0   7.7   7.2   7.8   7.8   7.5   7.2   4.9   1.4
            null    8.1   6.5   7.7   7.0   6.9   6.5   6.6   6.4   6.9   6.1
R25-264-36  real    2.9   4.6   4.6   4.2   4.1   4.7   4.0   4.2   3.7   1.3
            null    4.6   4.1   3.7   3.7   4.1   3.9   4.0   4.3   4.1   4.6
```

(all 7 slides in the script output; the pattern holds on every one)

- **The real map sees structure the null does not.** Every real profile drops
  at both ends, in the bins against a vessel wall. Every null profile is flat.
- **Between the rims, real profiles are flat.** R25-264 MASH steatosis is
  panlobular. Split-half z3/z1 agrees to about ±0.1 (e.g. 0.74 / 0.84 on
  -13), so per-slide values are reproducible at that precision.
- **The end-bin dip inflates the three-zone numbers.** Vessel walls and portal
  stroma hold no hepatocytes, and they sit in the zone 1 and zone 3
  denominators — the zonal version of LIMITATIONS.md §14. **Quote the profile,
  or bins 1–8, rather than a raw three-zone ratio.**

What this does **not** show: that the method would detect a zone-3 gradient
that was there. Nothing here is a known-zonated positive control. The R22-354
chow/NASH batch on Fir is the next test (§5), and a pathologist reading the
same slides is the real one.

---

### 3b. All nine batches on Fir (`survey_9batches_vessel_zoned.csv`, 60 tiles per slide)

Job 63095663, 5 min on one exclusive node, `tuned + vessel + zonation`.
Restricted to slides with ≥ 1% macro fat (ratios on near-zero fat are noise)
and excluding Evelyn (lung). "Core ratio" is mean fat density in axis bins
5–7 over bins 2–4, which keeps the vessel-wall bins (0–1 and 8–9) out of it.

| batch | n | median macro % | portal / central per slide | tissue zoned | core ratio, median | slides > 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2025-03-07 Jaya | 24 | 3.6 | 28 / 57 | 25% | 0.95 | 42% |
| 2025-03-28 Celina (R22-354 NASH) | 4 | 9.7 | 13 / 29 | 39% | 0.91 | 0% |
| 2025-04-29 | 20 | 3.0 | 16 / 41 | 56% | 1.04 | 65% |
| 2025-08-25 | 37 | 9.3 | 47 / 71 | 53% | 0.99 | 43% |
| 2025-09-24 | 25 | 6.9 | 13 / 31 | 41% | 1.00 | 48% |
| 2025-11-14 | 23 | 8.4 | 4 / 108 | 45% | 1.05 | 35% |
| P273 Christina | 29 | 8.7 | 53 / 75 | 51% | 0.97 | 45% |
| **all** | **162** | | | | **0.99** (IQR 0.89–1.10) | |

Median profile over those 162 slides, fat density relative to each slide's
own mean, portal → central:

```
0.56  1.06  1.10  1.09  1.08  1.10  1.07  1.07  0.82  0.28
```

**Panlobular, in every batch.** The core is flat to within ±5% everywhere,
and no batch leans consistently either way. An earlier cut that used bins 6–8
over 1–3 read as a mild periportal tilt (0.85–0.93). That was bin 8 catching
the central-vein wall. It is not biology, and the core-bin version is the one
to quote.

**The two ends are not symmetric.** The central end drops further (0.28)
than the portal end (0.56). That could be perivenular sparing, or method: one-
sided placement assigns `z` from central-vein distance alone on most zoned
tissue, which packs vessel-adjacent tissue into the last bin. These can't be
told apart without a pathologist's reading of the same slides. **Do not
report it as a finding yet.**

**R22-354, the one batch with known diet:** all four NASH animals are
panlobular (core 0.85–0.90 on bins 6–8 / 1–3; 0.91 median on the core
bins). Chow ratios are noise on 0.07–0.19% fat, as predicted.

## 4. Microvesicular: what was tried, and why it is not a pseudo-label

LIMITATIONS.md §9 already established that the existing `MICRO` class
(3–40 µm² white objects) is not microvesicular steatosis. It is mostly
sinusoids plus small-droplet macro, and it reads 1.1:1 MASH:CCl4. The question
here was whether **any** classical measurement could do better. True
microvesicular change is visible on these slides: foamy, finely vacuolated
cytoplasm around a central nucleus (R25-264-33 and -1 at level 0).

Each candidate was scored on 14 MASH vs 37 CCl4 slides, 12 random tiles each,
then held to the test that matters: **does it still separate at matched macro
fat?** A feature that just tracks macro fat separates the cohorts trivially and
measures nothing new.

| approach | best variant | MASH : CCl4 | AUC | at matched macro (0.5–3%) |
| --- | --- | --- | --- | --- |
| bright cytoplasm fraction, outside macro droplets | gray ≥ 200 | 1.40 | 0.73 | — |
| DoG blob density, σ 1–3 px (sub-3 µm vacuoles) | σ 1, k 8 | 1.13 | 0.60 | — |
| bright clumps away from nuclei (cotton vs halo) | gray ≥ 215 | 2.87 | 0.90 | **0.00038 vs 0.00038: identical** |
| per-nucleus: ≥ k small round vacuoles within 10 µm, no macro droplet adjacent | k = 5 | **0.68** | 0.37 | CCl4 higher |

**Why.** `figures/micro_confounder_top_tiles.png` shows the top-scoring
low-fat tiles from each cohort. MASH foam is cotton-like white clumps
scattered through the cell. CCl4 has pale perinuclear halos and lacy clearing
(glycogen / hydropic change). Brightness, blob density and vacuole counts
cannot tell them apart at 0.5 µm/px. The one feature that seemed to (clumps,
AUC 0.90) turned out, at matched macro fat, to be a proxy for macro droplet
edges. CCl4 is also not a clean negative for micro: carbon tetrachloride causes
microvesicular fatty change, so a perfect detector would not read zero there.

**A by-product worth keeping.** In the per-nucleus test, the fraction of
hepatocyte nuclei with a macro droplet beside them separates **61:1, AUC
1.00**. That is close to how pathologists grade steatosis (% of hepatocytes
involved). It uses a crude colour-threshold nucleus detector; StarDist
(already in `core/segmentation.py`) would be the proper version.

**Recommendation.** Microvesicular steatosis has to come from pathologist
labels, not programmatic ones. The smallest useful ask: **tile-level calls on
~150–300 tiles** (none / focal / diffuse microvesicular), chosen to include the
confounder (CCl4 and chow tiles with perinuclear clearing). With those, a
classifier on top of the U-Net encoder is a small model. This is the same
machinery Dongdong's expert-in-the-loop step needs, so it should be designed
once for both. The tile review app (`mashpath/review/tiles_app.py`) already
collects per-tile verdicts.

---

## 5. Next steps

**Local (done this round):** module, config overlay, survey + full-run
wiring, `tests/test_zonation.py` (10 tests), 51-slide survey, null test.

**Needs Fir:**

1. ~~Zoned survey over all nine batches~~ — done, §3b.
2. ~~Vessel galleries for one slide per batch~~ — done, §2. This is what
   found the giant-droplet impostors, the blood-pool holes and the lung.

**Needs pathologists:**

3. Vessel calls: ~20 per slide on ~10 slides, portal / central / not a vessel.
   This turns "checked by eye" into a measured accuracy and is a few minutes
   per slide.
4. Microvesicular tile calls (§4).

**Then** the expert-in-the-loop step — whose first two label sets are items
3 and 4.

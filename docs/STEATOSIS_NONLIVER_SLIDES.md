# The non-liver tile filter on whole slides

Written 2026-10-21; §8 (every slide of the cohort) added 2026-10-22. Code:
`mashpath/hitl/nonliver_slides.py`; job: `cluster/nonliver_slides.sbatch`
(Fir array 66711477, 43 tasks, all completed; 66734458, the other 217, §8);
tests: `tests/test_nonliver_slides.py` (6 tests, ~1 s); tables:
`outputs/hitl/nonliver/slides_wholeslide.csv`, `batches_wholeslide.csv` (the
43), `slides_wholeslide_all.csv`, `batches_wholeslide_all.csv`,
`cohort_corrected.csv`, `cohort_corrected_batches.csv` (all 259, §8);
figures: `figures/nonliver_wholeslide_{R25-223-10_HE,R25-223-9_HE,R25-079_28_HE}.png`,
`figures/nonliver_cohort.png` (§8).
Companion to `STEATOSIS_CORRECTOR.md` §10, which built the filter and scored
the 150-tile-per-slide training export; this carries it to every tissue tile
of the slides the cohort numbers come from.

**Headline.** On all 50,199 tissue tiles of the 23 Evelyn slides
(`2025-07-09_Evelyn_HE`, R25-223), the filter flags **13,094 (26.1%; every
slide 16-40%)** and the slide macro-fat fraction, measured by the survey's own
detector, falls from a **mean of 1.16% to 0.20%** (every slide drops, by 0.33
to 1.47 pp). 75.7% of the macro droplets the detector finds on Evelyn sit on
flagged tiles. On the 150 tiles per slide that the export shares with the
whole-slide run, the two agree on the flag for 99.3% of tiles. The 20 other
slides on the list (those with >= 3 flagged exported tiles) flag 0.2-4.4% of
their tiles -- scanner background, out-of-focus parenchyma, blood -- and
their fat moves by at most +0.23 pp (upwards: the dropped tiles are fat-free).

## 1. What existed, and what was run

The cohort tables quote slide fat from the nine-batch survey (60 random
tiles per slide; `survey_9batches_vessel_zoned.csv` on Fir is the current
one, `STEATOSIS_ZONATION.md` §3b). The full-slide steatosis runs under
`outputs/steatosis/<slide>/` on Fir hold a per-tile `tiles.csv` for only 41
of 259 slides, none of them Evelyn (the `R25-223-*` directories are the
Aug-13 timed-out stubs, `CLUSTER.md`). So there was nothing per tile to
re-weight, and the job re-walks each slide:

1. the pipeline's own tissue mask and tiling (`core.tissue.detect_tissue`,
   `core.tiling.iter_tiles`; level-2 Otsu on saturation, 512 px tiles,
   stride 512, `min_tissue_fraction` 0.5), from the survey's resolved config
   (`survey_9batches_vessel_zoned.config.yaml`, copied to
   `$MASHPATH_OUT/nonliver_slides/survey.config.yaml`). The candidate tile
   count equals the survey's `cand_tiles` on all 43 slides, so it is the same
   tiling;
2. per tile, fat by the survey's own path (`extract_components` + `tally`,
   the survey's `fat` section unchanged: white 210, area 40-2,000 um^2,
   circularity 0.55, solidity 0.85, eccentricity 0.8, erythrocyte and lumen
   rejections from `vessel.yaml`); zonation off (it partitions the same fat,
   it does not change it); nothing saved per tile;
3. per tile, the filter's 60 image features (`nonliver.tile_features`, the
   same function the export was scored with, on the same tissue mask the
   export's `tissue/*.png` came from), scored by the image-only model of §2;
4. per slide: `nonliver_tiles.csv` (every tile: id in the export's
   `<slide>__tile_x######_y######` form, x, y, tissue fraction, tissue area,
   macro count / area / fraction, p_nonliver, flagged, and the features, so
   the slide can be re-scored at another threshold or model without being
   re-read), `nonliver_summary.json`, and `nonliver_montage.png`.

The slide fat fraction is sum of macro droplet area over sum of tissue area
across tiles -- `run_slide`'s and the survey's own weighting -- with and
without the flagged tiles. One slide per array task, 8 CPUs, 16 GB, 1 h
requested; the slide staged to node-local disk first.

## 2. The model that travelled: an image-only refit

The carried `model.pkl` (§10.3) uses six `man_*` features from the export
manifest -- the v4 teacher's fat fraction and vote statistics -- which a tile
read off a slide does not have. `nonliver_slides fit` refits the same three
candidates on the 60 image-derived features (the 66 robust features minus
the teacher group; `tissue_frac` is `man_tissue_fraction` by construction, so
only the five vote columns are given up), with the same leave-one-slide-out
protocol over the 188 REFINE slides, the same max-F1 threshold rule on the
OOF probabilities, and REFERENCE scored once at the end. Chosen: **the
logistic regression, threshold 0.658** (OOF max-F1: HGB 0.932, logistic
0.958, mean 0.952). `cv_image.json`, `eval` in `fit_image.log`.

| evaluation | carried (66 features, mean, t 0.472) | image-only (60, logistic, t 0.658) |
| --- | --- | --- |
| REFINE LOSO OOF, n 1,593 / 84 pos | AUC 0.999 AP 0.985, P 0.975 R 0.940 F1 0.958 (79 / 2 / 5) | AUC 0.999 AP 0.983, P 0.975 R 0.940 F1 0.958 (79 / 2 / 5) |
| REFINE OOF outside Evelyn, 1,393 / 12 | AUC 0.992 AP 0.707, P 0.875 R 0.583 F1 0.700 (7 / 1 / 5) | AUC 0.991 AP 0.706, P 0.778 R 0.583 F1 0.667 (7 / 2 / 5) |
| REFERENCE y_any (held out), 399 / 29 | AUC 0.995 AP 0.960, P 0.885 R 0.793 F1 0.836 (23 / 3 / 6) | AUC 0.993 AP 0.937, P 0.889 R 0.828 F1 0.857 (24 / 3 / 5) |
| REFERENCE y_both, 399 / 23 | AUC 0.992 AP 0.912, P 0.769 R 0.870 F1 0.816 (20 / 6 / 3) | AUC 0.989 AP 0.901, P 0.741 R 0.870 F1 0.800 (20 / 7 / 3) |
| REFERENCE outside Evelyn, 349 / 8 | AUC 0.985 AP 0.748, P 0.571 R 0.500 F1 0.533 (4 / 3 / 4) | AUC 0.979 AP 0.704, P 0.571 R 0.500 F1 0.533 (4 / 3 / 4) |

(tp / fp / fn in brackets.) The teacher group bought nothing measurable:
identical OOF confusion, one REFERENCE lung tile more caught, one more REFINE
false positive outside Evelyn. Evelyn lung on REFERENCE: 20 of 21 caught, 0
of 29 Evelyn liver tiles flagged. Applied to the 37,650 exported tiles, the
image-only model flags 1,044 against the carried model's 1,094 (1,035 in
common; Spearman of p 0.931; Evelyn 934 vs 953, its export fat 1.61% -> 0.21%
vs -> 0.19%); `slides_image.csv`, `batches_image.csv`.

**Plain arrays, not a pickle.** Fir's venv has no scikit-learn and an older
numpy (2.1 vs 2.4; OpenCV 4.12 vs 5.0), so `model_image.json` carries the
model as lists (for the HGB and mean candidates: every tree's feature,
threshold, missing-goes-left flag, children and leaf value; for the logistic:
imputer medians, scaler mean and scale, weights) and `ArrayModel` scores with
numpy alone. `nonliver_slides verify`: identical to sklearn's probabilities
on all 37,650 tiles, and on 3,000 tiles with 20% of values set to NaN
(max |diff| 0.0). On Fir, features recomputed from 29 exported tiles differ
from the laptop's by at most 1.6e-4 relative (LBP bins, distance
transforms), p by at most 2.4e-5, flags identical.

## 3. Evelyn, slide by slide

`fat all` / `fat kept`: macro fat %, tissue-weighted over all tiles / over
the unflagged tiles. `survey` is the 60-tile estimate the cohort table
carries (`macro_pct`, same detector). `export` columns are §10.4's numbers on
the 150 exported tiles (v4 teacher fat, carried model). `agree` is the share
of those 150 tiles whose whole-slide flag equals the export's.

| slide | tiles | flagged | % | fat all | fat kept | delta pp | survey 60-tile | export flagged % | export fat all -> kept | flags agree (150) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| R25-223-1_HE | 1,984 | 593 | 29.9 | 1.16 | 0.15 | -1.01 | 0.96 | 33.3 | 1.83 -> 0.05 | 1.000 |
| R25-223-2_HE | 2,620 | 470 | 17.9 | 0.82 | 0.12 | -0.69 | 0.43 | 18.0 | 0.97 -> 0.11 | 1.000 |
| R25-223-3_HE | 2,784 | 625 | 22.4 | 1.35 | 0.20 | -1.15 | 1.94 | 20.7 | 1.73 -> 0.16 | 0.973 |
| R25-223-4_HE | 2,406 | 720 | 29.9 | 1.39 | 0.07 | -1.32 | 1.21 | 34.7 | 2.25 -> 0.15 | 0.987 |
| R25-223-5_HE | 2,258 | 617 | 27.3 | 1.38 | 0.06 | -1.32 | 1.70 | 31.3 | 2.34 -> 0.07 | 1.000 |
| R25-223-6_HE | 2,050 | 543 | 26.5 | 0.99 | 0.12 | -0.87 | 1.19 | 28.0 | 1.33 -> 0.08 | 1.000 |
| R25-223-7_HE | 2,511 | 585 | 23.3 | 1.16 | 0.06 | -1.10 | 1.70 | 23.3 | 1.25 -> 0.07 | 1.000 |
| R25-223-8_HE | 2,693 | 644 | 23.9 | 1.15 | 0.10 | -1.05 | 1.12 | 25.3 | 1.77 -> 0.10 | 0.993 |
| R25-223-9_HE | 2,331 | 380 | 16.3 | 0.61 | 0.10 | -0.51 | 0.79 | 16.7 | 1.00 -> 0.11 | 1.000 |
| R25-223-10_HE | 2,112 | 640 | 30.3 | 1.35 | 0.18 | -1.16 | 1.74 | 34.0 | 2.15 -> 0.10 | 1.000 |
| R25-223-11_HE | 1,625 | 402 | 24.7 | 1.00 | 0.06 | -0.94 | 1.18 | 32.7 | 1.79 -> 0.10 | 1.000 |
| R25-223-12_HE | 2,119 | 482 | 22.7 | 1.33 | **1.00** | -0.33 | 1.02 | 26.7 | 1.52 -> 1.06 | 1.000 |
| R25-223-13_HE | 1,699 | 337 | 19.8 | 1.06 | 0.12 | -0.94 | 1.09 | 16.7 | 1.14 -> 0.12 | 1.000 |
| R25-223-14_HE | 1,909 | 675 | 35.4 | 1.57 | 0.24 | -1.33 | 1.82 | 39.3 | 2.50 -> 0.25 | 0.987 |
| R25-223-15_HE | 2,330 | 667 | 28.6 | 1.41 | 0.34 | -1.08 | 2.29 | 31.3 | 2.00 -> 0.24 | 0.987 |
| R25-223-16_HE | 1,855 | 737 | 39.7 | 1.60 | 0.13 | -1.47 | 1.81 | 33.3 | 2.07 -> 0.29 | 0.980 |
| R25-223-17_HE | 2,477 | 605 | 24.4 | 1.28 | **0.70** | -0.58 | 1.33 | 24.7 | 1.45 -> 0.68 | 0.967 |
| R25-223-18_HE | 1,957 | 591 | 30.2 | 1.11 | 0.18 | -0.94 | 0.65 | 30.7 | 1.42 -> 0.08 | 0.987 |
| R25-223-19_HE | 2,324 | 568 | 24.4 | 1.07 | 0.12 | -0.96 | 0.99 | 22.0 | 1.32 -> 0.11 | 0.993 |
| R25-223-20_HE | 1,793 | 449 | 25.0 | 0.80 | 0.12 | -0.69 | 0.50 | 30.7 | 1.26 -> 0.08 | 0.993 |
| R25-223-21_HE | 2,316 | 635 | 27.4 | 1.07 | 0.12 | -0.94 | 1.09 | 28.7 | 1.52 -> 0.13 | 0.993 |
| R25-223-22_HE | 2,121 | 582 | 27.4 | 1.12 | 0.16 | -0.95 | 1.24 | 25.3 | 1.21 -> 0.20 | 1.000 |
| R25-223-23_HE | 1,925 | 547 | 28.4 | 0.96 | 0.13 | -0.83 | 0.74 | 28.0 | 1.21 -> 0.09 | 0.993 |
| **mean** | 2,183 | 569 | 26.4 | 1.16 | 0.20 | -0.96 | 1.24 | 27.6 | 1.61 -> 0.19 | 0.993 |

Pooled over all Evelyn tissue (tissue-weighted across slides, not a mean of
slides): 1.164% -> 0.203%. The flagged 26% of tiles carry 29.6% of the
tissue area and 75.7% of the detected macro droplets; mean tile macro fat is
3.88% on flagged tiles and 0.20% on unflagged ones.

Three readings. (i) The export's 27.6% was a fair estimate of the lung share
(26.1% on every tile), and its after-filter number (0.19%) is the whole-slide
one (0.20%); the export's higher before-filter fat (1.61 vs 1.16) is the v4
teacher counting more than the survey detector does on the same tiles, not a
sampling effect. (ii) The survey's 60-tile means track the all-tile means
(1.24 vs 1.16 on Evelyn; Spearman 0.949 over the 43 slides), so the cohort
table's Evelyn column is right about what the detector sees and wrong about
what it is: alveoli. (iii) **Two slides keep fat after the filter**:
R25-223-12 (1.00%) and R25-223-17 (0.70%); the export said the same (1.06,
0.68). Either they are the Evelyn animals with real steatosis, or lung the
filter does not catch; these two are the first a pathologist should open
(§6).

## 4. The other 20 slides, and per batch

| batch | slides | tiles | flagged | % | fat all -> kept (%, mean of slides) | delta pp mean (min, max) | survey mean % | export flagged % | export fat all -> kept | flags agree | s / slide |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | ---: | ---: |
| 2025-03-07_Jaya HE | 17 | 101,653 | 2,797 | 2.75 | 3.96 -> 4.05 | +0.087 (+0.001, +0.232) | 4.06 | 3.29 | 4.21 -> 4.32 | 0.995 | 117 |
| 2025-07-09_Evelyn_HE | 23 | 50,199 | 13,094 | 26.08 | 1.16 -> 0.20 | -0.962 (-1.466, -0.328) | 1.24 | 27.62 | 1.61 -> 0.19 | 0.993 | 37 |
| 2025-11-14HE | 1 | 2,523 | 13 | 0.52 | 15.85 -> 15.86 | +0.002 | 15.94 | 2.00 | 16.71 -> 16.75 | 0.987 | 51 |
| 2026-04-20_CCl4_HE | 1 | 937 | 8 | 0.85 | 0.21 -> 0.21 | -0.004 | 0.17 | 2.00 | 0.30 -> 0.27 | 1.000 | 17 |
| P273-2026-02-13_Christina HE | 1 | 2,379 | 5 | 0.21 | 9.41 -> 9.42 | +0.010 | 10.13 | 2.67 | 9.63 -> 9.77 | 0.973 | 45 |

These are the slides that had >= 3 flagged exported tiles, not whole
batches: 17 of Jaya's 29 slides and one each from three other batches. Per
slide, with what the flags are by the cheap statistics of §10.4 (`dark` =
grey < 60 on over half the tile, `blood` = erythrocyte fraction > 0.25,
`open` = white > 30% of tissue, `dense` = the rest):

| slide | batch | tiles | flagged | % | p > 0.9 | dark / blood / open / dense | fat all -> kept | delta pp | export flagged (150) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| R25-079_11_HE | Jaya | 5,090 | 83 | 1.63 | 81 | 77 / 2 / 2 / 2 | 1.11 -> 1.13 | +0.016 | 3 |
| R25-079_12_HE | Jaya | 6,909 | 119 | 1.72 | 114 | 103 / 1 / 7 / 8 | 1.16 -> 1.17 | +0.019 | 4 |
| R25-079_13_HE | Jaya | 5,059 | 119 | 2.35 | 108 | 101 / 5 / 1 / 12 | 7.66 -> 7.82 | +0.158 | 4 |
| R25-079_14_HE | Jaya | 7,185 | 234 | 3.26 | 220 | 120 / 5 / 5 / 104 | 8.04 -> 8.28 | +0.232 | 4 |
| R25-079_15_HE | Jaya | 7,569 | 206 | 2.72 | 194 | 145 / 11 / 6 / 44 | 6.31 -> 6.46 | +0.153 | 4 |
| R25-079_16_HE | Jaya | 6,461 | 174 | 2.69 | 166 | 127 / 3 / 4 / 40 | 6.85 -> 7.01 | +0.164 | 5 |
| R25-079_17_HE | Jaya | 3,375 | 21 | 0.62 | 7 | 0 / 2 / 0 / 19 | 3.08 -> 3.10 | +0.017 | 3 |
| R25-079_18_HE | Jaya | 4,496 | 111 | 2.47 | 107 | 97 / 1 / 2 / 11 | 2.70 -> 2.76 | +0.052 | 5 |
| R25-079_21_HE | Jaya | 6,842 | 134 | 1.96 | 129 | 94 / 2 / 2 / 36 | 8.07 -> 8.23 | +0.151 | 4 |
| R25-079_22_HE | Jaya | 6,093 | 189 | 3.10 | 184 | 167 / 3 / 4 / 15 | 0.94 -> 0.97 | +0.027 | 3 |
| R25-079_24_HE | Jaya | 7,301 | 181 | 2.48 | 174 | 137 / 6 / 8 / 30 | 4.43 -> 4.52 | +0.094 | 5 |
| R25-079_25_HE | Jaya | 7,884 | 309 | 3.92 | 279 | 122 / 89 / 11 / 87 | 2.23 -> 2.30 | +0.071 | 7 |
| R25-079_26_HE | Jaya | 4,499 | 110 | 2.44 | 82 | 0 / 9 / 1 / 100 | 1.61 -> 1.65 | +0.037 | 5 |
| R25-079_27_HE | Jaya | 5,094 | 212 | 4.16 | 162 | 117 / 67 / 7 / 21 | 1.75 -> 1.80 | +0.048 | 9 |
| R25-079_28_HE | Jaya | 7,119 | 312 | 4.38 | 163 | 3 / 87 / 110 / 112 | 0.08 -> 0.08 | +0.001 | 9 |
| R25-079_29_HE | Jaya | 5,967 | 154 | 2.58 | 140 | 123 / 9 / 3 / 19 | 7.76 -> 7.93 | +0.171 | 5 |
| R25-079_6_HE | Jaya | 4,710 | 129 | 2.74 | 90 | 53 / 8 / 4 / 64 | 3.55 -> 3.62 | +0.067 | 5 |
| R25-345-24 | 2025-11-14 | 2,523 | 13 | 0.52 | 4 | 0 / 0 / 2 / 11 | 15.85 -> 15.86 | +0.002 | 3 |
| R26-122-15_HE_85 | CCl4 | 937 | 8 | 0.85 | 2 | 0 / 1 / 2 / 5 | 0.21 -> 0.21 | -0.004 | 3 |
| R26-041-29 | Christina | 2,379 | 5 | 0.21 | 2 | 0 / 0 / 0 / 5 | 9.41 -> 9.42 | +0.010 | 4 |

Jaya's flags are 1,586 `dark` (black scanner background that the slide-level
mask admits as tissue, as §10.4 found on the export), 745 `dense`, 311
`blood`, 181 `open`. The `dense` ones on R25-079_28 / _26 / _14 are
**out-of-focus parenchyma** -- liver, but liver on which the detector finds
no droplets (the montage, §5). Dropping those tiles raises the slide's fat
because it removes an under-count, not an over-count; the honest statement
for Jaya is that 2-4% of each slide's tiles are unusable and the numbers
without them are 0.00-0.23 pp higher. The three single slides from other
batches flag 5-13 tiles each, almost none at p > 0.9: candidates, as §10.6
says.

## 5. What the flags look like

Flagged tiles are contiguous regions, not scatter: 99.2% of flagged Evelyn
tiles have a flagged 4-neighbour (per-slide minimum 97.6%), 92.6% outside
Evelyn. 11,075 of the 13,094 Evelyn flags have p > 0.9; 1,260 Evelyn tiles
(2.5%) sit within 0.15 of the threshold. By the cheap statistics: Evelyn
10,416 `open` (alveolar), 2,643 `dense` (collapsed or congested lung,
bronchial wall), 16 `blood`, 19 `dark`.

Each slide's `nonliver_montage.png` has four rows: the 16 highest-p flagged
tiles, the 8 closest to the threshold, and 8 random unflagged tiles with
p < 0.1 (the "missed lung?" check). Three are copied under `figures/`:

- `nonliver_wholeslide_R25-223-10_HE.png` (Evelyn, 30% flagged): the top rows
  are alveoli with thin septa, unmistakable; the borderline row is bronchial
  wall, cartilage, airway epithelium, pleura and a vessel of blood -- still
  not liver; the low-p row is hepatocyte parenchyma.
- `nonliver_wholeslide_R25-223-9_HE.png` (the least-flagged Evelyn slide,
  16%): the same, with bronchiolar epithelium and part-liver transition tiles
  at the threshold.
- `nonliver_wholeslide_R25-079_28_HE.png` (Jaya, the most flags outside
  Evelyn): black background, a run of out-of-focus parenchyma tiles at
  p = 1.00, coverslip-edge smears; blood and clot in vessel lumens at the
  threshold; liver below it.

## 6. Caveats, and what a pathologist should spot-check

1. **Everything §10.6 says still holds.** The labels are model-reviewer tile
   quality calls; "lung" is what two Claude vision reads called lung. The
   montages are the check, and nothing here is a pathologist's call.
2. **The detector is the survey's, not the teacher's.** `fat all` here is
   the `vessel_zoned` survey configuration on every tile -- the number the
   cohort table is built from -- and is systematically below the v4 teacher's
   on the same tiles (Evelyn 1.16 vs 1.61). The before/after pairs are
   internally consistent; do not mix the two columns.
3. **R25-223-12 and R25-223-17 keep 1.00% and 0.70%** after the filter. If
   those are missed lung, the filter under-flags those two slides; if they
   are steatosis, they are the only Evelyn animals with any. Open them first:
   their `nonliver_tiles.csv` rows with `flagged == False` and
   `macro_fat_fraction > 0.02`, sorted by p.
4. **Blurry liver is flagged as unusable** (Jaya). That is what the
   `unusable` label meant, but it means the Jaya numbers without flagged
   tiles are a slightly different quantity (in-focus tissue only). State it
   when quoting them.
5. **The image-only model is a logistic regression**, chosen by the same
   OOF rule as before; it extrapolates linearly, which is why it beat the
   trees on the rare classes, and which is also why a tile unlike anything
   reviewed (a new batch, a different scanner) could score anywhere. The
   per-batch false-positive rate on reviewed liver (`cv_image.json`,
   `oof_by_batch`, `test.by_batch`) is 0 of 128 + 29 Evelyn liver tiles, 2 of
   195 + 45 Jaya, 2 of 46 on 2025-11-14, 1 of 50 on 2025-09-24, 0 elsewhere.
6. **Threshold 0.658 is max-F1 on OOF.** The precision-0.90 point is 0.453
   (OOF P 0.908 R 0.940); `nonliver_tiles.csv` has p for every tile, so
   either is a re-aggregation, not a re-run: `nonliver_slides slide
   --threshold`, or filter the CSV.
7. **Spot-check protocol** (about 30 min): the three figures; the two slides
   of caveat 3; on one more Evelyn slide, 20 random `flagged == False` tiles
   with p < 0.1 and the 8 borderline tiles of its montage; on Jaya
   R25-079_28, the `dense` flags (are they all out of focus?). The 20 other
   slides' flags number 2,823 and are 92% `dark`/`blood`/`dense`; a sample of
   30 sorted by p is enough to see whether any liver was dropped.

## 7. Runtime, paths, commands

43 array tasks (`sbatch --array=1-43%15`), all `COMPLETED`, no tracebacks,
0 per-tile errors. Wall per slide 17-175 s (median 45 s; Evelyn 26-51 s;
Jaya 55-175 s for 3,375-7,884 tiles); 42-69 tiles/s per 8-core task (median
61, i.e. ~130 ms per tile per core for the region read, the detector and the
features); staging 0-2 s; peak RSS 1.5-1.8 GB. The whole run cost about 6.6
core-hours; the 1 h / 16 GB request is a 20x margin. The
`MALLOC_MMAP_THRESHOLD_` setting from `CLUSTER.md`'s open item was on; the
job ran at the rate the laptop profiles predict, so it is one data point that
either the setting or node-local staging settles that problem (the two were
not separated here).

```
# laptop
.venv/bin/python -m mashpath.hitl.nonliver_slides fit        # 38 s: model_image.{pkl,json}, cv_image.json, oof_image.csv, slides_image.csv
.venv/bin/python -m mashpath.hitl.nonliver_slides verify     # arrays == sklearn, NaNs included
.venv/bin/python tests/test_nonliver_slides.py

# Fir (code in /scratch/davidg25/repo_r2; results in /project)
export MASHPATH_ROOT=/scratch/$USER/repo_r2 MASHPATH_OUT=/project/def-wangd123/$USER/outputs
#   $MASHPATH_OUT/nonliver_slides/survey.config.yaml  <- survey_9batches_vessel_zoned.config.yaml
#   $MASHPATH_OUT/nonliver_slides/survey.csv          <- survey_9batches_vessel_zoned.csv
#   $MASHPATH_ROOT/outputs/hitl/nonliver/model_image.json
sbatch --array=1-43%15 cluster/nonliver_slides.sbatch /scratch/$USER/nonliver_slides.txt   # job 66711477
#   -> $MASHPATH_OUT/nonliver_slides/<slide>/{nonliver_tiles.csv, nonliver_summary.json, nonliver_montage.png}

# back on the laptop (rsync'd to outputs/hitl/nonliver/wholeslide/)
.venv/bin/python -m mashpath.hitl.nonliver_slides aggregate --src outputs/hitl/nonliver/wholeslide
#   -> outputs/hitl/nonliver/slides_wholeslide.csv, batches_wholeslide.csv
```

To run every slide of the cohort: `find $MASHPATH_SLIDES -name '*.svs' >
list.txt` and the same sbatch with `--array=1-259%15`; at the measured
rate that is about 40 core-hours.

`/scratch/davidg25/nonliver_slides.txt` lists the 43 slides (23 Evelyn plus
the 20 with >= 3 flagged exported tiles in `outputs/hitl/nonliver/slides.csv`).
Logs: `/scratch/davidg25/logs/nonliver_66711477_*.out`.

## 8. The whole cohort

Added 2026-10-22. Job 66734458: the same sbatch on
`/scratch/davidg25/nonliver_slides_rest.txt` (the 260 slides of
`survey_9batches_vessel_zoned.csv` minus the 43 of §3-4; 217 tasks,
`--array=1-217%40`). With 66711477 that is every slide of the nine-batch
survey, so every slide the cohort tables are built from. Aggregated with
`nonliver_slides aggregate --name wholeslide_all` into
`slides_wholeslide_all.csv` / `batches_wholeslide_all.csv`, and joined to the
survey by the new `nonliver_slides cohort` into **`cohort_corrected.csv`**
(one row per survey slide: batch, accession, cohort, run or not, tiles,
flagged, fat over all tiles and over the unflagged ones, delta, whether
|delta| > 0.1 pp, the survey's 60-tile estimate) and
**`cohort_corrected_batches.csv`** (per batch x cohort: slides in the survey
and run, tiles, pooled and mean-of-slides flagged fraction, mean and median
fat before and after, slides moved). The cohort column is the accession plus
the diet or treatment where the lab recorded one -- R22-354 `chow` / `NASH`
from the filenames (`STEATOSIS_NINE_BATCHES.md` §1), R25-264 `MASH`, R26-122
`CCl4`; the other six accessions have no diet metadata and get none. Figure:
`figures/nonliver_cohort.png` (`figures/make_nonliver_cohort_figure.py`;
blue = every tissue tile, orange = flagged tiles removed, one pair per slide,
batches in dataset order).

**Headline.** 259 of 260 slides ran (`R26-122-14_HE` cannot be opened by
openslide; it is the survey's one error row too). 658,469 tissue tiles,
16,648 flagged (2.53%), 13,094 of them Evelyn's. **Outside Evelyn the filter
flags 3,554 of 608,270 tiles (0.58%), 3,179 of those on Jaya; outside
Evelyn and Jaya, 375 of 444,288 (0.08%), 138 at p > 0.9.** No slide outside
Evelyn moves by more than +0.23 pp, and the six that move by more than 0.1
pp are the six Jaya slides of §4 (all upward: out-of-focus and black-edge
tiles removed). The corrected cohort table is therefore the old one with one
row changed: Evelyn 1.16% -> 0.20% (mean of slides; median 1.15 -> 0.12).
Every other batch mean moves by at most +0.06 pp (Jaya), the rest by 0.006
pp or less.

| batch | cohort | slides | tiles | flagged | % | fat all -> kept, mean | median | delta pp mean (min, max) | moved > 0.1 pp | survey mean | s / slide |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |
| 2025-03-07 Jaya | R25-079 | 29 | 163,982 | 3,179 | 1.94 | 3.63 -> 3.69 | 2.70 -> 2.76 | +0.056 (+0.000, +0.232) | 6 | 3.70 | 112 |
| 2025-03-28 Celina | R22-354 NASH | 4 | 7,546 | 6 | 0.08 | 10.13 -> 10.13 | 10.63 -> 10.63 | +0.006 (+0.000, +0.022) | 0 | 9.35 | 54 |
| 2025-03-28 Celina | R22-354 chow | 4 | 3,607 | 3 | 0.08 | 0.11 -> 0.11 | 0.09 -> 0.09 | +0.000 (+0.000, +0.000) | 0 | 0.11 | 21 |
| 2025-04-29 | R25-151 | 43 | 58,637 | 26 | 0.04 | 2.17 -> 2.17 | 0.87 -> 0.87 | +0.000 (-0.004, +0.002) | 0 | 2.15 | 30 |
| 2025-07-09 Evelyn | R25-223 | 23 | 50,199 | 13,094 | 26.08 | 1.16 -> 0.20 | 1.15 -> 0.12 | -0.962 (-1.466, -0.328) | 23 | 1.24 | 37 |
| 2025-08-25 | R25-264 MASH | 40 | 122,066 | 64 | 0.05 | 8.01 -> 8.02 | 8.43 -> 8.44 | +0.003 (+0.000, +0.032) | 0 | 8.01 | 77 |
| 2025-09-24 | R22-063 | 25 | 47,397 | 26 | 0.05 | 6.71 -> 6.71 | 6.97 -> 6.97 | +0.003 (+0.000, +0.015) | 0 | 6.68 | 53 |
| 2025-11-14 | R25-345 | 24 | 59,052 | 55 | 0.09 | 8.76 -> 8.76 | 8.57 -> 8.57 | +0.005 (+0.000, +0.022) | 0 | 8.62 | 58 |
| 2026-04-20 CCl4 | R26-122 CCl4 | 37 of 38 | 41,040 | 85 | 0.21 | 0.15 -> 0.15 | 0.14 -> 0.13 | -0.000 (-0.005, +0.001) | 0 | 0.15 | 23 |
| P273 Christina | R26-041 | 30 | 104,943 | 110 | 0.10 | 8.02 -> 8.02 | 9.10 -> 9.10 | +0.006 (+0.000, +0.045) | 0 | 8.05 | 82 |
| **all** | | 259 of 260 | 658,469 | 16,648 | 2.53 | 4.68 -> 4.60 | 3.50 -> 3.50 | -0.077 (-1.466, +0.232) | 29 | 4.66 | 57 |

(`fat` in %, mean and median over slides, each slide tissue-weighted over its
tiles; `%` is the pooled flagged fraction of tiles; `survey mean` is the
60-tile `macro_pct` the cohort table carried.) Tissue-weighted within batch,
Evelyn's flagged tiles hold 25.7% of its tissue area and 75.7% of its
detected macro droplets; outside Evelyn the flagged tiles hold 0.06% of the
tissue (Jaya 1.71%) and 0.06% of the droplets (Jaya 1,472 of 2.5 M; CCl4 112
of 30,721, 0.36%, the one batch where the droplet count is small enough for
that to register at all -- 0.001 pp).

**The survey was a good estimator of the detector.** Per batch, the 60-tile
mean and the all-tile mean agree to 0.14 pp or better on every batch but
Celina (4.73 vs 5.12 on 8 slides); over the 259 slides the Spearman
correlation of `survey_macro_pct` with the all-tile fat is 0.992. So the
cohort table's numbers were right about what the detector sees on every
batch; only Evelyn's column was wrong about what it is.

**Slides flagging more than 5% of their tiles outside Evelyn: none.** The
maximum is `R25-079_28_HE` (4.4%, §4-5). Per batch the most-flagged slide
is at 0.23% (Celina), 0.43% (04-29), 0.54% (08-25), 0.27% (09-24), 0.52%
(11-14), 0.85% (CCl4), 0.68% (Christina). The 216 newly run slides flag 731
of 500,778 tiles (0.15%; 424 at p > 0.9); 87 of them flag nothing and 194
flag five tiles or fewer. The four most-flagged new slides, from their
montages (on Fir, `nonliver_montage.png`):

- `R25-079_3_HE` (Jaya; 188 of 7,920, 2.4%, 178 at p > 0.9): slide-edge
  tiles whose upper half is black scanner background over steatotic liver,
  §4's `dark` class, every one at p = 1.00 and fat 0.0%. Borderline: blood in
  a lumen, a coverslip-edge smear of erythrocytes, a lymphoid aggregate, a
  blurred edge. The unflagged p < 0.1 tiles are steatotic liver at 1.8-11.5%
  fat. Slide fat 3.23 -> 3.30.
- `R26-041-19` (Christina; 22 of 3,219, 0.7%): a dense lymphoid mass and
  frank blood at p 0.77-1.00; borderline, blood, a vessel wall and loose
  connective tissue. Unflagged: liver at 1.3-4.3%. 3.44 -> 3.46.
- `R26-122-33_HE_92` (CCl4; 8 of 1,283): two near-empty tiles, a fragment of
  gut mucosa with crypts (p 0.89), a clot, and two sheets of inflammatory
  cells. Unflagged: liver. 0.229 -> 0.229.
- `R25-264-40` (MASH; 13 of 2,419): hilar adipose tissue and thick-walled
  vessels and ducts at p 0.76-0.96. The adipocyte tiles read as 1.6-2.7%
  "fat" to the detector, which is exactly the tile to drop. 8.18 -> 8.21.

Everything these four catch is non-liver or unusable; nothing they leave at
p < 0.1 is. They move their slides by at most +0.07 pp.

**Runtime.** 217 tasks at `%40`, submitted 23:21:20, last task ended
23:29:20: **8 minutes wall**. 216 `COMPLETED`, elapsed 14 s to 3 min 1 s per
task (median 52 s; the slide itself 10-175 s: CCl4 and 04-29 slides 10-66 s,
Jaya and Christina 36-175 s), 45 tiles/s per task (26-72), 0 per-tile
errors, candidate tile
count equal to the survey's `cand_tiles` on all 259 slides. 28.2 core-hours
for the 217 (`sacct`), 32.9 core-hours for all 259 (slide-seconds x 8).
Peak RSS 3.05 GB on the largest slides (1.5-1.8 GB in the 43-slide run); the
16 GB / 1 h request stands. One `FAILED`: task 156, `R26-122-14_HE`,
`OpenSlideUnsupportedFormatError: Unsupported or missing image file` at 3 s,
the same slide the survey could not open -- a bad file, not a transient, so
not resubmitted; `cohort_corrected.csv` carries it with `run = False`. The
per-tile `nonliver_tiles.csv` (3-11 MB per slide, ~1.5 GB in all) and the
montages stay on Fir under `$MASHPATH_OUT/nonliver_slides/<slide>/`; only
the 259 `nonliver_summary.json` are in `outputs/hitl/nonliver/wholeslide/`.

```
# Fir: nonliver_slides_rest.txt = the survey's slides (group/slide -> the
# .svs under $MASHPATH_SLIDES/<group>/) minus those with a nonliver_summary.json
sbatch --array=1-217%40 cluster/nonliver_slides.sbatch /scratch/$USER/nonliver_slides_rest.txt   # job 66734458
# laptop: rsync the summaries only, then
.venv/bin/python -m mashpath.hitl.nonliver_slides aggregate --src outputs/hitl/nonliver/wholeslide --name wholeslide_all
.venv/bin/python -m mashpath.hitl.nonliver_slides cohort --slides outputs/hitl/nonliver/slides_wholeslide_all.csv \
    --survey outputs/zonation/survey_9batches_vessel_zoned.csv        # cohort_corrected.csv, cohort_corrected_batches.csv
.venv/bin/python figures/make_nonliver_cohort_figure.py              # figures/nonliver_cohort.{png,pdf}
```

**Caveat: blood and debris recall.** §6 and the corrector doc's §10.6 still
hold: the filter was built on model-reviewer tile calls, and its recall on
blood, clot and debris was weak on the export. The montages above show those
classes arriving at p 0.5-0.9, i.e. at the threshold, so tiles of the same
kinds sit below it unflagged, and **the 0.08% outside Evelyn and Jaya is a
floor on how much non-liver those batches carry, not an estimate of it.**
What the run does establish is the direction and the size of what is
missed: a blood or debris tile holds no droplets, so leaving it in
under-counts fat (it inflates the tissue denominator), and catching it would
move a slide up, as the Jaya slides moved, by an amount bounded by the
tissue those tiles cover -- for the seven batches outside Evelyn and Jaya
that is a fraction of a percent of the tissue and a few thousandths of a
percentage point of fat. The cohort table is not waiting on a better blood
filter. It was waiting on Evelyn, and that row is now 0.20%, with the two
slides of §6 caveat 3 (R25-223-12 at 1.00%, R25-223-17 at 0.70%) still the
first for a pathologist to open.

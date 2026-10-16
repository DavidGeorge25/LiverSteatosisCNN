# The watershed on all nine staining runs, and the student pair it was for

Written 2026-09-26. `STEATOSIS_WHAT_IS_MISSED.md` recommended `ws + vessel`
from two cohorts on one staining run and said, as item 3 of "What to do", that
it must be confirmed on the other staining runs before it ships — reporting a
distribution rather than a mean. This is that confirmation, and the matched
training run it gates.

## 1. How: re-label the export, not the slides

200 of the 259 slides live only on Fir, and Fir needs an interactive login. But
the flat export already holds everything the teacher consumes — the level-0 RGB
tile as lossless PNG and the tissue mask it was measured against — so
`mashpath/features/steatosis/relabel.py` re-runs the 9-member ensemble over
`dataset_v2` and `dataset_v2_reserved` on a laptop and writes only
`labels/` and `confidence/` (images and tissue are symlinked).

**Control:** with the export's own `config_used.yaml`, 400 of 400 tiles
reproduce the v2 labels byte for byte. Every difference below is the teacher.

| teacher | configs on top of the v2 export config | where |
| --- | --- | --- |
| v2 | — | `outputs/dataset_v2` |
| v3 | `vessel.yaml`, `hepatocyte_cap.yaml` | `outputs/dataset_v3_local{,_reserved}` |
| v4 | v3 + `watershed.yaml` | `outputs/dataset_v4_local{,_reserved}` |

v3 here is the same teacher as Fir's `dataset_v3`, but derived from the v2
tiles rather than re-exported, so it is the same 38,850 tiles as v2 and v4.
~23 min per variant at 9 workers.

## 2. Results — `python -m mashpath.labelview.teacher_compare`

Slide fat is tissue-weighted over the 150 exported tiles per slide. Cohort is
the manifest's derived cohort (v2 tile mean under 1% = negative).

| batch | +slides | pos v3 | pos v4 | rel. gain | pos tiles moved | neg v3 | neg v4 | top-10% share of neg cost | ρ v3/v4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evelyn 07-09 | 16 | 1.24 | 1.81 | +46% | 34% | 0.78 | 1.15 | 86% | 0.96 |
| Jaya 03-07 | 24 | 4.09 | 4.57 | +12% | 64% | 0.68 | 0.72 | 96% | 1.00 |
| 04-29 | 19 | 4.45 | 4.95 | +11% | 69% | 0.24 | 0.27 | 100% | 0.99 |
| 09-24 | 25 | 6.48 | 7.82 | +21% | 93% | — | — | — | 0.98 |
| Christina 02-13 | 29 | 8.09 | 8.91 | +10% | 88% | 0.14 | 0.17 | 97% | 0.99 |
| 08-25 | 37 | 8.39 | 9.73 | +16% | 88% | 0.44 | 0.47 | 86% | 1.00 |
| 11-14 | 23 | 9.01 | 10.05 | +11% | 84% | 0.40 | 0.42 | 100% | 0.98 |
| CCl4 | 0 | — | — | — | — | 0.125 | 0.161 | 100% | 0.92 |
| R22-354 (reserved) | 4 | 10.06 | 11.85 | +18% | 98% | 0.09 | 0.12 | 100% | 0.95 |

Full tables: `outputs/teacher_compare/{per_batch,slides,tiles}.csv`, `reserved.json`.

**It reproduces on every staining run.** Gain on positive slides is +10% to
+21% relative on six of seven training batches, matching the 12–15% plateau
measured on R25-264. Evelyn's +46% is a small-denominator effect (1.24%
baseline) and matches the "<1% band gains most in relative terms" row of the
earlier distribution table. The **cost is concentrated on every batch**: the
top 10% of negative tiles carry 86–100% of the floor increase everywhere,
which is what the earlier doc said had to reproduce for the cost to count as
methodological (border-cropped vascular space) rather than batch-specific. It
does. Ranking within batch is preserved (ρ ≥ 0.95 on every positive batch).

**CCl4 floor:** v2 0.163% / worst 0.403% → v3 0.125% / 0.267% → v4 0.161% /
0.296%. The watershed returns the mean floor to v2's level and keeps most of
v3's improvement on the worst slide.

**Reserved R22-354 (the one non-self-graded measurement):**

| | chow mean | chow max | NASH mean | NASH min | AUC | Cohen's d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 | 0.116 | 0.185 | 10.11 | 7.94 | 1.00 | 9.11 |
| v3 | 0.089 | 0.117 | 10.06 | 7.89 | 1.00 | 9.13 |
| v4 | 0.115 | 0.155 | 11.85 | 9.80 | 1.00 | 10.70 |

**And the ratio says the opposite, as it did before.** Positive mean over CCl4
floor: v3 51.6 : 1, v4 45.9 : 1; the marginal rate v3 → v4 is +0.93 pp for
+0.036 pp = 26 : 1, below the 51.6 baseline. This is the same split verdict
`STEATOSIS_WHAT_IS_MISSED.md` recorded under ownership (47 : 1 vs 78.5), now on
nine staining runs: the separation ratio prefers no watershed; completeness,
the reserved effect size and the direction the disease cohort moves prefer it.
It remains a judgment, now with every batch's numbers on both sides.

The one batch to watch is Evelyn: its derived-negative slides rise 0.78 →
1.15%. Those slides are "negative" only by the <1% rule, with no metadata, so
this may be real mild steatosis being recovered or may be cost — the metadata
request in `LIMITATIONS.md` would settle it.

## 3. The students: eight folds on v4 labels (2026-09-27)

A laptop pair (v3 vs v4, CCl4 fold, 16 filters) was started and stopped after
~3 epochs — too slow and too loud, and redundant: Fir already had the full-size
v3 run. The v4 labels built here were copied to `/scratch/$USER/outputs/dataset_v4`
(tile ids identical to Fir's `dataset_v2`, manifest differs only in row order,
spot-checked by checksum) and trained as `lobo_v4_certainty`, job 61824008:
8 folds, H100, 19–30 min each, **exactly the recipe of `lobo_v3_certainty`**
(defaults: 32 filters, 256 px, 15 epochs, certainty BCE + soft Dice). So the
v3 → v4 column difference is the watershed and nothing else.

`python -m mashpath.train.compare_runs v2=outputs/unet/fir_lobo_certainty_bce v3=outputs/unet/fir_lobo_v3_certainty v4=outputs/unet/fir_lobo_v4_certainty`
→ `outputs/unet/compare/{runs,folds}.csv`

| student on | worst AUC | Cohen's d mean (min) | chow mean / worst | NASH mean / min | CCl4 floor mean / worst | teacher floor | dice mean (worst) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v2 labels | 1.000 | 9.86 (8.56) | 0.123 / 0.218 | 10.93 / 8.02 | 0.125 / 0.311 | 0.166 / 0.445 | 0.835 (0.632) |
| v3 labels | 1.000 | 9.66 (8.40) | 0.090 / 0.209 | 10.64 / 7.76 | **0.099 / 0.247** | 0.127 / 0.315 | 0.848 (0.671) |
| v4 labels | 1.000 | **11.10 (10.40)** | **0.086 / 0.137** | **12.49 / 10.09** | 0.148 / 0.330 | 0.165 / 0.352 | 0.822 (0.631) |

Chow/NASH columns are the reserved R22-354 mice, fold-averaged (worst = over
all folds); the floor is the CCl4 fold only.

**The labels' trade-off carries into the model intact.**

- *Diet separation improves on every fold.* NASH reads higher on all 8 folds
  (12.34–12.76% vs 10.11–11.20%), chow does not move (0.086 vs 0.090 mean), and
  the v4 student's **worst** fold (d = 10.40) beats the v3 student's **mean**
  (9.66). The one v3 outlier fold — `2025-11-14`, chow 0.209% — reads 0.137%
  under v4, so worst-case chow improves too.
- *The floor regresses.* 0.099 → 0.148% mean, 0.247 → 0.330% worst, on the one
  student that never saw CCl4. Still far under the 0.5% zero line, and the
  student still beats its own teacher (0.148 vs 0.165), but it is worse than
  either v3 or v2 students on this column.
- *Agreement dips on Evelyn:* dice 0.797 → 0.652 on that held-out fold — the
  batch where §2 already flagged the watershed as least certain. Agreement,
  not accuracy.

**What to quote.** Not the gap ratio. Quote d with the floor beside it: v4 buys
+1.4 d on the only non-self-graded measurement for +0.05 pp of floor. Which
matters more is a lab decision — and the 40-tile annotation would settle it
directly, since it is exactly the question of whether the recovered grey-layer
area is fat.

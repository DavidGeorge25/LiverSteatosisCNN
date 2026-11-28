**Supplementary Figure S2. Three teacher revisions on the same tiles, and how each carries into the students trained on it.**

All three teachers label the identical 38,850 exported tiles (the v2 export re-labelled; under v2's own configuration 400 of 400 control tiles reproduce byte for byte). v2, the tuned 9-member parameter ensemble; v3, v2 plus a vessel-lumen guard and a hepatocyte-size cap; v4, v3 plus watershed splitting of touching droplets.

**(A)** Mean macrovesicular fat on fat-positive slides (v2 slide mean ≥ 1%) per staining run under each teacher; n, positive slides per run. v2 and v3 nearly coincide on positive slides (grey under blue). Watershed splitting (v3 to v4) raises fat on every run, by +10% to +21% relative on six of the seven training runs, +46% on 2025-07-09 (a small 1.24% baseline) and +18% on the reserved R22-354 run, while within-run slide rank order is preserved (Spearman ρ v3/v4 ≥ 0.95 on every run with positive slides). Slide fat is tissue-weighted over 150 tiles per slide.

**(B)** The 37 CCl₄ slides under each teacher; bar, mean. Mean / worst slide: v2 0.163% / 0.403%, v3 0.125% / 0.267%, v4 0.161% / 0.296%. The watershed returns the mean floor to v2's level and keeps most of v3's improvement on the worst slide.

**(C)** Students trained on each label version with an identical recipe (eight leave-one-batch-out folds each): Cohen's d for chow vs NASH on the reserved R22-354 mice, one dot per fold; bar, mean. Mean (minimum): v2 9.86 (8.56), v3 9.66 (8.40), v4 11.10 (10.40). The v4 students' worst fold exceeds the v3 students' mean. AUC is 1.000 on every fold of every run.

**(D)** CCl₄ floor of the one fold per run that never saw CCl₄, against that version's teacher on the same held-out tiles (unweighted tile mean, hence small differences from B). Circle, mean slide; triangle, worst slide; open grey, teacher; filled, student. Teacher / student mean: v2 0.166% / 0.125%, v3 0.127% / 0.099%, v4 0.165% / 0.148%; worst slide: v2 0.445% / 0.311%, v3 0.315% / 0.247%, v4 0.352% / 0.330%. Every student reads below its own teacher on both.

The trade-off is a judgment, not a measured optimum: v4 buys a larger effect size on the only non-self-graded measurement (C) for a small rise in the fat-free floor relative to v3 (B, D). Without a reference segmentation, whether the extra area recovered by splitting is fat cannot be measured directly.

*Sources: `outputs/teacher_compare/{per_batch,slides}.csv`; `outputs/unet/compare/{folds,runs}.csv`. Script: `figures/paper/make_figS2_teacher_versions.py`.*

**Deck caption:** Each improvement to the labelling rules carried through to the trained models; splitting touching droplets helped most.

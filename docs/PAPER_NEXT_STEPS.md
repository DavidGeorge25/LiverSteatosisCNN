# What the paper still needs, in order

State on 2026-12-09: figures 1–11 and S1–S3 drafted (`figures/paper/`, legends in
`figures/paper/CAPTIONS.md`, rebuilt by `build_captions.py`). Pathologist rounds 1
and 2 graded (`PATHOLOGIST_ROUND1_RESULTS.md`). Ordered by what a reviewer would
reject the paper for first.

## Done since 2026-11-28

- **Pathologist round 2.** 36 held-back fields in total (24 + 12), her repeat-read
  Dice 0.792 (the ceiling). The round-1+2 corrector students (`r8`) beat the
  teacher students by +0.027 [+0.007, +0.049] Dice (Fig 10C) and pass every gate: worst CCl₄
  slide 0.25% / 0.23%, AUC 1.000 in every fold (Fig 10).
- **Macro vs micro.** Recommended, on her definition (results doc): the grade
  counts macro (large and small droplet); micro is a separate field or region
  call. Her micro objects count as not-macro in every Dice. To confirm with her
  and the PI before writing.
- **A shipped model.** `outputs/unet/final_r8/seed{0,1}`: the r8 recipe on every
  batch (`cluster/unet_final.sbatch`). R22-354 chow max 0.38% / 0.29%, NASH min
  13.3% / 13.1%.
- **Whole-slide census.** The final model on every tissue tile of 259 slides
  (658,469 tiles; Fig 11). CCl₄ mean 0.13%, worst 0.41%; R22-354 chow 0.06–0.21%,
  NASH 12.0–14.8%; Spearman ρ = 0.99 against the teacher's own every-tile run.
  One slide (R26-122-14) is a truncated file.
- **Wider Liver-Quant comparison.** Both detectors on the same 120 tiles of every
  R25-264, CCl₄ and R22-354 slide (Fig 9B–D): MASH ρ = 0.996, pixel Dice 0.75;
  Liver-Quant calls more false fat on every CCl₄ slide (0.62% vs 0.17% mean);
  both separate the diets, ours with the larger effect (d 15.1 vs 10.6).

## 1. Optional pathologist round 3: microvesicular regions

- Only if the paper is to report micro as an output rather than a stated
  exclusion. She paints micro regions in the app (it supports region painting);
  12–20 fields chosen where the teacher's `micro` class is densest.
- Without it, the paper states the definition and reports macro only, which is
  what every figure already does.

## 2. Figures 3, 4 and 8 from full-slide values (optional)

- They use 60- or 120-tile samples. The census (Fig 11) and the teacher's
  every-tile run (`outputs/hitl/nonliver/cohort_corrected.csv`) agree with them
  in rank (ρ = 0.99), so this is a robustness note in the text, not a redraw,
  unless a reviewer asks.

## 3. Writing

- Methods: teacher (rule set, ensemble, tuning on CCl₄), students (LOBO, recipe),
  loop (app, corrector with the asymmetric flip-in threshold set on CCl₄,
  protocol and its deviations, `PATHOLOGIST_LOOP_PROTOCOL.md` §10), statistics
  (paired slide bootstrap, the one output rule: ≥ 0.5, components under 150 px
  dropped), final model and census.
- Every model-reviewed number (Figs 6, 7, S3) stays labelled as such; the
  pathologist's numbers replace them wherever she has read the same thing.

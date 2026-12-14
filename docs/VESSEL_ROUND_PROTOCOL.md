# Round r9: false fat on vessels (protocol, fixed before any result)

Written 2026-12-14, before the review and before any r9 student exists.

## Why

On the pathologist's 36 held-back fields the round-2 students (r8) miss 27% of
her fat and 14% of their own fat is fat she did not call (pooled). Vessels and
sinusoids are the largest single class she removed from the pseudo-labels (17%
of their fat area, round 1), and false fat on fat-free tissue (CCl4 lumens,
specks) is most of the student's per-field deficit (STEATOSIS_TRAINING.md §8f).
§8f also explains why relabelling alone has not fixed it: under the shipped
`--legacy-batch-weight` recipe a fat-free crop is trained only in proportion
to its batch-mates' fat, so a lumen the label already leaves empty costs the
student nothing to paint.

## What is done

1. **Mine** (`mashpath.hitl.mine`). r8 seed 0 predicts every tile of
   `dataset_r8corr` with the fold that held its batch out (output rule ≥ 0.5,
   components < 150 px dropped). The 400-tile reference pool and the
   pathologist's own reviewed tiles are excluded. Every predicted component and
   every label component gets label overlap, red-cell ring fraction and the
   size of the white space it touches.
2. **Pick** (`mashpath.hitl.vessel_round pick`), 240 tiles: per batch, the
   highest-scoring tiles (predicted fat outside the label, weighted up for
   vessel evidence and for empty-label tiles), plus a random draw.
3. **Review**, model-reviewed (Claude vision, `REVIEWER_PROMPT.md` in the
   round directory): every numbered object gets fat_macro / vessel / clearing /
   artifact / nonliver / unsure. These are **model-reviewed labels, not ground
   truth**.
4. **Apply** (`vessel_round apply`): predicted-only objects called fat are
   added to the label; label objects called not-fat are removed (confidence set
   to 0 / 255 on changed pixels); tiles with a predicted-only object called
   not-fat are listed as hard negatives. Result: `dataset_r9v`.

## Arms (leave-one-batch-out, 8 folds, seeds 0 and 1, the r8 recipe otherwise)

| arm | labels | training change |
| --- | --- | --- |
| r8 (baseline, exists) | dataset_r8corr | none |
| **r9lab** | dataset_r9v | none: isolates the relabel |
| **r9neg** | dataset_r9v | `--empty-penalty 0.05 --empty-topk 150`, hard negatives `--oversample-factor 4` (fit order shuffled once by seed) |

`--empty-penalty`: each crop whose label is empty adds −log(1 − mean of its 150
most confident pixels), averaged over the batch and not scaled by the batch
weight; the legacy part of the loss is rebuilt unchanged. 0.05 was fixed from a
unit check (one 150 px false droplet at p = 0.9 in a 16-crop batch costs about a
quarter of a typical batch loss), not tuned on any grade.

## Grading (unchanged from round 2)

`mashpath.hitl.floorcal` on the pathologist's 36-field answer key
(`reference/r2_path`), the 37 CCl4 slides (CCl4 fold) and the R22-354 mice,
default output (0.5, 150 px), both seeds.

* **Primary:** mean per-field Dice, paired by field against r8, two seeds
  pooled, 95% slide bootstrap.
* **Secondary:** pooled Dice, missed fat %, wrong fat %, field fat r, grade
  agreement.
* **Gates:** worst CCl4 slide ≤ 0.35%; chow vs NASH AUC 1.000 in every fold;
  highest chow mouse reported.

**Decision rule.** An arm replaces r8 only if (a) its wrong-fat % is lower than
r8's in both seeds, (b) the lower bound of its primary Δ is above −0.01, and
(c) it passes the CCl4 gate in both seeds. If both arms qualify, the one with
the larger primary Δ. Otherwise r8 stays, and the result is reported as it is.

## Deviations

1. **2026-12-14, during the review, before any r9 student existed.** The review
   showed that most objects the r8 student predicts outside the label are real
   droplets the label misses, including whole steatotic tiles with an empty
   label (pale or grey stains, where the detector's white threshold finds
   nothing), and that true vessels are mostly on CCl4. An empty-crop penalty on
   every empty-label crop would therefore charge the student for correct fat.
   The r9neg term is restricted (`--empty-penalty-ids`) to crops from tiles
   known to be fat-free: the round's hard negatives, every CCl4 tile, and the
   tiles the non-liver filter flags (`outputs/hitl/nonliver/flagged.txt`).
   Weight (0.05), top-k (150) and the oversampling are unchanged. On the CCl4
   fold the CCl4 tiles are held out, so its CCl4 gate stays a held-out test.
   Also observed: the red-cell ring test (`ery_frac` ≥ 0.05) mostly fires on
   strongly eosinophilic cytoplasm, not on vessels, so the "vessel" stratum
   is in practice a strongly-stained-tissue stratum.

**Supplementary Figure S3. Where the student disagrees with the reviewers: false fat on fat-free tissue, not missed droplets.**

The v5 student (seed 0; each tile predicted by the leave-one-batch-out fold that held its batch out) on held-back REFERENCE tiles, against the consensus of two model reviewers (blue outline; **model-reviewed, not ground truth**). Yellow, the student's predicted fat. Labels give the staining batch and tile Dice. Tiles are 512 × 512 px (254 µm); scale bar, 50 µm.

**Row 1.** Fat invented on fat-free liver (empty consensus, not lung). Left two: vessel lumens on CCl₄ liver called fat, Dice 0; no area filter removes these without also removing droplets. Right two: specks under 150 px (circled), which the minimum-component filter of Fig. 7B removes, taking those tiles from Dice 0 to 1. Of the 142 reference tiles with an empty consensus the student paints fat on 73; the 150 px filter returns 24 of them to Dice 1.
**Row 2.** The tiles with the most consensus fat the student missed: the misses are a few large or irregular droplets (open blue outlines) on otherwise near-complete predictions (Dice 0.86–0.93).
**Row 3.** The tiles with the most invented fat are all lung on the 2025-07-09 batch (Supplementary Fig. S1): alveolar spaces called fat, Dice 0.
**Row 4.** The largest boundary-only disagreements (boundary pixels ≥ 50% of the disagreement): the student's outlines run 1–2 px inside the reviewers' (Dice 0.89–0.94).

Rows 2–4 are chosen by the rule in `mashpath.hitl.student_errors.pick_rows` (most missed pixels, most invented pixels, largest boundary error; Row 1 takes its two lumen tiles from that rule's lowest-Dice non-lung tiles and adds the two largest-speck tiles the filter fixes). On fat-bearing tiles the student's Dice (0.895) is within 0.03 of its training labels; 66% of its overall deficit against the reviewers comes from tiles with an empty consensus (`docs/STEATOSIS_TRAINING.md` §8f).

*Short version:* The student's remaining errors are vessel lumens and specks on fat-free liver (row 1) and lung alveoli (row 3); missed droplets and outline tightness (rows 2, 4) are small. Model-reviewed consensus, not ground truth.

Sources: `outputs/hitl/student_errors/v5_tiles.csv`, `v5_pred.npz`; `outputs/hitl/student_eval/consensus.npz`; `outputs/hitl/minarea/reference_minarea150_tiles.csv`. Script: `figures/paper/make_figS3_student_errors.py`.

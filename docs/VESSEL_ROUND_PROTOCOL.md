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

# Round r10: scaled review and not-fat masks (fixed 2026-12-15, before any r10 student)

**Arm A of r9 (labels only) did not beat r8**: per-field Dice −0.007 [−0.016, −0.001],
3 fields better / 14 worse, worst CCl4 slide 0.30 / 0.59% (seed 1 graded locally,
seed 0 on Fir). 154 relabelled tiles in 37,000 are within training noise, and under
the legacy recipe a label of "not fat" on a lumen costs the student nothing to
ignore. r10 therefore changes the loss as well as scaling the labels.

**Review.** A ranker (`mashpath.hitl.ranker`, gradient boosting on the mined object
features, fitted on the 3,050 r9 verdicts) picked 1,500 tiles whose objects it was
least sure of, spread over batches (≤ 300 per batch, 120 for CCl4 and Evelyn).
60 Claude reviewers judged 25,751 objects (fat_macro 16,453; clearing 3,924;
fat_micro 3,240; nonliver 1,791; vessel 285; artifact 18; unsure 40). Refitted on
both rounds (28,754 objects): tile-grouped CV AUC 0.887; of objects it puts below
p = 0.01, 0.3% are not fat; of those at p ≥ 0.97, 99.9% are. Chunk QC: no chunk
disagrees with the ranker by more than 2 SD in a way its content does not explain.
All of these are **model-reviewed or model-derived labels, not ground truth**.

**Training change.** `--neg-dir negatives --neg-weight 0.05`: a per-pixel term,
mean of −log(1 − p) over pixels a reviewer (or, in r10auto, the ranker at
p ≥ 0.97) called not fat, not scaled by the batch weight, so a lumen or clearing
inside a fatty crop is charged too. Kept from r9neg: the restricted empty-crop
term (0.05, top-150, known fat-free tiles) and ×4 oversampling of tiles with a
not-fat mask.

| arm | labels | not-fat masks |
| --- | --- | --- |
| **r10rev** | r8 labels + every r9/r10 verdict (fat added, not-fat removed) | reviewed objects only |
| **r10auto** | r10rev + ranker on unreviewed tiles: predicted-only objects at p < 0.01 added | + ranker objects at p ≥ 0.97 |

Two seeds, eight leave-one-batch-out folds, r8 recipe otherwise. Grading and the
decision rule are those of r9 (primary: per-field Dice paired against r8, two
seeds, slide bootstrap; adopt only if wrong fat falls in both seeds, the primary
Δ lower bound is above −0.01, and the worst CCl4 slide stays ≤ 0.35%). All
computation on Fir.

**Datasets built (Fir, 2026-12-15).** r10rev: 1,731 tiles changed, +7.95 M px
fat added, −0.30 M px removed, not-fat masks on 1,554 tiles (5.6 M px).
r10auto: 10,783 tiles changed, +16.7 M px added, −0.38 M px removed, not-fat
masks on 2,916 tiles (8.5 M px). Every listed object matched a component.
r10rev_s0 folds 1–3 trained and saved their checkpoints, then crashed
predicting R22-354 (the reserved set has no negatives/); fixed in 32999e8
before the other folds started. Grading reads the checkpoints only, so these
three folds are graded like the rest.

## Round r9 result (graded on Fir, 2026-12-15)

| arm (seed 0 / 1) | per-field Dice | Δ vs r8 [95% slide CI] | pooled Dice | missed % | wrong % | worst CCl4 % | top chow % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r8 | 0.392 / 0.388 | | 0.802 / 0.782 | 25.4 / 27.8 | 13.3 / 14.8 | 0.25 / 0.23 | 0.40 / 0.24 |
| r9lab | 0.384 / 0.381 | −0.007 [−0.016, −0.000] | 0.781 / 0.783 | 28.8 / 29.3 | 13.6 / 12.1 | 0.30 / **0.59** | 0.23 / 0.34 |
| r9neg | 0.382 / 0.390 | −0.005 [−0.055, +0.066] | 0.776 / 0.798 | 30.6 / 29.2 | **11.9 / 8.6** | **0.23 / 0.14** | **0.14 / 0.12** |

Neither arm meets the decision rule; r8 stays. r9lab: the relabel alone is
noise and seed 1 fails the CCl4 gate. r9neg does what it was built for (wrong
fat down in both seeds, CCl4 and chow false fat halved) but trades it for
missed fat (+3 to +5 points), so per-field Dice is unchanged and its CI is wide
(the two seeds differ). Interpretation, for r10: the student now refuses
non-fat but learns from labels that miss much real fat, so the missed fat in the
labels is the binding constraint. A local regrade of r9lab seed 1 agrees with
Fir to within 21 px per field (56% of fields identical).

## Round r10 result (graded on Fir, 2026-12-16)

| arm (seed 0 / 1) | per-field Dice | Δ vs r8 [95% slide CI] | pooled Dice | missed % | wrong % | worst CCl4 % | top chow % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r8 | 0.392 / 0.388 | | 0.802 / 0.782 | 25.4 / 27.8 | 13.3 / 14.8 | 0.25 / 0.23 | 0.40 / 0.24 |
| r10rev | 0.339 / 0.386 | −0.028 [−0.092, +0.053] (2 better, 17 worse) | 0.674 / 0.735 | 44.0 / 38.3 | 15.5 / 9.1 | 0.22 / 0.19 | 0.17 / 0.19 |
| r10auto | 0.345 / 0.376 | −0.029 [−0.094, +0.051] (2 better, 17 worse) | 0.747 / 0.724 | 37.0 / 40.4 | **8.4 / 7.9** | **0.17 / 0.10** | **0.10 / 0.11** |

Neither arm meets the decision rule; r8 stays. r10auto has the lowest false fat
of any run so far (wrong fat about half of r8's, CCl4 and chow false fat
halved or better), but misses 10–13 more points of the pathologist's fat. It is
not an output-threshold shift: at p ≥ 0.3 the missed fat is 36–39% for both arms
(r8 24%). All checkpoints (8 per run) were graded.

Likely cause (not yet tested): the not-fat masks are mostly not vessels. By
area of reviewed not-fat objects: nonliver 47%, clearing 25%, fat_micro 18%,
vessel 8%, artifact 1%. Clearing and small droplets are what the pathologist
often draws as fat, so the pixel term taught the student to drop them.

# Round r11: not-fat masks for vessels, non-liver and artifacts only (fixed 2026-12-16, before any r11 student)

One arm, **r11ves**: the r10rev labels and recipe, except that only vessel,
nonliver and artifact verdicts become not-fat masks (and are removed from the
labels); clearing and fat_micro objects are left as the label has them
(`build_r10 --neg-classes vessel,nonliver,artifact`). Two seeds, eight folds,
graded against r8 under the r9 decision rule. Built, trained and graded on Fir
(`cluster/r11_submit.sh`). This round is chosen after seeing r10's reference
grades, so any gain it shows carries that selection.

# Autonomous search, 2026-12-16 to 12-17 (fixed before any of its results)

The user asked for a 24-hour unattended search for the best model. Choosing
among many arms on the 36 held-back fields would wear them out as a test, so
from here on:

**Selection set.** The pathologist's 69 work fields from rounds 1 and 2 (active,
negative and random roles; `mashpath.hitl.work_set` →
`outputs/hitl/reference/work_path`): 43 slides, none shared with the held-back
fields, 29 fields above 5% fat. Training-allowed (the corrector was fitted on
them), so out-of-fold predictions on them are a fair way to choose, not a clean
test. `floorcal --work` grades every run on them; `arms --set work` reports.

**Selection rule.** Rank candidates (a training arm plus an inference setting:
single seed, seed ensemble, TTA) by work-field pooled Dice (seeds averaged),
with the paired slide-bootstrap Δ vs r8 as the guide, subject to the gates on
every seed: worst CCl4 slide ≤ 0.35%, top chow mouse ≤ r8's worst seed (0.40%),
chow-vs-NASH AUC 1. Per-field work Dice, missed and wrong fat are reported
beside it. The output rule stays p ≥ 0.5, components ≥ 150 px unless a
different (t, a) is chosen on the work fields under the same gates; any such
choice is fixed before the final test.

**Final test, once.** The best candidate is compared with r8 on the 36 held-back
fields under the r9 decision rule. Held-back numbers for arms after r11ves are
not looked at before that pick. r11ves keeps its own pre-registration (graded
on the held-back fields as planned) and is graded on the work fields too.

**Sanity check of the selection set.** Past arms (v4, r8, r9lab, r9neg,
r10rev, r10auto) are regraded on the work fields; if their order there
disagrees badly with the held-back order, that is reported.

**Wave 1 arms** (all on the r10 review verdicts, masks only for vessel /
nonliver / artifact, since she counts small droplets as fat):
- r12micro: fat_macro and fat_micro predicted-only objects added as fat; r11ves loss (not-fat masks 0.05, empty-crop term, ×4 oversampling).
- r12add: the r12micro labels with the plain r8 recipe (no not-fat masks, no empty-crop term, no oversampling).
- r12addE: the r12micro labels with the empty-crop term and oversampling only (r9neg's loss).
Inference candidates on r8: seed ensemble, seed ensemble + TTA 4.

**Also in wave 1** (r8 data and labels, only the named thing changed): r8bf48
(48 base filters instead of 32), r8c384 (384 px crops instead of 256), and r8
seeds 2 and 3.

**Wave 2, averaged models (fixed 2026-12-17 00:10 EST, before any wave-1 arm was
graded).** Mean probability over runs, graded like every other candidate:
- one seed pair per arm: r8bf48ens, r8c384ens, r11vesens, r12microens, r12addens, r12addMens, r12addEens
- r8ens4: r8 seeds 0-3
- mix4: r8 + r8bf48 (2 seeds each); mix6: mix4 + r8c384
Together with the single arms that is about 20 candidates on 69 fields, so the
best work-field score will be optimistic. An average is preferred over a single
run only if its interval against r8 excludes 0, and only one candidate goes to
the held-back test.

# Results so far, and wave 3 (written 2026-12-17 15:30 EST)

**r11ves, held-back fields (its own pre-registration): base stays.** Pooled Dice
0.753 / 0.740 against r8 0.802 / 0.782, Δ −0.046 [−0.082, −0.009]. Less wrong fat
(11.5 / 12.1 against 13.3 / 14.8%) but more missed (34 / 36 against 25 / 28%).

**Work fields, pooled Dice at the default rule, two seeds averaged:** r8 .722,
r8bf48 .710, r12micro .693 (fails the CCl4 gate), r11ves .679 (fails the chow
gate). No arm beats r8; r11ves and r12micro are below it (intervals exclude 0).

**Seed noise is as large as the differences between arms.** The r8 recipe with
four seeds: .733, .712, .695, .676 (mean .704). Seeds 0 and 1, the base of every
comparison above, are the two best of the four, so r8's .722 is partly luck and
arms within about .03 of it are not told apart. The held-back r8 numbers come
from seeds 0 and 1 too; seeds 2 and 3 are not looked at there before the final
test.

**Averages.** At their best gated (t, a): r9negens .739, mix4 .736, r8ens_tta4
.734, r8ens .733, r8ens4 .731. Against r8 seeds 0 and 1 only r8ens_tta4's
interval excludes 0 (+.012 [+.004, +.019]). The cut-offs were picked on the same
fields, so these are optimistic.

**Wave 3, one arm (fixed before it is trained): r8cos.** r8 data, labels and
loss; the step falls on a cosine to 1% over 16 epochs, no early stopping, last
weights kept (`--lr-schedule cosine`). Reason: with the constant step the dev
loss jumps several-fold between late epochs, and the kept epoch is partly luck.
Seeds 0-3, compared with r8 seeds 0-3 on the work fields (mean and spread across
seeds), and their four-seed average r8cosens4 as one more candidate. Same gates.

**Final test.** Baseline on the held-back fields: r8 seeds 0 and 1 as in the r9
rule, with the four-seed mean reported beside it.

**Small-droplet rule (added 2026-12-17, about 15:15 EST; settings chosen on the
work fields only).** Not fully blind to the held-back fields: minutes before, a
figure review had reported the current model's missed fat by droplet size on
those 36 fields (2% of objects under 7 µm found), and that may have prompted the
idea. No version of the rule had been scored on them when it was fixed. The
held-back result for the rule is therefore reported as confirmatory with this
caveat, and the candidate without the rule is reported beside it. Objects under 150 px (37 µm², about 7 µm across)
are dropped to keep false fat low on lean liver, but the pathologist counts
them. Rule: where the standard call (p ≥ 0.5, ≥ 150 px) covers at least c = 2%
of a 254 µm field's tissue, recount that field with p ≥ t2 and no minimum size;
elsewhere keep the standard call (`floorcal.context_rule`). With t2 = 0.3 every
candidate gains .022 to .034 pooled Dice on the work fields (r8ens .721 to .755,
+.033 [+.011, +.050] against r8; missed 28 to 19%, wrong 28 to 30%), the gates
hold, and c from 1 to 5% gives the same. The gain is in fields with at least 5%
fat (mean field Dice .767 to .835); fields below that do not change (.283 to
.285). The grid's edge was t2 = 0.3, so 0.1 to 0.25 are counted as well
(`T_LOW`). Choice fixed on the work fields: c = 2%, no minimum size, t2 with the
best pooled Dice for the chosen candidate. (Amended 16:30 EST, before any
held-back look at the rule: the regrade shows Dice is flat for t2 from 0.1 to
0.3, r8ens .757 .758 .757 .756 .755, while wrong fat rises from 30 to 33% as t2
drops. So: the highest t2 within .005 of the best.)

**Dropped untrained to free GPU time:** r12addE and r12addM (same labels as
r12micro, which failed).

**Final candidate, how it is chosen:** highest work-field pooled Dice with the
small-droplet rule among the averages, gates on; ties within .005 go to the
average with more r8-recipe seeds. Then one look at the held-back fields:
candidate against r8 seeds 0 and 1 (standard rule), with the four-seed mean, the
candidate without the rule, and fields above and below 5% fat beside it.

**Cut-off:** the candidate is chosen from whatever has been graded by Friday
2026-12-18 08:00 EST, then tested once.

# The pick (written 2026-12-17 20:20 EST, before any held-back look at it)

**Cut-off moved forward to now.** Everything is graded except r8c384ens and mix6,
which wait on r8c384_s1; that run has not started in 30 h of queue and will not
be graded by Friday 08:00. They are cancelled. The parts already graded give no
sign they would lead (mix4, which holds r8c384_s0's partner arm, is .749).

**Averages with the small-droplet rule, work fields** (t2 = the highest within
.005 of each one's best; Δ against r8 seeds 0 and 1):

| average | t2 | pooled Dice | Δ vs r8 [95% CI] | worst CCl4 % | top chow % |
|---|---|---|---|---|---|
| r8ens (r8 seeds 0, 1) | 0.3 | .755 | +.033 [+.011, +.050] | .23 | .27 |
| r8cosens4 (cosine, seeds 0-3) | 0.25 | .752 | +.030 [−.003, +.057] | .18 | .15 |
| mix4 | 0.3 | .749 | +.027 [−.003, +.052] | .25 | .22 |
| mix8 | 0.3 | .743 | +.020 [−.012, +.047] | .22 | .12 |
| r9negens | 0.3 | .742 | +.019 [−.017, +.052] | | |
| r8ens4 (r8 seeds 0-3) | 0.3 | .738 | +.016 [−.013, +.040] | .23 | .16 |
| r12addens | 0.3 | .731 | +.009 [−.025, +.036] | .22 | .27 |

All pass the gates. **Candidate: r8ens with the small-droplet rule (t2 = 0.3,
no minimum size, c = 2%).** It has the highest score, wins the tie with
r8cosens4 under the tie rule, and is the only average whose interval against r8
excludes 0 (the wave-2 rule). Said plainly: r8ens is the two best of four r8
seeds, so part of its lead is luck. The cosine schedule (each of its four seeds
.746 to .751 with the rule, against r8 single seeds .676 to .733 before the
rule; less false fat on CCl4 and chow livers) is the steadier recipe and is
reported as the runner-up; it is not tested on the held-back fields.

**Final test, as fixed above (r9 decision rule).** On the 36 held-back fields,
against r8 seeds 0 and 1 at the standard call: (a) the candidate's wrong-fat %
is below that of r8 seed 0 and of r8 seed 1; (b) the 95% slide-bootstrap lower
bound of the per-field Dice Δ (candidate minus the r8 seed mean) is above −0.01;
(c) worst CCl4 slide ≤ 0.35%. All three, or r8 stays. Beside it: pooled Dice,
missed fat, the four-seed r8 mean, the candidate without the rule, and fields
above and below 5% fat. Expected risk, stated before looking: the rule raises
wrong fat on the work fields (28 to 30%), so (a) may fail even if Dice rises. If
it does, the verdict is "r8 stays" and is reported as it is.

# Final test result (run once, 2026-12-17 20:35 EST; `outputs/autorun_1216/final_test.py`, output in final_test.txt)

**r8 stays.** The candidate fails (a): wrong fat 16.4% against r8 seeds 0/1 13.3 / 14.8%.
(b) and (c) pass: per-field Dice Δ +.007 [+.002, +.014] (14 fields better, 3 worse), worst CCl4 slide 0.23%.

| 36 held-back fields | field Dice | pooled Dice | missed % | wrong % | ≥5% fat (7 fields) pooled | <5% (29) pooled |
|---|---|---|---|---|---|---|
| r8 seeds 0 / 1 | .392 / .388 | .802 / .782 | 25.4 / 27.8 | 13.3 / 14.8 | .890 / .875 | .269 / .254 |
| r8 seeds 0-3 mean | .386 | .781 | 27.7 | 15.0 | | |
| r8ens, no rule | .391 | .793 | 26.4 | 14.1 | .884 | .260 |
| r8ens + small-droplet rule | .398 | .812 | 21.1 | 16.4 | .914 | .240 |

Pooled Δ against r8 seeds 0/1 +.019 [−.007, +.036]; against the four-seed mean +.030 [+.006, +.049].
As on the work fields, the rule trades wrong fat for found fat: missed falls 5.5 points, wrong rises 2.4.
The gain is in fields with at least 5% fat; below 5% the pooled Dice drops slightly. The rule was possibly
prompted by the figure review's droplet-size table on these same fields (see above), so even the Dice gain
is confirmatory with that caveat. The averaging alone does nothing (+.001). Figures stay on r8; the trade-off
is put to Dr. Wang.

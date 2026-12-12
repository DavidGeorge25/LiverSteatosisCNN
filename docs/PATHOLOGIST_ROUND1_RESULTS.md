# Pathologist round 1 (r1_path): results

Analysis of the first expert round, run under `PATHOLOGIST_LOOP_PROTOCOL.md`.
Post hoc choices are listed in that document's §10 and labelled here.

## What she did

One pathologist (`path:EA`), 70 fields: 24 held back as the answer key, 46 to
correct. 3.2 h of active time (median 151 s a field, about 2.5× the planned
pace), 6,309 object verdicts, about 90 a field. No painted regions; confidence
left at the default 2 on every field, so it carries no information. Records:
`outputs/hitl/rounds/r1_path/path_EA.jsonl`; ingest report
`outputs/hitl/ingested/r1_path/report.md`.

## How she differs from the rule-based teacher

On her 46 work fields (`mashpath.hitl.candidates` joined to her verdicts):

- **Total fat agrees on ordinary fields, objects do not.** Her fat area over
  the teacher's: 1.02 on the 7 random fields, 1.53 on the 32 active ones
  (chosen for disagreement), 0.90 on the 7 negative ones.
- **54% of her fat area is objects the teacher rejected**: low-circularity
  droplets 25% (contested 12.6%, rejected 11.9%), 10–40 µm² `micro` objects
  9.9%, split-vote 4.3%, elongated 5.7%.
- **She removed 35% of the teacher's fat area**: vessels and sinusoids (17%
  of teacher fat), objects she called microvesicular (13%), clearing (4%).
- **No size floor in her calls.** The fraction of objects she called macro fat
  is 0.43–0.58 in every area bin from 10 to 150 µm², where the teacher's is 0
  below 40 µm². So a size tweak to the teacher would not close the gap.

## The models against her, before any of her corrections

Dice to her 24 held-back fields, each field scored by the fold that held its
batch out, predicted components under 150 px dropped (§8g convention):

| model | Dice | fat-bearing | fat bias (pp) |
| --- | ---: | ---: | ---: |
| teacher | 0.398 | 0.534 | −1.40 |
| v4 student, seeds 0 / 1 | 0.443 / 0.437 | 0.478 / 0.468 | −1.37 / −1.42 |
| v5 student, seeds 0 / 1 | 0.446 / 0.447 | 0.481 / 0.482 | −0.99 / −1.04 |

Against the model-reviewed consensus the same v5 student scored 0.72: the
stand-in reviewers were far closer to the teacher than she is.

## Primary endpoint (paired, same folds and seeds, 95% slide bootstrap)

| arm | seed 0 | seed 1 | pooled | fields better / worse |
| --- | --- | --- | --- | --- |
| retrain, her 46 fields substituted (`r7_path`) vs v4 | +0.001 | +0.010 | +0.006 [−0.001, +0.016] | 7 / 5 |
| fine-tune on her fields with replay (`ft7_path`) vs v5 | +0.051 | +0.018 | **+0.035 [+0.006, +0.080]** | 11 / 3 |

Substituting 46 corrected tiles into 37,166 teacher-labelled ones does not
move a retrained student. Fine-tuning does, and the pooled interval excludes 0.

## Secondary endpoints for the fine-tune arm (the ship gate)

| check | criterion | result |
| --- | --- | --- |
| chow vs NASH, R22-354 | AUC must not fall | AUC 1.000 in all 16 folds; Cohen's d rises in 14 of 16 folds (range 10.2–15.7 → 13.4–21.5) |
| CCl₄ worst slide | ≤ 0.35% | **fails**: seed 0 0.371%, seed 1 1.242% (bases 0.258%, 0.373%) |
| chow false fat (max mouse) | — | rises in 13 of 16 folds, to 2.8% on the 2025-11-14 fold |
| forgetting (Dice vs teacher, replay tiles) | drop ≤ 0.05 | **fails** in 13 of 16 folds (up to −0.27) |

**Not shipped.** The fine-tuned students move toward her reads on unseen
batches but start calling fat on fat-free tissue. That is the direction her
reads pull: she calls small and irregular white objects fat, and on fat-free
liver the same objects are not. The forgetting criterion partly measures the
intended change (she disagrees with the teacher on 45% of disputed objects),
so it is a poor gate once the reader is an expert; the CCl₄ and chow checks
are the ones that matter.

## Exploratory arm: the corrector fitted on her verdicts

`corrector fit --set model_micro=true` on her 46 work fields (5,727 object
verdicts, slide-grouped CV): accuracy 0.691 against the teacher's 0.546. At
its default cut-off the relabel tripled the CCl₄ label floor, so flip-ins use
0.80 and flip-outs 0.50, set on CCl₄ alone (`dataset_r7corr80`: CCl₄ 0.10% vs
teacher 0.16%; MASH batches +5 to +21%; the lung batch 1.58% → 0.09%).
Students `r7_corr_s{0,1}` (same recipe as the v4 students, 8 folds × 2 seeds):

| comparison | Dice change [95% CI] | fields better / worse |
| --- | --- | --- |
| seed 0 vs v4 seed 0 | +0.038 [+0.014, +0.066] | 10 / 2 |
| seed 1 vs v4 seed 1 | +0.022 [+0.006, +0.042] | 10 / 2 |
| **pooled vs v4** | **+0.030 [+0.012, +0.052]** | 10 / 2 |
| pooled vs v5 (the shipped student) | +0.024 [+0.009, +0.042] | 10 / 2 |

Dice to her 0.481 / 0.459 (v4 0.443 / 0.437); fat bias −0.54 / −0.73 pp
against −1.37 / −1.42 for v4, so half the under-call is gone. The only arm
whose gain clears zero in each seed separately.

| check | v4 students | corrector students |
| --- | --- | --- |
| chow vs NASH AUC, every fold | 1.000 | 1.000 |
| NASH lowest mouse | 9.8–10.0% | 12.1–12.6% |
| chow highest mouse, across folds | 0.09–0.20% | 0.42–0.97% |
| CCl₄ mean / worst slide | 0.12–0.14% / 0.28–0.29% | 0.14–0.16% / **0.48–0.51%** |

The CCl₄ mean barely moves but the worst slide exceeds the 0.35% gate, and
chow mice read 0.4–1.0% instead of 0.1–0.2%. Exploratory and over the floor,
so not shipped; but it is the arm to carry into round 2. Its remaining false
fat is a student-level problem the label floor did not predict (labels 0.10%
on CCl₄), which points at a student-level fix chosen on CCl₄ alone (an output
cut-off or minimum area), the same way the teacher was tuned.

## What round 2 should change

1. Send more fat-free fields (CCl₄, chow) so her "not fat" calls on empty
   tissue reach the training set; the negative quota was 7 of 46.
2. Ask her, in the brief, where she draws macro vs microvesicular for
   isolated 10–40 µm² objects: she split them about evenly between the two.
3. Keep fine-tuning, but with the CCl₄ floor as an early-stopping check.
4. Repeat fields (5) give her repeat-read Dice: the ceiling these numbers lack.

## Every arm under one measurement rule (2026-11-28)

The fold summaries written on Fir measure the CCl₄ and chow checks on raw
output; the primary endpoint drops predicted components under 150 px (§8g).
`mashpath.hitl.floorcal` re-measured all ten runs under the primary
endpoint's rule (`outputs/hitl/floorcal_fir/report_all.json`):

| arm | seed | Dice to her | worst CCl₄ (gate 0.35%) | highest chow | lowest NASH |
| --- | --- | ---: | ---: | ---: | ---: |
| v4 students | 0 / 1 | 0.443 / 0.437 | 0.25 / 0.24 | 0.14 / 0.18 | 9.7 / 9.8 |
| v5 students | 0 / 1 | 0.446 / 0.447 | 0.21 / 0.32 | 0.16 / 0.25 | 11.0 / 8.8 |
| retrain | 0 / 1 | 0.445 / 0.447 | 0.23 / 0.21 | 0.14 / 0.16 | 9.7 / 9.8 |
| fine-tune | 0 / 1 | 0.497 / 0.465 | 0.26 / **0.70** | 1.18 / 0.70 | 10.1 / 11.4 |
| **corrector** | 0 / 1 | **0.481 / 0.459** | **0.31 / 0.30** | 0.39 / 0.48 | 11.4 / 11.8 |

AUC 1.000 for chow vs NASH in every fold of every run.

**The corrector arm meets the primary endpoint in each seed and the CCl₄ gate
in both seeds under the same rule.** It fails the forgetting criterion as
written (Dice to the teacher falls, by design: its labels are no longer the
teacher's), which was set for the fine-tune route. It is exploratory (fitted
in round 1, cut-off set after a look at CCl₄), so the protocol's answer is
to confirm it in round 2, not to ship it from round 1. The chow maximum
rising from ~0.15% to ~0.45% is the cost to watch.

## Round 2 (2026-12-09)

Her round-2 file: 40 fields (12 new held-back, 5 blind repeats of round-1
held-back fields, 23 to fix of which 9 fat-free), 2.9 h, median 242 s a field.
`outputs/hitl/ingested/r2_path/report.md`.

**Her own consistency (the ceiling).** On the 5 repeats her two reads agree at
Dice 0.792 (one empty-vs-trace tile at 0.000), disputed-object kappa 0.897,
93% of disputed objects called the same. No model can be shown closer to her
than about 0.79.

**Her definition, in her words.** Macrovesicular has two subsets: large
droplet (one droplet fills the cell, nucleus pushed aside) and small droplet
(a few medium droplets, nucleus central, countable). Microvesicular is foamy
cytoplasm of uncountably many tiny vesicles. Where small-droplet macro and
micro are confused, a foamy cytoplasm with uncountable vesicles is micro. Her
concern: in microvesicular cells the detector outlines only the largest few
vesicles; fields 13 and 23 of round 2 show diffuse microvesicular change.

**The 12 new held-back fields** are almost all low-fat (0–2.3%), so Dice is
noisy there. Students (seed 0 / 1), default output: v4 0.288 / 0.293,
corrector 0.320 / 0.290; mean fat error v4 1.17 / 1.18 pp, corrector 0.71 /
1.10 pp (`outputs/hitl/path_errors/confirm_r2_new12.csv`). Same direction as
round 1, weak on its own.

**Keeping small components trades straight into false fat.** Re-measured on
Fir with the grid extended (`outputs/hitl/floorcal_fir2`): for the round-1
corrector students, dropping the 150 px rule lifts Dice to her from
0.481 / 0.459 to 0.544 / 0.533 (0.559 / 0.553 at a 0.3 cut-off) and removes
the fat under-call (bias −0.54 → −0.18 pp), but the worst CCl₄ slide goes
0.31 → 0.49% (0.71% at 0.3) and the chow maximum 0.39 → 0.87%. Under the
0.35% gate the 150 px rule stays. The students cannot yet tell her small
droplets from specks on fat-free tissue; that has to be learned, not
thresholded.

**Corrector refit on both rounds** (`corrector_path2`, 69 work tiles):
out-of-fold 0.720 vs the teacher's 0.536. Flip-in cut-off 0.85 set on CCl₄
labels (0.148% mean, teacher 0.157%). `dataset_r8corr`: MASH batches +3 to
+21%, the lung batch 1.58 → 0.24%, CCl₄ 0.16 → 0.15%. Students
`r8_corr_s{0,1}` training.

## Recommendation on microvesicular steatosis

Report it separately, as pathology does: the steatosis grade (0–3) counts
macrovesicular fat (large and small droplet); microvesicular is a separate
finding, present or absent, with its own clinical meaning. So (1) the macro
measure stays macro, and her micro objects count as not-macro in its Dice; a
sensitivity analysis masks her micro objects as don't-care. (2) Micro becomes
its own field-level output (none / focal / diffuse) and region area, trained
from regions she paints as microvesicular (the app supports it) or from the
field call alone, not from droplet outlines.

## All 36 held-back fields (2026-12-09)

Graded on Fir (`outputs/hitl/floorcal_fir3/report_all.json`) against her
36-field answer key (`reference/r2_path`: her 24 round-1 fields, re-built with
both reads where repeated, plus 12 new). Default output (≥ 0.5, 150 px):

| students (seed 0 / 1) | Dice | fat error (pp) | r | grade agrees | worst CCl₄ | highest chow | lowest NASH |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v4 (teacher labels) | 0.364 / 0.362 | 1.68 / 1.73 | 0.96 | 92% | 0.25 / 0.24 | 0.14 / 0.18 | 9.7 / 9.8 |
| r7 corrector, round 1 | 0.400 / 0.376 | 1.17 / 1.42 | 0.98 | 94% | 0.31 / 0.30 | 0.39 / 0.48 | 11.4 / 11.8 |
| **r8 corrector, rounds 1+2** | **0.392 / 0.388** | **1.25 / 1.40** | **0.98** | **94%** | **0.25 / 0.23** | **0.40 / 0.24** | **11.2 / 11.5** |

Paired by field, two seeds pooled, slide bootstrap: r8 vs v4 **+0.027
[+0.008, +0.050]**, 13 fields better / 4 worse; r7 vs v4 +0.025 [+0.000,
+0.051]; r8 vs r7 +0.002 [−0.009, +0.017]. AUC 1.000 for chow vs NASH in
every fold of every run.

**r8 is the candidate.** Same gain over the teacher-trained students as the
round-1 corrector, with the CCl₄ worst slide back at the v4 level (0.25 /
0.23%) and a lower chow maximum in seed 1. It meets the primary endpoint on
36 fields (12 of them new since the arm was defined), the diet check and the
CCl₄ gate. Its arm is still the exploratory one, so the confirmation is the
12 new fields plus the 24 it was not tuned on, not a pre-registered test.

**The small-component trade-off, under the gate.** With the output setting
chosen as the most permissive one keeping the worst CCl₄ slide ≤ 0.35%, r8
reaches Dice 0.424 / 0.436 and its fat bias falls to −0.23 / −0.33 pp, but a
chow mouse then reads 1.27% (seed 0). The default output is the recommended
one; the permissive setting is reported as the trade-off it is.

## Where the 36-field Dice comes from (2026-12-12)

Same per-field rows as above (`floorcal_fir3/*.pkl`, default output). 29 of the
36 fields hold under 5% fat by her reference, and on a near-empty field a few
pixels decide the Dice, so the mean is dominated by them:

| students | mean, all 36 | 7 fields ≥ 5% fat | 29 fields < 5% | pooled over all pixels | her fat found | its fat she agrees with |
| --- | --- | --- | --- | --- | --- | --- |
| v4, seed 0 / 1 | 0.364 / 0.362 | 0.792 / 0.782 | 0.261 / 0.261 | 0.738 / 0.726 | 65% / 64% | 86% / 84% |
| r8, seed 0 / 1 | 0.392 / 0.388 | 0.859 / 0.845 | 0.280 / 0.278 | 0.802 / 0.782 | 75% / 72% | 87% / 85% |

The remaining gap is mostly fat the model misses (a quarter of hers), not fat
it invents. Her 0.792 repeat-read Dice is not comparable to the fatty-field
column: it averages 5 fields, one of them empty-vs-trace at 0.000, and both of
her reads start from the same pre-drawn outlines. Only 7 test fields are fatty
(one grade 2, none grade 3), which is the test set's main weakness.

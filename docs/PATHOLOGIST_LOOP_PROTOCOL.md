# The pathologist loop: protocol, fixed before the first read

Written 2026-11-17, before any pathologist has corrected a field. This is the
pre-specified analysis plan for the expert-in-the-loop study with **one
pathologist**. It fixes what is measured, how, and what would make us stop,
so that no number reported later was chosen after seeing the data. The
machinery it describes is `mashpath/hitl` (design record:
`STEATOSIS_EXPERT_LOOP.md`); this document is the study, that one is the
code.

## 1. Question

Does correcting the rule-based labels with a pathologist's clicks make the
U-Net measure fat area more like the pathologist, on fields it was never
trained on, from staining batches it never saw? And how much of her time does
that take?

## 2. Design

- **Reviewer.** One pathologist (`reviewer_kind: pathologist`, id
  `path:<initials>`). No slide name, batch or score is shown to her. Fields
  arrive in a seeded order with the held-back fields interleaved
  (`select.assign_reviewers`), so time-of-session effects are not confounded
  with field type.
- **Unit.** A field is one 512 px tile (254 µm) at native resolution with the
  teacher's (v4) candidate outlines. She corrects object classes, paints what
  no outline covers, and makes field-level calls. The record is
  `mashpath.hitl.schema.Correction`, append-only JSONL, one file per round.
- **Round size.** About 70 fields, about one minute each, roughly 70
  minutes (she offered more than the hour first planned). Round 1: 24
  held-back + 46 to fix. Later rounds: 5 blind repeats + up to 12 new
  held-back + the rest to fix, chosen by `select.py` with `--reference-n`
  and `--reference-repeat`.
- **Held-back fields** (role `reference`). Drawn once from the frozen
  48-tile reference set (`outputs/hitl/reference_set.csv`, 6 per batch,
  stratified by teacher fat bin, one per slide, built 2026-10-22, never
  `--force`d). Never trained on in any fold, in any round, by any route:
  `apply.refine_dataset` excludes the 400-tile pool they sit in,
  `finetune.py` refuses them, the corrector's relabel excludes them, and
  `select.py` never sends a work tile from any of their slides. Her
  correction of a held-back field is the reference mask for it
  (`ingest.py --min-readers 1`).
- **Fields to fix** (roles `active`, `negative`, `random`: 70 / 15 / 15 %).
  Active = student uncertainty, student-vs-teacher disagreement and
  teacher-ensemble contest, equal quota per batch, at most 2 per slide.
  Negative = fat-free tissue where the student invents fat. Random = the only
  unbiased slice, from which the teacher's error rate on an ordinary field is
  estimated.
- **Blind repeats** (role `reference_repeat`). From round 2, five of her
  earlier held-back fields return with nothing pre-filled (records are keyed
  by round). `ingest.repeat_consistency` compares the two reads.
- **Practice.** Four guided fields before round 1, never saved
  (`serve.py build --practice`). Not reference fields, not work fields.
- **Excluded always.** R22-354 (the chow/NASH diet validation) is never shown
  and never trained on. The CCl4 cohort is a known negative.

## 3. Endpoints

**Primary.** Dice between the student's mask and the pathologist's mask on
the held-back fields, each field scored by the fold that held its staining
batch out (out-of-tile and out-of-batch), with the measurement convention of
`STEATOSIS_TRAINING.md` §8g (predicted components under 150 px dropped).
Reported as the paired difference between the student trained with her
corrections and the student trained without them (same folds, seeds, recipe,
tiles), pooled over fields, with a 95 % slide-bootstrap CI
(`mashpath.hitl.ledger`). The teacher's own Dice against her on the same
fields is reported beside it: the question is whether the student moved
closer to her than the labels it learned from.

**Secondary.**

1. External validity: chow vs NASH AUC and Cohen's d on R22-354, which must
   not fall on any fold.
2. Specificity: fat fraction on the worst CCl4 slide (the floor), which must
   not rise above the teacher's 0.35 %.
3. Forgetting: `dice_vs_teacher` on replay dev tiles, drop at most 0.05.
4. Reliability: her repeat-read Dice and disputed-object kappa. This is the
   ceiling on the primary endpoint and is always printed beside it.
5. Cost: active seconds per field (the app records them), hours per round.
6. Error structure: Dice on fat-bearing vs fat-free held-back fields; fat
   bias in percentage points; the object-level taxonomy of her flips
   (`refeval taxonomy`).

**Ship gate** (unchanged from `STEATOSIS_EXPERT_LOOP.md` §5): a retrained
fold set replaces the shipped one only if the primary CI excludes 0 and
secondary 1 to 3 hold.

## 4. Sample size and power

With 24 held-back fields the paired tile-level SD of a Dice delta is plausibly
0.08, giving SE ≈ 0.016: a 0.04 change is detectable, a 0.02 change is not.
The held-back set grows by up to 12 fields a round, so by round 3 (48 fields,
the whole frozen set) SE ≈ 0.012. Per-batch numbers (2 to 3 fields each) are descriptive only.
Her repeat reads (5 per round) estimate reliability to about ±0.1 Dice after
two rounds; that is enough to tell 0.7 from 0.9, which is the decision that
matters.

## 5. Stopping rule

Stop asking for corrections when two consecutive rounds show a pooled
primary delta whose CI includes 0, or when the student's Dice against her is
within her own repeat-read Dice. Either outcome is a result. The expected
budget is three or four rounds, three to four hours of her time over one to
two months.

## 6. Training routes, pre-specified

- Round 1 (about 30 corrected fields): fine-tune each fold on the corrected
  fields with replay (`finetune.py`, corrected weight 3, replay 0.5), AND
  retrain with the corrected labels substituted (`apply.refine_dataset` →
  `unet.py`). Both are compared with the unmodified student on the primary
  endpoint. In rehearsal with stand-in reviewers the fine-tune was a wash and
  the full relabel moved the grade; the pathologist round is the test of
  that on expert corrections.
- Later rounds (100+ corrected fields in total): the corrector route
  (`corrector.py fit` on pathologist records only, then relabel all tiles)
  is added as a third arm. Pathologist and stand-in records are never mixed
  in one fit; the round id and `reviewer_kind` on every record enforce it.
- Every retrained fold writes `lineage.json`: model sha, parent checkpoint,
  rounds and reviewers it saw, reference version. Any number in the ledger
  traces back to the exact records.

## 7. What is reported, every round

`outputs/hitl/ledger/ledger.md` (`python -m mashpath.hitl.ledger report`):

| table | source |
| --- | --- |
| models vs pathologist: Dice [CI], fat-bearing / fat-free, bias, Δ vs teacher [CI], min-area | `ledger score` |
| the pathologist: fields, hours, s/field, objects changed, untouched, repeat Dice, repeat kappa | `ingest.py` summary |
| round provenance: selection config, exclusions verified, dataset digests, commit | `rounds/<round>/round.json`, `checks.txt` |
| reference provenance: reads per tile, reviewer kinds, source digest | `reference/<round>/reference.json` |

Figure: Dice by round for every model, with her repeat-read Dice as the
ceiling line (`figures/ledger_accuracy.png`).

## 8. Blinding and bias controls

- Slide names, batch names and selection scores are never shown.
- Held-back fields are indistinguishable from work fields in the app.
- Repeats are blind (no pre-fill across rounds).
- Anchoring on the teacher's outlines is limited (Space peeks at bare tissue,
  the random slice is unselected) but not removed; it is a stated limitation.
- The person who selects rounds and runs the analysis is not the reviewer.

## 9. Data handling

Records: `outputs/hitl/rounds/<round>/path_<INITIALS>.jsonl`, append-only,
duplicated in the browser's localStorage and downloadable; `ingest --inbox`
dedups re-sent files. Images are patient-adjacent material: the server binds
to the lab machine, hosting is a coordinator decision. No result attributes a
call to a named person; the id is initials only.

## 10. Deviations

Any change to this plan after the first read is recorded here with the date
and the reason, and the affected numbers are labelled post hoc.

- 2026-11-17: round 1 selected without test-time-augmentation uncertainty
  (the fold checkpoints live on the cluster, which was unreachable); active
  fields were ranked on disagreement and ensemble contest only. If the
  checkpoints arrive before she starts, the round is reselected with TTA and
  this line is updated.
- 2026-11-27 (round 1 analysis, after her reads were in). Three post hoc
  choices, each labelled so in every table:
  1. **Second seed.** Every arm is trained or fine-tuned under seeds 0 and 1
     (base runs `r1_v4_legacy` / `r3s1_v4_legacy`, `r1_v5_legacy` /
     `r3s1_v5_legacy`), following `STEATOSIS_TRAINING.md` §8d. The retrain arm
     is `r7_path_s{0,1}` (`dataset_r7path` = `dataset_r1v4` with her 46 work
     tiles substituted); the fine-tune arm is `ft7_path_s{0,1}`.
  2. **The corrector arm is run in round 1**, not from round 2 as §6 planned:
     her 46 work tiles carry 5,727 object verdicts (more than §6 assumed 100
     tiles would). It is fitted on her work tiles only, never on the held-back
     fields, with a new switch `model_micro=true`: she called about half of the
     10–40 µm² `micro` candidates macro fat, a class the corrector skipped
     because the model reviewers almost never flipped it. Out of fold
     (slide-grouped): accuracy 0.691 against the teacher's 0.546. Dataset
     `dataset_r7corr`, run `r7_corr_s{0,1}`. Exploratory.
  3. **Its held-back score was looked at before the arm was launched**
     (labels only, no model trained): Dice to her 0.435 vs the teacher's
     0.398, fat 5.25% vs her 5.50% (teacher 4.11%), but 0.554 vs 0.629 on her
     12 fat-bearing fields. The arm runs regardless of that look; it is
     reported as exploratory and cannot meet the ship gate in this round.
  4. **Corrector operating point set on the negative control.** At the
     default 0.5 the relabel tripled the CCl₄ label floor (0.16% → 0.58%;
     MASH batches +10–45%). The cut-off is the lowest in 0.05 steps at which
     the estimated CCl₄ label fat stays at or under the teacher's 0.16%:
     **0.80** for flip-ins (estimate 0.11%); flip-outs keep the calibrated 0.5
     (a symmetric 0.80 also removed half of one batch's fat). Chosen on CCl₄
     labels only, never on her held-back fields. Dataset `dataset_r7corr80`.
  5. **Specificity measured under the primary endpoint's rule.** The CCl₄ and
     chow checks were re-measured for every arm with predicted components
     under 150 px dropped (`mashpath.hitl.floorcal`), the rule §3 fixes for
     the primary endpoint; the Fir fold summaries had measured them on raw
     output. Both are reported (`PATHOLOGIST_ROUND1_RESULTS.md`).
- 2026-12-09 (round 2 in). Her round-2 file: 40 fields, 5 blind repeats
  (repeat Dice 0.792, disputed-object kappa 0.897), 12 new held-back fields.
  Corrector refit on both rounds' work tiles (69 tiles, 7,804 verdicts,
  `outputs/hitl/corrector_path2`; out of fold 0.720 vs teacher 0.536).
  Flip-in cut-off by the §10.4 rule, now computed exactly on the CCl₄ labels
  (`ccl4_cut.pkl`): **0.85** (CCl₄ label fat mean 0.148%, worst 0.295%,
  teacher 0.157% / 0.296%); flip-out 0.5. Dataset `dataset_r8corr`, students
  `r8_corr_s{0,1}`.
- 2026-12-12 (round 3 built, **deviation 6**). A final answer-key round,
  `r3_path`, 18 fields, no work tiles: 29 of her 36 held-back fields hold
  under 5% fat, so agreement on steatotic liver rested on 7 fields. The frozen
  `reference_set.csv` has no fatty fields left, so 15 new held-back fields come
  from the slide-disjoint reference pool (`sets/reference.txt`; no pool tile
  is in any training set), outside the frozen 48. Chosen by rule, with no
  model output: not read before, tissue ≥ 0.9, teacher fat ≥ 5% (7 at
  5–15%, 8 at ≥ 15%), not flagged non-liver, one per slide, batches
  round-robin, seed 3 (`outputs/hitl/select_r3.py`, `rounds/r3_path/checks.txt`).
  Plus 3 blind repeats of earlier held-back fields where her fat was ≥ 5%,
  for her consistency on fatty liver. Scored like the 36: each field by the
  fold that held its batch out, default output. Site
  steatosis-review-r3.pages.dev.

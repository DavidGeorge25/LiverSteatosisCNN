# The expert loop: pathologist corrections into the steatosis model

Design record for `mashpath/hitl/{select,serve,ingest,agreement,reward}.py`,
`mashpath/hitl/app/`, `mashpath/train/finetune.py` and
`cluster/finetune.sbatch`, written 2026-10-16, **before any pathologist has
reviewed a tile**. It sits on the correction contract (`mashpath/hitl/schema.py`)
and the label applier (`mashpath/hitl/apply.py`, `candidates.py`), which are
described in their own module docstrings.

The PI's request: *"Because we do not have definitive ground-truth annotations,
the models could subsequently be refined through an expert-in-the-loop
reinforcement learning approach using pathologist feedback. Can you design this
final component so that we can further fine-tune the models in the future?"*

The infrastructure is in place and runs end to end (§10). When the
pathologists arrive, they open a page, enter their initials and correct
outlines. Everything after that is commands someone runs.

---

## 1. What "reinforcement learning" should mean here

The phrase covers two different things, and the one this project needs first
is the less glamorous one.

**What a pathologist's correction is.** In the app she clicks a detector
outline to say "that's a vessel, not fat", or lassoes a droplet it missed.
That gives a per-pixel label for the whole field: a **dense supervised target**.
The right way to use a dense target is supervised fine-tuning, weighted by how
much the reviewers agreed, with **active learning** choosing which fields she
sees next. This is the standard human-in-the-loop setup for segmentation.
It isn't reinforcement learning, and calling it RL would invite a reviewer to
ask where the policy, the reward and the environment are.

**What would genuinely be RL-flavoured** is learning from *judgments* rather
than *targets*. A pathologist looks at two candidate masks for one field and
says "A is better", or accepts or rejects a whole mask. A **reward model**
r(image, mask) is trained on those preferences (Bradley–Terry, as in RLHF).
It is then used to rank or filter model outputs, or as a fine-tuning signal:
**reward-weighted fine-tuning**, the simplest member of the RLHF family, which
needs no policy-gradient machinery. Both paths are built:

| path | signal | cost to the pathologist | built as |
| --- | --- | --- | --- |
| supervised fine-tune + active learning | dense corrected labels | ~1 min per field | `select.py` → app → `ingest.py` → `apply.refine_dataset` → `finetune.py` |
| preference / reward model | A-vs-B choice, accept/reject | ~5–10 s per pair | app A/B mode → `reward.py train` → `reward.py score` → `finetune.py --replay-reward` |

**Recommendation: start with supervised fine-tuning. Run the A/B mode
alongside it at low volume, and bring in the reward model only once
preferences number in the hundreds.** The reasons:

1. **Information per minute.** One corrected field carries dozens of object
   decisions plus painted regions. One preference carries one bit. With a few
   pathologist-afternoons in total, the dense signal is the one that can move
   a model.
2. **It supervises the measured quantity directly.** The deliverable is fat
   area. A corrected mask *is* fat area. A reward model is a learned proxy for
   it, and a proxy fitted on a few hundred pairs is exactly what an optimiser
   learns to exploit (reward hacking). The cheapest hack here is "predict less
   fat everywhere", which would quietly fail the diet test.
3. **The evaluation stays clean.** Supervised fine-tuning is judged by Dice
   against expert consensus on held-out tiles (§5). A reward-optimised model
   would also have to be checked against the reward model's own blind spots.
4. **Nothing is lost by waiting.** Every correction is also an *implied
   preference* (refined mask ≻ teacher mask, or a tie if she changed nothing).
   So `reward.py` has training pairs from round 1 at no extra reviewer cost
   (`implied_pairs`).

**Where preferences earn their place right away** is the set of questions a
correction can't express:

- **Which teacher variant experts prefer.** The A/B default pairs the v4
  label with the strict (unanimous) or lenient (any member) ensemble mask.
  That is the "is the recovered grey-layer area fat" question
  `STEATOSIS_TEACHER_V4.md` §3 left as a lab decision.
- **Base vs fine-tuned student, blind.** `--pair-second run:<dir>` shows the
  student. A win-rate is a second, assumption-light check on whether a
  fine-tune helped.

---

## 2. The loop

```
        ┌──────────────────────────────────────────────────────────────────┐
        │                                                                  │
        ▼                                                                  │
   SELECT  select.py round                                                 │
   reference set (all readers) + active (uncertainty, contest,            │
   disagreement) + negatives + random, stratified by batch/slide          │
        │   outputs/hitl/rounds/<round>/manifest.csv, round.json           │
        ▼                                                                  │
   PACKAGE + REVIEW  serve.py build / serve  →  app (browser)              │
   click outlines, paint regions, tile calls, A/B pairs                    │
        │   rounds/<round>/<reviewer>.jsonl   prefs/<round>/<reviewer>.jsonl
        ▼                                                                  │
   INGEST + AGREEMENT  ingest.py                                           │
   validate · supersede · kappa / Dice / LOO-consensus · consensus records │
   reference consensus masks (pathologists only, ≥2 readers)              │
        │   ingested/<round>/   reference/<round>/                          │
        ▼                                                                  │
   REFINE LABELS  apply.refine_dataset (exclude = sets/reference.txt)      │
        │   refined/<round>/  labels/ confidence/ weights/ manifest.csv    │
        ▼                                                                  │
   FINE-TUNE  finetune.py / cluster/finetune.sbatch  (per LOBO fold)        │
   corrected (train batches only) + replay, early stop on expert dev       │
        │   outputs/unet/ft_<round>/<fold>/                                 │
        ▼                                                                  │
   EVALUATE  finetune.py report · compare_runs                              │
   expert Dice vs reference consensus per held-out batch, worst first;     │
   R22-354 AUC / d; CCl4 floor; forgetting                                 │
        │                                                                  │
        └── ship gate (§5) ── next round's --runs = the new folds ─────────┘
```

---

## 3. Data layout and versioning

```
outputs/hitl/
  sets/reference.txt  refine.txt       sample.py's slide-disjoint pools (400 / 1,600 tiles)
  reference_set.csv  reference_ids.txt  reference_set.json   FROZEN expert reference (v1):
                                       48 tiles drawn from sets/reference.txt, built once
  bundles/<teacher>/<tile>.json       candidate enumeration cache (deterministic)
  rounds/<round>/
    manifest.csv  round.json           selection + provenance (dataset digest, commit, config)
    package/                           the static app for this round
    <reviewer>.jsonl                   append-only Correction records, one file per reviewer
  prefs/<round>/<reviewer>.jsonl       A/B Preference records (separate tree, see below)
  ingested/<round>/                    report.md, latest.jsonl, consensus.jsonl,
                                       agreement_*.csv, reviewers.csv, problems.txt
  reference/<round>/                   consensus masks: images/ tissue/ labels/ agreement/
                                       manifest.csv reference.json (self-contained copies)
  refined/<round>/                     apply.refine_dataset output (trainer-compatible)
  reward/<name>/                       reward.keras, reward.json
outputs/unet/ft_<round>/<fold>/        best.keras, summary.json, lineage.json, config.json,
                                       expert_eval.csv, predictions_{heldout,reserved}*.csv
```

**Why `prefs/`, `ingested/` and `reference/` are not under `rounds/<round>/`.**
`schema.read(dir)` reads every `*.jsonl` beneath a directory. A consensus or
preference file sitting there would be read back as one more reviewer's
corrections.

**Traceability: any model back to the exact corrections.**

| level | identifier | where it is recorded |
| --- | --- | --- |
| teacher | `teacher` on every Correction (e.g. `v4`); the dataset's `relabel.json` chain | record, `round.json` (`dataset.relabel_json` digest) |
| object ids | deterministic from tile pixels + teacher config | `candidates.py`; `apply` warns if `teacher_said` disagrees |
| round | `round` on every record; `r0_claude_pilot`, `r1_path`, `r2_path` … | record, folder name |
| reviewer | `reviewer_id` (`path:<initials>` / `model:<model>/<agent>`), `reviewer_kind` | record |
| refined labels | `refine.json`: correction files, rounds, records, excluded ids | `refined/<round>/` |
| reference | `reference.json`: rounds, reviewers, reader threshold, source digest | `reference/<round>/` |
| model | `lineage.json`: model sha, parent checkpoint sha, rounds, reviewer → record count, reference version | each fine-tuned fold |

Ingest refuses a record whose `teacher` differs from the round's: object ids
only mean something under the teacher that enumerated them. A teacher change
(v4 → v5) therefore starts a new reference version. Old corrections stay on
disk and can be re-applied, but their ids refer to v4's outlines.

---

## 4. Selection (`select.py`)

Each round is four kinds of tile, and the column `role` says which.

- **reference.** The frozen expert reference set: 48 tiles, 6 per training
  batch, stratified by teacher fat bin (empty / trace <1% / mild 1–5% /
  steatotic >5%), at most one per slide. It is drawn **from `sample.py`'s
  slide-disjoint REFERENCE pool** (`outputs/hitl/sets/reference.txt`, 400
  tiles from 63 slides, two model reads each). That makes one exclusion list
  cover both the stand-in reviewers' rehearsal reference and the experts'
  reference, and `apply.refine_dataset` excludes that list by default. **No
  work tile is ever drawn from a slide in the pool**: a corrected neighbour
  of a reference tile would put that animal, section and scan into training. Every pathologist reads it in round 1.
  It is **never trained on in any fold**, and it doubles as the inter-rater
  calibration set. Later rounds repeat 8 of these tiles to measure drift.
  A practice round for session 0 (§8) is `select round --round r0_practice
  --reference none --n-active 5`. Its records are never applied, because
  every downstream step names its rounds.
- **active (70%).** Ranked by a rank-averaged score:
  - *student uncertainty* (0.40): mean binary entropy plus across-sample
    standard deviation, over 8 dihedral TTA passes (+ `--mc N` dropout
    passes with BatchNorm frozen), computed with the fold that **held the
    tile's batch out**;
  - *student–teacher disagreement* (0.35): out-of-fold (1 − Dice) damped
    where both masks are specks, plus |Δ fat fraction|;
  - *teacher-ensemble contest* (0.25): pixels some but not all 9 members
    called fat.

  Equal quota per batch, ≤ 2 tiles per slide. TTA runs on a cheap-score
  shortlist (4× the round size) so it fits a laptop.
- **negative (15%).** CCl4 and derived-negative tiles where the student
  *invents* the most fat. A loop fed only uncertain positives learns to find
  more fat everywhere, and these tiles are how the corrections defend the floor.
- **random (15%).** Uniform within batch. This is the only unbiased slice:
  error rates on active tiles are inflated by construction, so only this
  slice can say how wrong the teacher is on an ordinary tile.

R22-354 is never selected or reviewed. It is the diet validation, and its
slide names carry the diet. Tiles sent out in an earlier round are not
resent, except reference repeats.

**Reviewer slots.** `--reviewers R` partitions the work tiles across R
slots, with `--overlap` (default 10%) read by two slots, so agreement is
also measured on hard tiles. Reference tiles go to every slot. Each slot
has its own seeded order, with reference tiles spread evenly through it, so
a reviewer's drift across an afternoon is not confounded with tile order.
The coordinator gives each pathologist a number (or a link with `?slot=N`).

---

## 5. What is accuracy and what is agreement

| number | what it is | where |
| --- | --- | --- |
| `dice_vs_teacher` | agreement with the programmatic label | `unet.py`, unchanged |
| inter-reviewer kappa / Dice | agreement between experts, **the ceiling** on any claim | `ingest.py` → `agreement.py` |
| reviewer vs leave-one-out consensus | each reviewer against the others | `agreement.py` |
| **expert Dice on the held-out batch** | **model vs expert consensus on tiles whose stain the fit never saw** | `finetune.py` |
| R22-354 AUC, Cohen's d, chow max / NASH min | biological validity, not about pixels | `finetune.py` (via `unet.external_test`) |
| CCl4 floor | invented fat on fat-free tissue | `finetune.py` (CCl4 fold) |

**Expert Dice against the reference consensus is the only accuracy number
this project could ever quote**, and it is quoted with three things beside it.
The first is the inter-reviewer Dice: a model at 0.85 vs consensus, where
experts agree with each other at 0.82, is at the limit of the task, not
short of it. The second is the teacher's own Dice vs the same consensus:
did the student move closer to the experts than the labels it learned from?
The third is the bootstrap CI over tiles: with 6 reference tiles per batch,
a per-batch number confirms only large effects. The pooled 48-tile delta,
paired by tile, is the one that has power.

Per-fold rows report the reference tiles of that fold's held-out batch only.
Reference tiles from training batches were not trained on either, but their
stain was. They appear as a second column (all reference tiles), never as
the headline. Folds are sorted worst first, as `evaluate.report` does,
because the worst batch predicts next month's staining run.

**Ship gate for a fine-tuned fold set** (all must hold):

1. Pooled held-out expert Δ Dice > 0, with the 95% CI excluding 0.
2. External AUC not lower than base on any fold, and mean d not lower than
   base by more than 0.5.
3. CCl4 floor (worst slide) not above the teacher's (0.352% for v4).
4. Forgetting: `dice_vs_teacher` on replay dev tiles not lower than base by
   more than 0.05. Some drop is expected and correct where the experts
   disagree with the teacher.

A fine-tune that raises expert Dice while the AUC, d or floor regress has
traded the one external validation for agreement with a few hundred tiles.

---

## 6. Fine-tuning (`finetune.py`)

- **Start point:** a fold's `best.keras` from a leave-one-batch-out run
  (e.g. `lobo_v4_certainty`), loaded `compile=False`. The fold's
  `config.json` gives the held-out batch and the recipe.
- **Corrected tiles:** `hitl_reviewed` rows of the refined dataset from that
  fold's **training batches only**. Corrected tiles in the held-out batch are
  counted and excluded (`heldout_corrected_excluded` in `config.json`);
  using them would put the unseen stain into the fit. The label comes from
  the experts. Both loss terms are weighted by `weights/`, the reviewer
  agreement × confidence map `apply.refine` writes, × `--corrected-weight 3`.
- **Replay:** unreviewed tiles of the same training batches, using the
  original recipe (certainty-weighted BCE, Dice against the vote fraction as
  a soft label -- `STEATOSIS_TRAINING.md` §5, third correction). Half of
  every batch by default (`--replay-ratio 0.5`), so a few hundred corrected
  tiles cannot drag the model away from the 30,000 it learned the stains
  from. `--replay-reward scores.csv` re-weights replay tiles by
  exp((r − r̄)/β), clipped to [0.25, 4]: reward-weighted fine-tuning.
- **Early stopping:** on an **expert dev set**, i.e. whole slides of
  corrected tiles (25%, stratified by batch). Never the reference set. With
  fewer than 3 corrected slides it falls back to replay dev and says so in
  `summary.json["dev"]["kind"]`.
- **Optimiser:** Adam at 1e-4 (a tenth of the original), up to 20 epochs of
  ~4 passes over the corrected tiles, patience 4. `--freeze-encoder` is
  there for when corrections are very few.
- **Guards:** refuses a refined manifest containing a reserved batch or any
  reference tile, and builds its split with `split_by_batch`.
- **Outputs** keep `unet.py`'s `summary.json` keys, so `compare_runs` and
  `report_folds` read a fine-tuned run unchanged. The added keys are
  `expert`, `base` (the same metrics for the starting checkpoint, computed
  in the same run), `forgetting`, `dev` and `provenance`. `lineage.json`
  is the one-file answer to "which corrections made this model".

**Moving data to Fir.** `refine_dataset` writes unreviewed tiles as
symlinks into the source dataset. `rsync -r` without `-l` skips them, so
only the reviewed tiles' real files travel (9 MB for 90 tiles). On Fir,
`--source-root $MASHPATH_OUT/dataset_v4` supplies every other file
(`finetune.Roots`). Reference sets are copied, not linked, for the same
reason.

---

## 7. How many tiles, and how many pathologist-hours

**Pace.** No pathologist has used the app yet, so this is an estimate to be
replaced by a measurement. The app records active seconds per field
(`Correction.seconds`), and `ingest.py` prints median seconds and hours per
reviewer. The estimate: on a typical positive tile the detector is mostly
right, so the work is finding and clicking the 2–6 wrong outlines, about
45–90 s. Empty or negative tiles take 10–20 s. The mix in a round averages
**~60 s per field**. A/B pairs take ~5–10 s each.

| | round 1 (calibration round) | rounds 2+ |
| --- | --- | --- |
| reference tiles per pathologist | 48 (all) | 8 (repeats, drift) |
| own work tiles per pathologist | ~30 (90 total over 3, +10% double-read) | ~110 |
| A/B pairs | 40 | 40 |
| **time per pathologist** | **~1.5 h** (78 fields + 5 min A/B) | **~2 h** |
| unique corrected training tiles, 3 pathologists | ~90 | ~300 |

**Why these numbers.**

- **48 reference tiles × 3 readers.** About 40 candidates per field gives
  ~2,000 object decisions per reader. If ~10% are disputed, that is ~200
  disputed objects per pair, which puts the standard error of a kappa near
  0.05: enough to tell kappa 0.5 from 0.8. For expert Dice, the paired
  tile-level SD of a fine-tune delta is plausibly ~0.08, so the pooled
  48-tile delta has SE ≈ 0.012. A 0.03 improvement is detectable; a
  per-batch one (6 tiles) is not. If round 1 shows that experts agree, grow
  the reference to 96 in round 2: twice the per-batch power for one more
  session.
- **One round ≈ one afternoon each.** Two hours is about the attention span
  for consistent fine-grained calls. The app is built so a reviewer can stop
  anywhere and resume.
- **~300 corrected tiles per round** is about 1% of the training tiles but
  ~12,000 expert object labels, concentrated where the model is wrong. At
  `--corrected-weight 3` and 50% replay, each corrected tile is seen ~4
  times per epoch.
- **Stop when the delta stops.** If two consecutive rounds' pooled held-out
  Δ Dice CIs include 0, the loop has converged for this teacher, and further
  pathologist time is better spent on an adjudicated reference.

---

## 8. Calibration across several pathologists

1. **Session 0 (15 min, joint, by video).** The coordinator walks through 5
   *practice* tiles, never reference tiles, using
   `docs/PATHOLOGIST_QUICKSTART.md`. The definitions agreed here are
   macrovesicular vs microvesicular, small-droplet macro, vessel/sinusoid
   vs droplet, and cytoplasmic clearing / ballooning vs droplet. Disagreements
   are fine; *undefined* categories are not.
2. **Round 1.** Each pathologist reads all 48 reference tiles interleaved
   with their own work tiles, independently, blind to which tiles are
   reference, in their own order. The slide name is never shown (it is a
   cue; `review/tiles_app.py` makes the same choice).
3. **Agreement check after round 1** (`ingest.py`). Proceed if each pair's
   *disputed-object* kappa is ≥ 0.6 and each reviewer's Dice vs the others
   is ≥ 0.8. A reviewer below either threshold gets a 15-minute
   recalibration on **work tiles where they disagreed**, never on reference
   tiles: seeing a reference tile's consensus would contaminate their later
   repeat reads. Their round-1 records still count, weighted by the
   agreement map.
4. **Drift.** Every later round repeats 8 reference tiles. Intra-reviewer
   Dice between first and repeat reads below 0.8, or a drop in Dice vs
   others > 0.1 since round 1, flags the reviewer before their new
   corrections enter a refined set.
5. **Disagreement is data.** Pixels reviewers split on get low weight
   (`ApplyConfig.weight_contested`) rather than being forced. The tiles with
   the most disagreement are the first candidates for an optional
   adjudication pass by a senior pathologist, recorded as one more reviewer.
6. **Stand-in model reviewers** (`reviewer_kind: model`, the Claude vision
   agents) rehearse every step through the same schema. They are **never**
   admitted to the reference (`ingest.py --reference-kinds pathologist`,
   the default), and never reported as expert agreement. Model and expert
   rounds have different round ids, so a refined set says exactly which it
   used.

---

## 9. Risks, and what guards each

| risk | guard |
| --- | --- |
| **Reference leakage into training** | The expert reference ⊂ `sets/reference.txt`; `select` never picks a work tile from any of its slides; `refine_dataset` excludes the list by default; `finetune` refuses a manifest containing any listed or consensus tile (`--exclude-ids`, default the same list); `reward train` excludes it by default. Four locks, as `STEATOSIS_TRAINING.md` §2 does for R22-354. Passing `--exclude` to `apply` *replaces* its default, so pass the pool list, not a subset. |
| **LOBO broken by corrections** | Corrected tiles from a fold's held-out batch are excluded from that fold's fit and counted. |
| **The floor erodes** (corrections only ever add fat) | 15% negative quota chosen by invented fat; CCl4 floor is a ship-gate column. Chow is R22-354, which is never reviewed, so the diet test stays external. |
| **Anchoring on the detector's outlines** | Random 15% slice; `Space` peeks at raw tissue and `O` hides outlines; A/B pairs are blind and side-randomised (`shown_left` recorded, left-rate reported). Not fully removable from a correction interface: an "outline-free first look" mode is an open item. |
| **Selection bias** in error estimates | Only the random slice estimates teacher error; active-tile error is reported separately. |
| **Reviewer drift** over rounds | Reference repeats each round (§8.4). |
| **Stand-in reviewers mistaken for experts** | `reviewer_kind`, separate round ids, pathologist-only reference. |
| **Object ids drifting** (teacher or code change) | Ingest rejects teacher mismatch; `apply` warns when `teacher_said` disagrees with the enumeration. |
| **Lost work** | Every save goes to localStorage *and* the server; downloadable JSONL; `ingest --inbox` dedups re-sent files; append-only files. |
| **Patient-adjacent images on the web** | Server binds 127.0.0.1, no auth (as the existing review apps). `--web` adds noindex; hosting is the coordinator's call, never a script default. |
| **Loss weighting silently ignored** (below) | `finetune.packed_loss` and `unet.pack_weights` carry the weights in `y_true`; `tests/test_unet.py` steps through `fit` and `tests/test_hitl_loop.py` pins the Keras behaviour. |

**Found while building this, fixed 2026-10-16: Keras 3 does not pass a
dataset's `sample_weight` into a plain-function loss.** Under
`model.fit`/`evaluate`, `unet.make_loss(cfg)` was called as `loss(y_true,
y_pred)`, so its `sample_weight` argument was always `None`. The unweighted
BCE + Dice was then multiplied by the batch's **mean vote fraction**. Measured
on this laptop (Keras 3.15): the same predictions score 1.314 with weights of
1, 0.657 with 0.5, **0.0 with 0**, and 0.277 with the raw vote fraction. The
function never saw a weight. Same behaviour on Fir's Keras 3.14.1 (§10) and
under Keras's torch backend. Consequences for the runs trained before the fix
-- **every** U-Net in `outputs/unet/` (`ccl4_fold`, `mash_fold`, `lobo_fir`,
`fir_lobo_certainty_bce`, `fir_lobo_v3_certainty`, `fir_lobo_v4_certainty`,
`teacher_pair`; all had `confidence_weighting` on, none had it off):

- `--weight-mode certainty` and `vote_fraction` trained **identically**: the
  `certainty_bce` and `v3/v4_certainty` sweeps are unweighted BCE + Dice runs,
  and what separates them is the teacher, not the weighting.
- The per-pixel weighting `STEATOSIS_TRAINING.md` §5 and `STEATOSIS_VESSELS.md`
  §5 describe never reached the gradient. Contested pixels counted in full.
- Each batch was scaled by its mean vote fraction, so a batch whose tiles carry
  no voted pixel -- most CCl4 batches -- contributed **zero** gradient, and fat-
  rich batches counted most. A fat-free tile taught only in proportion to the
  fat in whatever batch the shuffle put it in.
- `val_loss`, which chose every checkpoint, was the same batch-mean-scaled
  quantity, not the per-pixel-weighted loss the docs describe.

The numbers those runs report (floor, external AUC, `dice_vs_teacher`) are
real measurements of the models that exist; what is wrong is the description
of how they were trained. None should be cited as evidence for or against
confidence weighting.

**The fix** (`unet.pack_weights`): `train_fold` maps the dataset's `(x, y, w)`
to `(x, concat[y, w])`, and `make_loss` unpacks a 2-channel y_true and does its
own reduction -- the scheme `finetune.packed_loss` already used. No
sample_weight is left for Keras to apply on top. The model graph is unchanged,
so every `best.keras`, old or new, loads with `compile=False`. The confidence
floor moved into the loss as well: applied to the raw vote fraction in the
dataset it turned a floored pixel into a certainty-1 pixel (no run set it).
`tests/test_unet.py` now takes optimizer steps THROUGH `fit` and checks the
weights it leaves: labels under zero weight do not move the update; the two
weight modes give different weights after one step; an all-unvoted batch
still teaches; `fit` and a direct call compute the same loss. Each of those
tests also runs the pre-fix path and asserts the old behaviour, so the
fixture is known to be able to see the bug. Why the old tests missed it:
they called the loss directly with weights, and that works.

---

## 10. Status: what has been run (2026-10-16)

- **App**, driven in headless Chrome against `serve.py` on a 138-tile round
  of the real v4 dataset: clicking an outline, number-key class setting,
  polygon add, tile calls, confidence, save, reload/resume, edits restored
  on revisit, A/B choices. Also opened from `file://` with no server:
  localStorage plus JSONL download. No console errors.
- **select → package → serve → ingest/agreement → refine → fine-tune →
  report** on the real dataset with simulated reviewers. A deliberately
  noisy simulated reviewer ranks worst on every agreement table.
- **CPU fine-tune smoke** (`lobo_fir` CCl4 fold, `--smoke`): ~2 min end to
  end with full summary, lineage, report and `compare_runs` compatibility.
- **`tests/test_hitl_loop.py`**: 17 tests, ~15 s, on a synthetic dataset
  labelled by the real teacher.
- **TTA + MC-dropout selection** on the `lobo_fir` checkpoints: works, at
  ~50 s per 8 tiles on a laptop CPU (16 passes each). Run it on a GPU or use
  `--no-tta` on the laptop. Running it for real exposed a ranking flaw:
  unscored tiles were being compared with scored ones. That is now fixed and
  pinned by a test.
- **Fir**: the Keras `sample_weight` check passes under Fir's Keras 3.14.1
  (CPU job 65425805): weights are NOT passed to function losses, and the
  packed loss works. GPU fine-tune smoke, job 65425804 (H100, TF 2.19.1 / Keras 3.14.1), on
  `lobo_v4_certainty/2026-04-20_CCl4_HE` with simulated corrections: 7 min
  wall clock, of which the fit took 53 s and the full held-out (5,550 tiles) and
  reserved (1,200) evaluation, twice, took the rest. The base checkpoint's
  numbers in the same run **reproduce the published fold** (CCl4 floor
  0.147% / 0.330% vs 0.148 / 0.330 in `STEATOSIS_TEACHER_V4.md` §3; AUC
  1.000), which is the check that the evaluation path is the trainer's own.
  62 corrected fit tiles, 18 expert-dev tiles, 10 held-out-batch corrections
  excluded as designed. Simulated labels, so the deltas mean nothing.

**Open items.** An outline-free first look (to measure anchoring). A context
view (3×3 neighbourhood) like the ballooning app's: the flat export has no
neighbours on disk, so this needs a slide read at package time. Growing the
reference set to 96 if round 1 agreement allows. A per-tile `param_overrides`
UI (the schema and `apply` support it; the app records `{}`). Re-running the
LOBO sweep with the `unet.py` weighting fix (§9): every published fold
predates it.

### 10b. Status: the loop has now been run twice, with model reviewers (2026-10-22)

Everything below used Claude vision agents as stand-in reviewers through
this exact schema (`reviewer_kind: model`, rounds `r1_model`, `r2_model`).
Nothing here is expert agreement; the grade throughout is Dice against the
double-read REFERENCE consensus of the same model family
(`STEATOSIS_CORRECTOR.md` §4), out of batch and out of tile.

| step | what was run | result |
| --- | --- | --- |
| round 1 | 2,400 tile-reads: 1,600 REFINE tiles (`sample.py`, contested/FP-rich) + 400 REFERENCE tiles read twice (A/B) | A/B tile Dice and kappa in `CORRECTOR_REPORT.md`; the teacher's error taxonomy, and the Evelyn lung finding |
| corrector | `hitl/corrector.py`: per-object HGB on the reviews, propagated to all 37k tiles → `dataset_v5` | OOF accuracy 0.948 vs teacher 0.899; flip precision 0.79 |
| retrain on v5 | 8 LOBO folds, legacy recipe | **+0.029 Dice [+0.008, +0.051]** vs v4 students on the reference consensus (`STEATOSIS_TRAINING.md` §8) |
| fine-tune instead | `finetune.py` on the round-1 corrections (replay 0.5, corrected weight 3), from the v4 folds | −0.003 [−0.026, +0.017]: a wash; gains on 2025-11-14, loses on CCl4 (predicts more fat). Relabel-and-retrain is the route for a round this size |
| trainer repair | the per-pixel weighting, measured for the first time | done wrong −0.14; done right +0.012 [−0.009, +0.033] (§8 there) |
| non-liver filter | tile classifier on the reviewers' `nonliver`/`unusable` calls (`CORRECTOR.md` §10, `NONLIVER_SLIDES.md`) | Evelyn is 26% lung on every slide; its fat is 0.20%, not 1.16%. 1,094 training tiles to drop |
| round 2 | `select.py round` with the v5 students: 840 active (TTA on the laptop GPU, 29 min) + 180 negative + 180 random = 1,200 new tiles, slide-disjoint from REFERENCE, none from round 1; 60 chunks, six headless workers, ~2.5 h (one rate-limit stall) | 1,212 records; 146 `nonliver` calls (active learning finds the lung); 1,185 `label_ok`; 2,286 lung objects removed, ~6,000 contested/rejected candidates recovered as fat, 504 clearing and 291 vessel removals |
| corrector, round 2 | refit on r1 + r2, relabel with the non-liver tiles excluded → `dataset_v6` (labels vs consensus 0.874, bias ≈ 0) | **students on v6: 0.694, back at the v4 level (−0.030 vs v5)**. The round-1 gain did not compound. Ablation (corrector alone / exclusion alone / second seed) in `STEATOSIS_TRAINING.md` §8c–d |
| pathologist round | `r1_path` selected (3 slots × 48 reference + 33 work tiles, TTA from the v5 students), packaged with 39 A/B pairs, rehearsed headless end to end; `outputs/hitl/rounds/r1_path/RUNBOOK.md` | ready to serve: `caffeinate -i .venv/bin/python -m mashpath.hitl.serve serve --round r1_path`, pathologist N opens `http://localhost:8765/?slot=N` |

What round 2 changed in the machinery: `select.py`'s `--rounds-dir`
exclusion reads earlier rounds' `manifest.csv`, and round 1 had none (it was
built from `sample.py` chunks), so `outputs/hitl/select_r2.py` adds the
exclusions by id and trims the pool before the TTA shortlist; with only 188
eligible slides left, the per-slide cap had to rise from 2 to 10 to fill
1,200. The per-round scripts (`supervise_r2.py`, `progress_r2.sh`,
`REVIEWER_AGENT_PROMPT_r2.md`) are the round-1 ones parametrised by round.

---

## Running a round

```bash
# once, ever (frozen; --force invalidates every expert Dice computed on it).
# Draws from outputs/hitl/sets/reference.txt (python -m mashpath.hitl.sample).
# DONE 2026-10-22 -> outputs/hitl/reference_set.csv (48 tiles, 48 slides, 6 per batch).
.venv/bin/python -m mashpath.hitl.select reference --root outputs/dataset_v4_local --n 48

# 1. select. r1_path (2026-10-22) was selected with outputs/hitl/select_r1path.py:
#    `select round` plus what select.py cannot see on its own -- the id
#    exclusions for the model rounds (r1_model has no manifest, so its tiles,
#    sets/refine.txt, are invisible to --rounds-dir) and a slide-aware TTA
#    shortlist (the per-slide cap starved 2025-04-29 otherwise). TTA on the
#    laptop GPU: .venv-metal + caffeinate, ~3.5 min for a 90-tile round.
#    The round's own runbook: outputs/hitl/rounds/r1_path/RUNBOOK.md.
caffeinate -i .venv-metal/bin/python outputs/hitl/select_r1path.py --round r1_path \
    --root outputs/dataset_v4_local --runs outputs/unet/r1_v5_legacy \
    --n-active 90 --reviewers 3 --overlap 0.1 --max-per-slide 2 --shortlist-factor 3
#    Plain select.py is enough once every earlier round has a manifest.csv
#    (TTA needs the folds' best.keras; without them pass --no-tta):
.venv/bin/python -m mashpath.hitl.select round --root outputs/dataset_v4_local \
    --runs outputs/unet/r1_v5_legacy --round r2_path --reviewers 3 --n-active 90

# 2. package + serve (pathologists open http://localhost:8765/?slot=N)
.venv/bin/python -m mashpath.hitl.serve build --round r1_path \
    --root outputs/dataset_v4_local --pairs 40
.venv/bin/python -m mashpath.hitl.serve serve --round r1_path
#    (offline / hosted copies: build --web --inline-bundles --out <dir>;
#     reviewers send back the downloaded .jsonl)

# 3. ingest + agreement + reference consensus
.venv/bin/python -m mashpath.hitl.ingest --round r1_path \
    --root outputs/dataset_v4_local [--inbox ~/Downloads/hitl_r1]

# 4. refined training labels (reference tiles excluded)
.venv/bin/python -m mashpath.hitl.apply --corrections outputs/hitl/rounds/r1_path \
    --round r1_path --out outputs/hitl/refined/r1_path \
    --src outputs/dataset_v4_local --exclude outputs/hitl/sets/reference.txt

# 5. fine-tune every fold on Fir
rsync -r  outputs/hitl/refined/r1_path/   fir:/scratch/$USER/hitl/refined/r1_path/
rsync -r  outputs/hitl/reference/r1_path/ fir:/scratch/$USER/hitl/reference/r1_path/
sbatch --array=1-8 cluster/finetune.sbatch $MASHPATH_OUT/dataset_v4/batches.txt \
    $MASHPATH_OUT/unet/lobo_v4_certainty /scratch/$USER/hitl/refined/r1_path \
    /scratch/$USER/hitl/reference/r1_path ft_r1_path

# 6. evaluate
python -m mashpath.train.finetune report $MASHPATH_OUT/unet/ft_r1_path
python -m mashpath.train.compare_runs base=$MASHPATH_OUT/unet/lobo_v4_certainty \
    ft=$MASHPATH_OUT/unet/ft_r1_path

# optional: reward model on A/B + implied preferences, then reward-weighted replay
.venv/bin/python -m mashpath.hitl.reward train --root outputs/dataset_v4_local \
    --prefs outputs/hitl/prefs --corrections outputs/hitl/rounds \
    --out outputs/hitl/reward/rm_r1
.venv/bin/python -m mashpath.hitl.reward score --model outputs/hitl/reward/rm_r1 \
    --root outputs/dataset_v4_local --out outputs/hitl/reward/rm_r1/teacher_scores.csv
#   then: finetune ... --replay-reward outputs/hitl/reward/rm_r1/teacher_scores.csv
```

The next round's `select.py --runs` points at the fine-tuned folds, so its
uncertainty is the new model's.

### 10c. One pathologist (2026-11-17)

The lab has one pathologist and about an hour of her time per round. The
study design for that case is pre-registered in
`docs/PATHOLOGIST_LOOP_PROTOCOL.md`; what changed in the machinery:

| change | where |
| --- | --- |
| a round carries a capped number of NEW reference tiles (`--reference-n`, spread over batches) and blind repeats of already-read ones (`--reference-repeat`, role `reference_repeat`) in the same round | `select.py` |
| the reference consensus is built from one reader (`--min-readers` default 1); her repeat reads are compared across rounds as intra-reviewer reliability (`repeat_consistency`, `repeats.csv`) | `ingest.py` |
| four guided practice fields before the round, scored by the app's own step checks, never saved (`serve build --practice`) | `serve.py`, `app/` |
| Enter closes a painted shape AND leaves paint mode (found in rehearsal: the second Enter was being swallowed) | `app.js` |
| the accuracy ledger: teacher and every student run against her held-back fields, out of batch, min-area convention, slide-bootstrap CIs, her hours and repeat Dice beside them, one figure over rounds | `ledger.py` |
| round r1_path reselected for one reviewer: 20 held-back + 30 to fix, no A/B pairs; the 3-slot package archived | `outputs/hitl/rounds/r1_path/RUNBOOK.md` |

Tests: `tests/test_hitl_single_reader.py`; headless rehearsal
`outputs/hitl/rehearse_single.mjs` (23 checks). The downstream chain was
dry-run on the real round with a simulated reviewer in a scratch directory:
ingest → 20 reference masks → ledger → refined set → fine-tune smoke, all
clean. The fold checkpoints needed to grade the students live on Fir.

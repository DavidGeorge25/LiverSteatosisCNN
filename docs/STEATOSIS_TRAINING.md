# Training the U-Net: what the numbers will and will not mean

Design record for `mashpath/train/unet.py`, `outputs/dataset_v2` and
`cluster/{dataset,unet}.sbatch`, written 2026-08-29 **before any model has been
trained**. Same reason as `BATCH_EFFECTS.md`: the parts of a training pipeline
that decide whether a result means anything are the hardest to change once
numbers exist, and the easiest to get wrong under deadline.

**Updated 2026-08-29 with the first trained fold** — see §7. Still CPU, still
one fold of eight; the leave-one-batch-out sweep is a cluster job.

---

## 1. `dataset_v2`: 37,650 tiles, 8 batches, no split on disk

```
outputs/dataset_v2/            251 slides, 8 staining batches, 37,650 tiles, ~25 GB
  images/       512 px level-0 RGB
  labels/       9-member ensemble consensus
  confidence/   per-pixel vote fraction, 0-255
  tissue/       the tissue mask -- see §3
  manifest.csv  one row per tile, carrying slide, batch, diet, cohort
outputs/dataset_v2_reserved/   8 slides, 1,200 tiles -- R22-354, never trained on
```

Built by `build_flat_dataset`, 13.9 min at `workers=8`. One slide fails, the
known truncated `R26-122-14_HE`.

**No train/val/test directories, and that is the design.** `dataset_v1` has
them, planned by slide and stratified by severity, and that layout is the
mistake `BATCH_EFFECTS.md` §2 is about: it makes a slide-level split look like
the model's split. Two slides from one batch were cut on one day by one person
from one reagent lot; holding one out tests generalisation to a new **animal**,
not to a new **stain**. With `batch` on every row, `mashpath.train.splits` folds
at training time, where it can refuse a tile-level split outright and enforce
the reserved batches. A directory named `train/` can do neither.

**Cohort is derived, not declared.** Six of the nine batches have no metadata,
so a slide whose exported tiles average under 1% fat is labelled `negative`.
Recorded per slide in the manifest, so a later metadata key from the lab can
correct it without re-exporting 25 GB.

| batch | slides | tiles | mean fat |
| --- | ---: | ---: | ---: |
| 2026-04-20_CCl4_HE | 37 | 5,550 | 0.17% |
| 2025-07-09_Evelyn_HE | 23 | 3,450 | 1.22% |
| 2025-04-29HE | 43 | 6,450 | 2.13% |
| 2025-03-07_Jaya HE | 29 | 4,350 | 3.50% |
| 2025-09-24HE | 25 | 3,750 | 6.52% |
| 2025-08-25HE | 40 | 6,000 | 7.84% |
| P273-2026-02-13_Christina HE | 30 | 4,500 | 7.90% |
| 2025-11-14HE | 24 | 3,600 | 8.68% |

173 slides read positive, 78 negative.

---

## 2. The reserved batch has its own directory

`build_flat_dataset` **refuses to export a reserved batch**. R22-354 is written
separately, by a call that passes `reserved=()` explicitly, into
`dataset_v2_reserved/`.

Two locks on the same door, deliberately. `splits.py` already prevents a
reserved batch reaching a training fold; leaving it out of the training set as
well means a script that never imports `splits.py` still cannot touch it. It is
the only place in 260 slides where diet is known and stain is held fixed — the
one measurement in this project that is not the detector grading its own
homework (`STEATOSIS_NINE_BATCHES.md` §1) — and evaluating on it should take a
path someone has to name.

The exported labels preserve the contrast the survey found: chow 0.06–0.18%,
NASH 7.9–11.2%.

---

## 3. Predictions are confined to tissue

Found by the smoke test, and worth stating because it would not have shown up
as an error. The detector does `white &= tissue_mask` before it measures
anything, so every teacher number is fat area over **tissue** area. A student
scored on the whole tile is scored on a larger canvas — and glass is white, so
the difference is systematic rather than noise. **5.8% of tiles are under 90%
tissue and 972 are under 70%.** Before the fix, an untrained model reported fat
fractions above 1.0, which is the visible tip of it; a trained model would have
reported something plausible and slightly wrong.

So `tissue/` is exported per tile and `predict_frame` intersects with it. When
the directory is absent it says so loudly rather than silently measuring
something else. `tests/test_unet.py` pins both behaviours, and pins the
order-stability of the evaluation pipeline — the tissue mask is joined to its
prediction **by row order**, so a shuffled evaluation set would mask every tile
with a different tile's tissue and still produce plausible numbers.

---

## 4. What is measured

**`dice_vs_teacher`, and never "Dice".** Agreement with a programmatic label is
agreement with the teacher. A model that matched it perfectly would have learned
its false positives too — including the pale-cytoplasm one that `LIMITATIONS.md`
§6 says is systematic rather than random, and therefore learnable. It is
reported per held-out batch, and it answers "did the model learn the rule, and
does the rule survive a new stain", not "is it right".

**The external test.** Chow vs NASH on R22-354, at slide level, reported
alongside **the teacher's own AUC on the same slides**. The two have to be read
together: a model scoring 1.000 where the teacher scores 1.000 has inherited a
working measurement; a model scoring below it has lost something the
pseudo-labels contained. Four animals a side, so this can confirm a failure
much more strongly than it can confirm a success.

**The floor test.** Predicted fat on the CCl4 cohort, against the teacher's
0.17% mean / 0.44% worst. This is the one place the student can be shown to
*beat* the teacher rather than copy it: a model that generalises the shape rule
instead of memorising the threshold should reject pale cytoplasm the teacher
accepts. Above the floor it is hallucinating; below it, and still separating
chow from NASH, is the result worth having.

**What none of them are.** None is an accuracy measurement, because there is
still no reference segmentation — `LIMITATIONS.md` §1, unchanged. The 40-tile
package at `outputs/annotation_set_v1/` remains the gate.

---

## 5. The ablations, and which defaults are claims

> **Corrected 2026-09-18** — see [STEATOSIS_VESSELS.md](STEATOSIS_VESSELS.md) §5.
> The row below describes what confidence weighting was *meant* to do. What it
> did was pass the ensemble's FAT vote fraction through as the Keras
> `sample_weight`, which gives every unanimously-background pixel weight 0 —
> **93.5% of an average tile** — and `weighted_bce` normalises by `sum(w)`, so
> those pixels entered neither term. Painting 3,600 px of invented fat across
> them moved the loss by exactly 0.0. The BCE now takes `max(c, 1-c)`; the
> soft-Dice term keeps the vote fraction, because it is a positive-class
> overlap statistic and certainty breaks it. `--weight-mode vote_fraction`
> reproduces the eight folds below exactly.

> **Corrected again 2026-10-16** — and this one applies to every run so far,
> including the certainty folds. Under Keras 3 `model.fit` never handed the
> per-pixel weight to the loss at all: it called `loss(y_true, y_pred)`,
> computed **unweighted** BCE + Dice, and multiplied the result by the batch's
> mean vote fraction. So `certainty` and `vote_fraction` trained identically,
> no pixel was ever down-weighted, and a batch with no voted pixel (most CCl4
> batches) gave zero gradient. Affected: every model in `outputs/unet/`, all of
> which ran with `confidence_weighting` on. Their measured floors, AUCs and
> Dice are what those models do; they are not evidence about the weighting.
> Fixed by `unet.pack_weights`: the weight travels as a second channel of
> y_true and `make_loss` unpacks it, as `finetune.py` already did. Checkpoints
> are unaffected in form and load as before. Details, and the tests that now go
> through `fit`: `STEATOSIS_EXPERT_LOOP.md` §9.

> **Corrected a third time 2026-10-21** — the first folds trained with the
> weight actually reaching the loss (`r1_v4` / `r1_v5`, 2026-10-18, eight
> folds each on `dataset_v4` and the corrected `dataset_v5`) were **worse than
> the runs the bug had produced**: `val_loss` swinging 0.15–2.0 between
> epochs, the v5 Christina fold collapsed to an empty mask (AUC 0.5), every
> fold over-predicting (+1.8 pp fat pooled on the reference tiles, +9 pp on
> Evelyn, chow max 2.5% on the Christina fold against 0.12% for the legacy
> fold), and **0.14 Dice below the legacy recipe** against the reference
> consensus (0.55 vs 0.69, paired by tile, slide bootstrap CI −0.18 to −0.10).
> The cause is the Dice term, not the BCE. Weighted by the vote fraction, *both*
> of its sums drop every pixel the ensemble unanimously called background —
> 93.5% of a tile, every vessel lumen, all of CCl4 — so `sum(w·p)` is the
> model's mass over the *voted* pixels only and fat predicted anywhere else
> costs the term nothing. The BCE alone carried every false positive, at
> 1/262,144 of a tile each, and lost. The Dice is now scored against the vote
> fraction *as a soft label*, 2·Σvp / (Σv + Σp): Σp runs over every pixel, so
> an invented droplet shrinks the overlap wherever it lands, a contested pixel
> enters in proportion to its votes, and with a binary vote map it is exactly
> the unweighted Dice the legacy folds trained on. `--dice-target vote_weighted`
> reproduces the r1 folds by name. The round-2 sweep (`r2_*`) measures the
> repaired recipe against legacy on the same folds and reference tiles —
> results in §8 when they land. `finetune.packed_loss` had the same blindness
> on replay tiles and was changed the same way.

| switch | default | why that default |
| --- | --- | --- |
| `confidence_weighting` | **on** | 26% of a positive tile's label area is contested; unweighted BCE spends equal gradient on a pixel nine members agreed about and one five argued over |
| `weight_mode` | **certainty** | agreement is agreement whichever way the members agreed; the vote fraction makes the loss unable to see a false positive at all |
| `dice_target` | **soft** | the vote fraction is the Dice target, not its weight: a weight on both sums hides every unanimous-background pixel from the term (third correction above) |
| `augment` | **strong** | removes the stain shortcut whether or not a residue was left |
| `stain_normalize` | **none** | `BATCH_EFFECTS.md` §4: normalization is an intervention on the exact axis under test, so the first number must be the un-normalized baseline it has to beat |

Each is one flag on `python -m mashpath.train.unet`. The point of writing them
as switches rather than as a chosen configuration is that "we used confidence
weighting" is a claim, and a claim needs the run without it.

---

## 6. Running it

```bash
cd $MASHPATH_ROOT && git pull

# One slide per array task, capped at 15 concurrent. Not one job over all 260:
# a slide read off Lustre costs ~82x a local read, so a single job would spend
# its wall clock on per-operation latency. Staged to node-local NVMe it is the
# same ~30 s a slide it is on a laptop.
awk -F/ '!seen[$NF]++' cluster/.dripped \
  | grep -v '2025-03-28_Celina' > /scratch/$USER/train_slides.txt   # 252 lines
sbatch --array=1-252%15 cluster/dataset_array.sbatch /scratch/$USER/train_slides.txt

# Waits for the whole array via --dependency=singleton (shared job name), then
# assembles the manifest, writes batches.txt, and exports the reserved batch
# into its own directory.
sbatch --dependency=singleton cluster/dataset_finalize.sbatch

# Leave-one-batch-out, one fold per task, driven by the batches.txt the
# finalize step wrote from the manifest itself.
DS=$MASHPATH_OUT/dataset_v2
sbatch --array=1-$(wc -l < $DS/batches.txt) cluster/unet.sbatch $DS/batches.txt
```

**The array cap is not decoration.** An uncapped submit last time had 219 tasks
copy a ~500 MB slide off Lustre simultaneously; every one timed out having
barely started, and a TIMEOUT bills the full wall clock -- ~9,750 core-hours of
the group's fairshare. `%15` is the cap that worked.

Eight folds, each training on seven staining runs and validating on the eighth,
each then scored on the reserved batch and the CCl4 floor. `report()` in
`evaluate.py` prints the worst batch before the mean, which is the number that
predicts what happens when the lab stains a new run next month.

**Read the spread, not the mean.** A model at 0.90 on seven batches and 0.55 on
the eighth has a mean of 0.85, reads as a good model, and will fail on the next
staining run. The 0.55 is the finding.

### On this laptop: the Apple GPU (`.venv-metal`)

When Fir is out of reach. Measured 2026-10-16 on the M4 (10 cores, 24 GB,
macOS 15.7) with `python -m mashpath.train.bench`, which runs `train_fold`'s own
model, loss, `make_dataset(training=True)` + `pack_weights` and Adam at the
defaults (256 px crop, batch 16, base 32, depth 4, strong augmentation) for a
wall-clock budget. Measured while review agents were running, load average
10-16, so the CPU rows are pessimistic; the GPU rows are less exposed.

| path | train, real pipeline | train, cached batch | inference, 512 px | vs TF/CPU on a v4 checkpoint |
| --- | ---: | ---: | ---: | --- |
| `.venv` TF 2.21 CPU | 2.1 tiles/s | 2.5 | 9.1 tiles/s | reference |
| `.venv-metal` TF 2.18.1 + tensorflow-metal 1.2.0 | **15.3** | 16.8 | **48** | max \|Δp\| 1.8e-6, 0 px flip at 0.5 |
| Keras 3.15 torch backend, MPS (torch 2.14.1) | 5.9 | 6.3 | — | max \|Δp\| 1.7e-6, 0 px flip |

Loss fell over the 2-minute run on every path (Metal 0.82 → 0.42). The real
pipeline is within 10% of the cached batch on Metal, so decode + augmentation
are not yet the bottleneck. `tests/test_unet.py`, `test_hitl_core.py` and
`test_hitl_loop.py` pass unchanged under `.venv-metal`; `test_unet.py` passes
under the torch backend too, which needed no code change (Keras iterates the
tf.data pipeline itself). The torch venv was deleted after measuring: it is
2.3 GB and 2.6x slower than Metal.

Wall-clock estimates on Metal (CPU in brackets), from those rates:

- **A full LOBO fold from scratch**: ~29,400 fit tiles + ~3,900 dev tiles an
  epoch, 10-15 epochs before early stopping (the v4 sweep ran 10-15) --
  ~33 min an epoch, **~6-8.5 h** a fold (CPU: ~4 h an epoch, 40-60 h).
- **A fine-tune** of one fold's `best.keras` on ~1,600 corrected tiles + equal
  replay for 6 epochs: `finetune`'s auto steps are 4 passes over the ~1,200
  corrected fit tiles at half of each batch, ~600 steps = 9,600 tiles an
  epoch -- ~63 min of fitting, plus held-out, reserved and reference scoring
  of both models at 48 tiles/s: **~1.2 h** (CPU: ~8 h).

```bash
# once: ~1.8 GB. TF 2.18.1 is the newest TF tensorflow-metal 1.2.0 works with;
# the main .venv's TF 2.21 has no Metal plugin. Gitignored by `.venv-*/`.
/opt/homebrew/bin/python3.12 -m venv .venv-metal
.venv-metal/bin/pip install --no-cache-dir tensorflow==2.18.1 tensorflow-metal==1.2.0 \
    pandas opencv-python-headless scikit-image scipy pyyaml \
    openslide-python openslide-bin pytest
.venv-metal/bin/python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# check the device before trusting it: same checkpoint, same tiles, two backends
.venv/bin/python       -m mashpath.train.bench predict --checkpoint outputs/unet/teacher_pair/v4/best.keras --out /tmp/cpu.npz
.venv-metal/bin/python -m mashpath.train.bench predict --checkpoint outputs/unet/teacher_pair/v4/best.keras --out /tmp/gpu.npz
.venv/bin/python       -m mashpath.train.bench compare /tmp/cpu.npz /tmp/gpu.npz
.venv-metal/bin/python -m mashpath.train.bench train --seconds 120       # tiles/s here

# a fold, and a fine-tune: the same commands as on Fir, in the other venv
.venv-metal/bin/python -m mashpath.train.unet --manifest outputs/dataset_v4_local/manifest.csv \
    --root outputs/dataset_v4_local --held-out 2026-04-20_CCl4_HE \
    --out outputs/unet/local_v4_packed/2026-04-20_CCl4_HE \
    --reserved-root outputs/dataset_v4_local_reserved
.venv-metal/bin/python -m mashpath.train.finetune --run outputs/unet/<run> --fold <batch> \
    --refined outputs/hitl/refined/r1 --reference outputs/hitl/reference/r1 \
    --reserved-root outputs/dataset_v4_local_reserved --out outputs/unet/ft_r1/<batch> --epochs 6
```

TF 2.18 pins numpy 2.0.2, whose Accelerate matmul prints spurious
`divide by zero` / `overflow encountered in matmul` warnings from
`augment.py`; the augmented tiles are bit-identical to the main venv's
(checked on 5 seeded draws of a real tile). Ignore them.

Run one job at a time; the GPU is one device and two fits share it. Keep the
lid open and `caffeinate -i` the job: a sleeping Mac stops the GPU mid-epoch.

---

## 7. The first fold: CCl4 held out

Trained on this laptop, CPU only. 1.9M-parameter U-Net (`base_filters` 16),
192 px random crops, batch 8, confidence-weighted BCE + soft Dice, strong colour
and stain jitter, no stain normalization. **Fit on 188 slides across 7 staining
batches; 26 dev slides chose the checkpoint; the 37 CCl4 slides were scored
once, at the end.** Nine epochs at ~28 min each; dev loss flat from epoch 4
(0.0085) to epoch 9 (0.0084), and the run was cut at epoch 9 of 12 by a process
exit — the checkpoint is epoch 9 and the last three epochs would not have moved
it.

`outputs/unet/ccl4_fold/summary.json`.

### The floor: it does not invent fat on a staining run it never saw

| | model | teacher |
| --- | ---: | ---: |
| CCl4 mean, 37 slides | **0.167%** | 0.166% |
| CCl4 worst slide | **0.351%** | 0.445% |

The student matches its teacher's mean on fat-free tissue to the third decimal
and is **better on the worst slide** — 0.351% against 0.445%, both under the
0.5% below which a slide-level call is treated as zero. This is the first
evidence in the project of the student improving on the teacher rather than
copying it, and it is the direction that matters: the teacher's worst case is
where its systematic false positive on pale cytoplasm shows.

Read the honest caveat with it: the model predicts *some* fat on 50% of CCl4
tiles against the teacher's 33%, so it is more willing to mark a few pixels — it
just marks fewer of them where it does. Tile-level willingness up, slide-level
area down.

### The external test: it reproduces the diet validation, and widens it

R22-354 is held out on **both** axes — never trained on, and its staining run
(`2025-03-28_Celina`) is not in the training set at all. So this is an unseen
stain and an unseen diet.

| slide | diet | teacher | model |
| --- | --- | ---: | ---: |
| R22-354_3_WT-CHOW3 | chow | 0.06% | 0.09% |
| R22-354_19_ACLY656 CHOW4 | chow | 0.10% | 0.07% |
| R22-354_1_WT-CHOW1 | chow | 0.12% | 0.14% |
| R22-354_16_ACLY656 CHOW1 | chow | 0.18% | 0.15% |
| R22-354_7_WT-NASH1 | nash | 7.93% | 8.61% |
| R22-354_8_WT-NASH2 | nash | 10.03% | 10.75% |
| R22-354_25_ACLY656 NASH 6 | nash | 11.07% | 11.72% |
| R22-354_23_ACLY656 NASH4 | nash | 11.20% | 12.01% |

**Model AUC 1.000, matching the teacher's 1.000 — and the gap widens from 43.5×
to 57.6×**, because the model reads chow lower (0.150% vs 0.182% at the top) and
NASH higher (8.61% vs 7.93% at the bottom). Four animals a side, so this
confirms a failure far more strongly than it confirms a success; what it does
establish is that nothing was lost in the transfer from labels to model.

> **The gap is a fragile number — quote it with an effect size, 2026-09-18.**
> It is NASH-min over chow-max: a min/max statistic of the kind
> [LIMITATIONS.md](../LIMITATIONS.md) §5 already says not to quote, and on top
> of that a RATIO whose denominator is around 0.001. Measured across eight
> leave-one-batch-out folds while changing only the loss weighting
> ([STEATOSIS_VESSELS.md](STEATOSIS_VESSELS.md) §5): the mean gap moved 64× to
> 50× — a 22% swing in the headline — while **external AUC stayed 1.000 on
> every fold of both runs and Cohen's d went 9.53 to 9.86**. The whole
> movement came from chow shifting by two hundredths of a percentage point.
> A threshold sweep rules out calibration: at each model's own best cut the
> gap is 69× and 50×. So the ratio is real arithmetic and a bad summary —
> report AUC and a mean-based effect size beside it, or noise in a near-zero
> denominator reads as a finding.

### Agreement with the teacher

`dice_vs_teacher` 0.656 on the held-out CCl4 batch, where 67% of tiles carry an
empty label and Dice on near-empty masks is unstable by construction. On the
reserved batch it runs 0.86–0.93 on the four NASH slides and 0.53–0.82 on the
four chow ones — the same instability, from the same cause. **This is agreement,
not accuracy**, and it is the number to quote least.

### What this fold does and does not establish

It establishes that a U-Net trained only on programmatic pseudo-labels
transfers to an unseen staining run without inventing fat, and carries the one
external validation the project has through that transfer intact.

It does not establish generalisation across batches in general — that is the
other seven folds, and `evaluate.py`'s `report()` prints the worst before the
mean for a reason. It says nothing about pixel accuracy; `LIMITATIONS.md` §1 is
untouched. And the model is 1.9M parameters at 192 px because that is what a
laptop CPU will run in an evening, not because it is the right size.

---

## 8. Round 2 (2026-10-22): the repaired Dice, measured

Every run below is eight leave-one-batch-out folds on the same 37,166 tiles
(`dataset_r1v4` = v4 labels, `dataset_r1v5` = the corrector's v5 labels;
REFERENCE pool and unusable tiles out of both), seed 0, 11 epochs, batch 16,
crop 256, strong augmentation, no stain normalisation. The only differences
are the loss and the labels. Figures: `figures/r2_val_loss.png`,
`figures/r2_consensus_dice.png` (`figures/make_r2_figures.py`).

**The grade** is Dice against the double-read REFERENCE consensus
(`mashpath.hitl.student_eval`): 400 tiles, 50 per batch, each scored under
the fold that held its batch out, so every number is out-of-batch as well as
out-of-tile. It is a *model-reviewed* consensus (two Claude reads per tile,
`STEATOSIS_CORRECTOR.md` §4), not ground truth. Deltas are paired by tile
with a slide-bootstrap 95% CI (`student_eval compare`); the per-run CIs
overlap long before a paired difference stops being real.

| run | loss | labels | Dice vs consensus | Δ vs legacy_v4 [95% CI] | fat bias (pp) | `dice_vs_teacher` mean / worst | chow max (worst fold, %) | CCl4 floor (worst slide, %) | val_loss max/min (worst fold) |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: |
| legacy_v4 | unweighted BCE + Dice, batch × mean(w) | v4 | 0.695 | — | +0.32 | 0.832 / 0.663 | 0.144 | 0.286 | 7.5× |
| legacy_v5 | same | v5 | **0.724** | **+0.029 [+0.008, +0.051]** | +0.73 | 0.786 / 0.510 | 0.207 | 0.260 | 14.5× |
| packed_v4 | certainty BCE + vote-weighted Dice | v4 | 0.553 | −0.142 [−0.179, −0.106] | +1.84 | 0.686 / 0.357 | 2.470 | 0.481 | 6.4× |
| packed_v5 | same | v5 | 0.450 | −0.244 [−0.329, −0.169] | +0.99 | 0.527 / 0.031 | 4.234 | 0.357 | 3.9× (one fold collapsed) |
| **soft_v4** | certainty BCE + soft-label Dice | v4 | **0.707** | +0.012 [−0.009, +0.033] | **+0.25** | 0.821 / 0.653 | 0.227 | **0.274** | 4.7× (Christina; others ≤ 1.6×) |
| soft_v5 | same | v5 | 0.689 | −0.006 [−0.027, +0.016] | +0.81 | 0.780 / 0.478 | 0.344 | 0.346 | 3.4× |
| soft_v4, lr 3e-4 | same, Adam 3e-4 | v4 | 0.695 | +0.001 [−0.019, +0.020] | +0.34 | 0.795 / 0.605 | 0.128 | 0.286 | **1.3×** |
| soft_v5, lr 3e-4 | same | v5 | 0.686 | −0.008 [−0.035, +0.017] | +0.87 | 0.780 / 0.501 | 1.058 | 0.269 | 2.4× |
| ft_v4 | `finetune.py` on the r1_model corrections, from legacy_v4 | v4 + ~1,320 corrected tiles per fold | 0.692 | −0.003 [−0.026, +0.017] | +0.94 | 0.805 / 0.567 | 0.223 | 0.400 | — |

Per batch (Dice vs consensus; every recipe is poor on the two batches whose
tiles are mostly fat-free, Evelyn and CCl4, where a few invented pixels
decide the Dice of an almost-empty mask):

| batch | legacy_v4 | legacy_v5 | packed_v4 | soft_v4 | soft_v5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2025-03-07_Jaya HE | 0.784 | 0.827 | 0.687 | 0.745 | 0.786 |
| 2025-04-29HE | 0.820 | 0.810 | 0.606 | 0.837 | 0.818 |
| 2025-07-09_Evelyn_HE | 0.343 | 0.378 | 0.167 | 0.384 | 0.381 |
| 2025-08-25HE | 0.789 | 0.788 | 0.697 | 0.799 | 0.781 |
| 2025-09-24HE | 0.817 | 0.847 | 0.772 | 0.823 | 0.840 |
| 2025-11-14HE | 0.852 | 0.909 | 0.801 | 0.878 | 0.863 |
| 2026-04-20_CCl4_HE | 0.327 | 0.387 | 0.111 | 0.395 | 0.307 |
| P273-2026-02-13_Christina HE | 0.825 | 0.842 | 0.582 | 0.792 | 0.732 |

**What this says.**

1. **The repair holds.** With the vote fraction as the Dice *target* the
   instability is gone (validation loss within 1.1–1.6× across epochs on
   seven of eight folds; the Christina fold still spikes at lr 1e-3 and is
   smooth at 3e-4, which under-trains Evelyn and CCl4 in 11 epochs instead
   and ends at 0.695, exactly legacy),
   the chow maximum and the CCl4 floor are back in the legacy range, and the
   over-prediction is gone (+0.25 pp fat against the consensus, the smallest
   bias of any run). Against the consensus the repaired recipe is at parity
   with legacy: +0.012 [−0.009, +0.033].
2. **So per-pixel confidence weighting, done correctly, buys nothing
   measurable.** That is a result, not a disappointment: "we weight by
   ensemble confidence" has been a claim in this project since §5 was
   written, and this is the first time it has been measured against anything
   other than the teacher. Done wrong it cost 0.14 Dice; done right it is
   worth about 0.01 and a smaller fat bias. The legacy recipe's real
   weighting -- each batch scaled by its mean vote fraction, fat-free batches
   contributing nothing -- was not hurting it on this grade.
3. **The v5 labels help under the legacy loss (+0.029) and not under the
   soft one (soft_v5 − soft_v4 = −0.018 [−0.043, +0.005]).** The candidate
   explanation is what the two recipes read from `confidence/`. Legacy
   reads nothing (the hard v5 label is the whole signal). The soft target
   reads it literally, and in `dataset_v5` it is not a vote fraction
   everywhere: a candidate the corrector flipped OUT stores its calibrated
   P(fat), say 0.3, which the soft Dice then trains as "30% fat" -- a third
   of the correction undone -- and a reviewed tile stores 0.5 ± 0.5·w, which
   on a low-confidence read pulls every pixel's target toward 0.5. Round 3
   (`--dice-target hard`: the legacy Dice beside the certainty-weighted
   BCE, `r3_v4_hard` / `r3_v5_hard`) separates the BCE weight from the
   Dice target and gives v5 its fair test under the fixed trainer; if it
   reproduces the +0.03, the soft target needs a confidence map that is a
   P(fat) on every tile, and `corrector.relabel` should write one.
4. **Fine-tuning on the corrected tiles alone did not move the grade**
   (0.692 vs 0.695; paired −0.003 [−0.026, +0.017]; +0.036 on 2025-11-14,
   −0.147 on CCl4), while relabelling everything through the corrector and
   retraining did (+0.029). ~1,000 corrected fit tiles against 30,000
   replayed ones is 3% of the fit; the corrector propagates the same reviews
   to all 37k. The fine-tune did what its design says -- expert-dev loss
   down on every fold, forgetting ≤ 0.02, NASH minimum up -- and predicted
   more fat throughout (+0.94 pp; CCl4 worst slide 0.40%), consistent with
   corrections that on balance add fat (5.30 → 5.93% on the reviewed tiles).
   For the pathologist loop this argues for the corrector route, with the
   fine-tune kept for a round too small to fit a corrector on.
5. **The two hard batches are the filter's job, not the loss's.** Evelyn and
   CCl4 sit at 0.3–0.4 under every recipe. Evelyn's reference tiles are
   27.6% lung by the non-liver filter (`STEATOSIS_CORRECTOR.md` §10) and the
   consensus there is mostly "no fat"; CCl4 is fat-free by design. A Dice on
   an almost-empty mask is decided by a few pixels either way. The slide-level
   numbers that matter on those batches -- the CCl4 floor, 0.274% worst slide
   for soft_v4 -- are in the table.

**Run provenance.** Fir: `/scratch/davidg25/outputs/unet/{r1_v4_legacy,
r1_v5_legacy, r1_v4, r1_v5, r2_v4_soft, r2_v4_soft_lr3e4, r2_v5_soft,
r2_v5_soft_lr3e4, ft_r1_model}`, jobs 65831944/45, 65801593–96, 66702111–15
(+66704310/11, 66706984/85, 66709772 for folds that landed on nodes whose
GPU TensorFlow could not see -- `cluster/gpu_check.py` caught every one),
66705892 / 66707144 / 66707165 (fine-tune), scores 65832477, 66706986,
66705892. Code `/scratch/davidg25/repo_r2` at a964292. Tile tables:
`outputs/hitl/student_eval/student_tiles_r1.csv`, `student_tiles_r2.csv`.

### 8b. Round 3 (2026-10-22): the hard-target control and a second seed

Same folds, same 400 reference tiles, same scorer. `hard_v4` / `hard_v5` are
`--dice-target hard` (the legacy folds' unweighted Dice beside the
certainty-weighted BCE); the `_s1` runs are `--seed 1` replicates of the
three recipes the conclusions rest on. Jobs 66709796/97, 66724078–82, score
66724083; tile table `outputs/hitl/student_eval/student_tiles_s1.csv`.

| run | Dice vs consensus | Δ vs legacy_v4 (seed 0) [95% CI] | fat bias (pp) | `dice_vs_teacher` mean / worst | chow max (worst fold, %) | CCl4 floor (worst slide, %) | epochs run (min–max) / val_loss max/min (worst fold) |
| --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| legacy_v4, seed 1 | 0.693 | −0.002 [−0.024, +0.021] | +0.34 | 0.809 / 0.590 | 0.196 | 0.282 | 6–11 / 5.2× |
| legacy_v5, seed 1 | 0.708 | +0.013 [−0.017, +0.047] | +0.42 | 0.772 / 0.379 | 0.267 | 0.370 | 6–11 / 6.2× |
| soft_v4, seed 1 | 0.683 | −0.011 [−0.033, +0.008] | +0.36 | 0.805 / 0.571 | 0.138 | 0.289 | 8–11 / 4.4× (Christina) |
| hard_v4 | 0.694 | −0.000 [−0.025, +0.024] | **+0.04** | 0.795 / 0.594 | 0.129 | 0.274 | 7–11 / 6.7× |
| hard_v5 | 0.579 | −0.115 [−0.187, −0.053] | −0.58 | 0.644 / **0.039** | 0.268 | 0.306 | **5–7** / 5.7× (one fold collapsed) |

**Seed-pooled** (each recipe's two seeds averaged per tile, then paired):

| contrast | Δ [95% CI] | seed 0 alone | seed 1 alone |
| --- | --- | --- | --- |
| legacy_v5 − legacy_v4 | **+0.022 [−0.002, +0.047]** | +0.029 [+0.006, +0.051] | +0.015 [−0.022, +0.054] |
| soft_v4 − legacy_v4 | +0.001 [−0.013, +0.016] | +0.012 [−0.009, +0.033] | −0.009 [−0.029, +0.007] |

**What this says, over §8.**

1. **The v5 gain is in the same direction under both seeds and about +0.02,
   and the pooled CI just includes zero.** It is a modest, consistent
   improvement from one model-reviewed round, not a large one: by batch it
   is carried by Evelyn (+0.10, where the reviewers removed lung), Jaya,
   09-24, 11-14 and Christina (+0.02–0.04), and it costs CCl4 (−0.04, the
   fat-free batch, where the v5 students call slightly more fat). Round 2 +
   the non-liver filter (`dataset_v6`, §8c when scored) is the test of
   whether a second turn adds to it.
2. **Soft-target and legacy are the same recipe on this grade: +0.001.**
   The per-seed swing (+0.012, −0.009) is larger than the difference between
   them. The soft target keeps its two advantages -- a stable validation
   curve to choose a checkpoint by, and the smallest over-prediction -- and
   nothing else.
3. **The hard target is not the control it was meant to be.** Beside the
   certainty-weighted BCE, the unweighted hard Dice trains *less* stably
   than either neighbour (validation swings 2.4–6.7× on v4, early stopping
   at epoch 5–7 on v5, one v5 fold collapsed to Dice 0.04), and scores at
   legacy parity on v4 (−0.000) and far below on v5 (−0.115). So the
   explanation in §8.3 -- that v5's `confidence/` map misleads the soft
   target -- is not supported: the hard target, which never reads that map,
   does worse on v5, not better. What the legacy recipe has that neither
   weighted recipe has is the batch-mean scaling, which mutes every batch
   that is mostly fat-free. Under per-pixel weighting those batches count
   in full, and on v5 -- where the corrector removed most of the fat from
   CCl4 and Evelyn (teacher floor 0.028% vs 0.160%) -- a larger share of
   the training signal is "predict nothing", which is where a Dice-driven
   model is fragile (`soft_dice_loss`'s docstring). The soft target
   survives it because a contested pixel still asks for something; the hard
   one does not.
4. **The recipe to carry forward is the legacy one for v5-type labels and
   the soft one when the confidence map is a true vote fraction (v4).**
   Neither per-pixel weighting is worth adopting for accuracy. The claim
   this project can make is the measured one: against a model-reviewed
   consensus, confidence weighting of the pseudo-labels changes nothing
   detectable; the labels themselves do.

Per batch, seed-pooled (`legacy_v4` / `legacy_v5` / `soft_v4`, with
`hard_v4`): Jaya 0.782 / 0.817 / 0.765 / 0.742; 04-29 0.799 / 0.803 /
0.786 / 0.864; Evelyn 0.331 / 0.430 / 0.362 / 0.419; 08-25 0.794 / 0.779 /
0.795 / 0.792; 09-24 0.817 / 0.849 / 0.829 / 0.784; 11-14 0.845 / 0.886 /
0.865 / 0.826; CCl4 0.357 / 0.314 / 0.365 / 0.371; Christina 0.825 / 0.847
/ 0.793 / 0.756.

### 8c. Round 4 (2026-10-22): students on `dataset_v6` -- a negative result

`dataset_v6` is the corrector refit on review rounds 1 + 2 applied to every
tile, with the 1,094 non-liver tiles dropped (`STEATOSIS_CORRECTOR.md` §11).
Its labels grade slightly *better* than v5 against the reference consensus
(pixel Dice 0.874 vs 0.868, object precision 0.951 vs 0.936, fat bias +0.08
vs +0.18 pp). The students trained on it do not. Jobs 66733629–31, score
66733632; tile table `outputs/hitl/student_eval/student_tiles_v6.csv`.

| run | Dice vs consensus | Δ vs legacy_v4 [95% CI] | Δ vs legacy_v5 [95% CI] | fat bias (pp) | `dice_vs_teacher` mean / worst | chow max (worst fold, %) | NASH min (%) | CCl4 floor (worst slide, %) |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| legacy_v5 (§8) | 0.724 | +0.029 [+0.006, +0.051] | — | +0.73 | 0.786 / 0.510 | 0.207 | 11.3 | 0.260 |
| **legacy_v6** | **0.694** | −0.001 [−0.021, +0.020] | **−0.030 [−0.052, −0.008]** | +0.53 | 0.774 / 0.488 | 0.198 | 8.6 | 0.410 |
| soft_v6 | 0.657 | −0.038 [−0.073, −0.006] | −0.067 [−0.103, −0.037] | +1.16 | 0.769 / 0.492 | 1.677 (Christina) | 11.4 | 0.366 |
| hard_v6 | 0.543 | −0.152 [−0.233, −0.081] | −0.181 [−0.254, −0.119] | −0.49 | 0.636 / 0.032 (collapsed) | 0.298 | 0.0 | 0.381 |

Per batch, legacy_v5 → legacy_v6: Jaya 0.827 → 0.806, 04-29 0.810 → 0.813,
Evelyn 0.378 → 0.316, 08-25 0.788 → 0.785, 09-24 0.847 → 0.829, 11-14
0.909 → 0.867, CCl4 0.387 → 0.324, Christina 0.842 → 0.811. The drop is on
every batch but one, and it is not the lung tiles: on the 374 reference
tiles the filter does not flag, legacy_v6 − legacy_v5 is −0.025; on the 26
it flags, −0.09 (and on Evelyn's 19 lung tiles every recipe scores ~0.01,
because the consensus there is empty and any predicted pixel zeroes the
Dice).

**What this says.** A second model-reviewed round, with the corrector
refit on both and the lung tiles removed, gave the student back exactly
what v4 gave: 0.694 vs 0.695. The round-1 gain (+0.029, seed-pooled +0.022)
did not compound; it vanished. The label set moved toward the consensus and
the student moved away from it, which means the thing that changed between
v5 and v6 is not captured by grading the labels on 400 reference tiles.
Two things changed at once, and seed noise on this grade is ±0.015, so
before any conclusion is drawn round 5 runs the ablation: `legacy_v5
nolung` (v5 labels, the same 1,094 tiles dropped: the exclusion alone),
`legacy_v6b` (the round-2 corrector's labels with every tile kept: the
corrector alone), and `legacy_v6 seed 1`. Candidate mechanisms, in the
order the ablation can rule them out: (1) seed noise; (2) the refit is more
conservative (91k flip-ins vs 105k, flip-in recall on the round-1 tiles
0.58 vs 0.63), so v6 adds less fat than v5 on the ~22,700 unreviewed tiles it
changed, and the student's +0.73 pp bias under v5 was closer to what the
reviewers draw than v6's +0.53; (3) the round-2 tiles were chosen where the
v5 students were *unsure*, so their reviews pull the corrector toward the
hardest 3% of the data, which is not where the reference tiles sit. The
soft and hard recipes on v6 are worse again (soft_v6 over-predicts on the
Christina fold, chow max 1.7%; hard_v6 collapsed a fold, as hard_v5 did),
which repeats §8b's finding that only the legacy loss trains these
corrector-written labels stably.

**Standing conclusion for the expert loop until the ablation lands:** one
round of reviews, propagated by the corrector and retrained, is worth
about +0.02 Dice against the reviewers' consensus; a second round chosen
by the students' uncertainty did not add to it. The pathologist round
(`outputs/hitl/rounds/r1_path`) should therefore be graded the same way
before anyone trusts a second round of it, and the per-pixel-weighted
recipes should not be used on corrector labels.

### 8d. Round 5 (2026-10-22): the ablation -- the round-1 gain does not survive any change

Three arms, legacy recipe, 8 folds each, graded on the same 400 tiles
(jobs 66739802, 66739803, 66744561; scores 66744556, 66744615; tile table
`outputs/hitl/student_eval/student_tiles_r5.csv`):

| arm | labels | training tiles | Dice vs consensus | Δ vs legacy_v5 [95% CI] | Δ vs legacy_v4 [95% CI] | fat bias (pp) | `dice_vs_teacher` mean / worst | CCl4 floor (worst slide, %) |
| --- | --- | ---: | ---: | --- | --- | ---: | --- | ---: |
| legacy_v4 (§8) | v4 | 37,166 | 0.695 | −0.029 [−0.051, −0.006] | — | +0.32 | 0.832 / 0.663 | 0.286 |
| legacy_v5 (§8) | v5 (round-1 corrector) | 37,166 | **0.724** | — | +0.029 [+0.006, +0.051] | +0.73 | 0.786 / 0.510 | 0.260 |
| **legacy_v5 nolung** (exclusion alone) | v5 | 36,182 | 0.683 | **−0.040 [−0.071, −0.011]** | −0.011 [−0.040, +0.019] | +0.89 | 0.791 / 0.518 | 0.377 |
| **legacy_v6b** (corrector alone) | v6 (rounds 1+2) | 37,018 | 0.687 | **−0.036 [−0.062, −0.012]** | −0.007 [−0.031, +0.018] | +0.84 | 0.768 / 0.472 | 0.500 |
| legacy_v6 (§8c, both) | v6 | 36,179 | 0.694 | −0.030 [−0.052, −0.008] | −0.001 [−0.021, +0.020] | +0.53 | 0.774 / 0.488 | 0.410 |
| legacy_v6, seed 1 | v6 | 36,179 | 0.668 | −0.040 [−0.071, −0.014] (vs v5 seed 1) | −0.027 [−0.047, −0.008] | +0.85 | 0.770 / 0.377 | 0.448 |

Seed-pooled: v6 − v5 = −0.035 [−0.055, −0.016]; v6 − v4 = −0.013 [−0.032,
+0.005]; v5 − v4 = +0.022 [−0.003, +0.046].

**What this says.**

1. **Dropping the non-liver tiles from training costs 0.04**, with the CI
   clear of zero, and the loss is on the ordinary reference tiles (−0.035
   on the 374 the filter does not flag), not only on the 26 lung ones
   (−0.11). Under v5 those 984 tiles carried an empty label with every
   alveolus flipped out at 0.995 precision: the student's richest supply of
   "a white hole is not a droplet". Without them the student calls more fat
   (+0.89 pp vs +0.73) and the CCl4 floor worsens (0.377 vs 0.260%). **The
   filter is for measurement, not for the training set.** Non-liver tiles
   stay in training as fat-free negatives and come out of the slide fat
   fraction (`STEATOSIS_NONLIVER_SLIDES.md`).
2. **The round-2 corrector's labels, with the tiles kept, are also 0.036
   worse than v5's**, although they grade better than v5's on the reference
   (§11 of the corrector doc). The refit changed 23,430 unreviewed tiles and
   added 1,047 uncertainty-selected reviewed tiles; the student trained on
   it over-predicts more (+0.84 pp), its CCl4 floor is the worst of any
   legacy run (0.500%), and its agreement with its own labels is the lowest
   (0.768). Labels that are more precise on the 400 contested reference
   tiles are not labels a 1.9M-parameter student at 256 px learns a better
   fat detector from; the two gradings have parted company, and the
   student's is the one the project reports.
3. **The round-1 gain is real but fragile.** v5 beats v4 under both seeds;
   every variant of v5 -- a second seed of the loop's next step, the
   corrector refit, the tile exclusion, both -- lands at or below v4. The
   seed spread of the v6 students (0.694 / 0.668) is itself larger than the
   v5 gain. So the honest statement of what one model-reviewed round buys a
   student is **+0.02 Dice toward the reviewers' consensus, once, and
   nothing yet compounds on it**. Label quality against the consensus went
   0.73 → 0.87 → 0.87 across the same three label sets while the students
   went 0.70 → 0.72 → 0.69: at this grade the student, not the label, is
   the bottleneck, and the next lever is the student (capacity, resolution,
   more epochs, or a loss that rewards the contested objects the reviewers
   fixed), not a third round of reviews.

**Decisions.** Train on every tile, with non-liver tiles kept as fat-free
negatives; use `flagged.txt` only in `nonliver_slides` and the cohort
table. Keep `dataset_v5` + the legacy recipe as the shipped student until
something beats 0.724 under two seeds. Grade every future round at the
student level, under two seeds, before adopting its labels. The
pathologist round (`r1_path`) is still worth running: its value is the
expert reference set and the audit of the model reviewers, which this
grade cannot provide.

### 8e. Round 6 (2026-10-22): a third seed, and a longer student

Interim: the wider (`--base-filters 48`) and larger-crop (`--crop 384`)
arms are still queued on Fir at the time of writing (jobs 66750001/2,
score 66750005); the rows below are from the interim score 66757461.

| run | Dice vs consensus | Δ vs legacy_v4 (seed 0) [95% CI] | fat bias (pp) | `dice_vs_teacher` mean / worst | NASH min (%) | CCl4 floor (worst slide, %) |
| --- | ---: | --- | ---: | --- | ---: | ---: |
| legacy_v4, seeds 0 / 1 / 2 | 0.695 / 0.693 / 0.720 (6 folds) | — / −0.002 / — | +0.32 / +0.34 / +0.34 | 0.832 / 0.809 / 0.838 | 9.8 / 10.0 / 10.2 | 0.286 / 0.282 / — |
| legacy_v5, seeds 0 / 1 / 2 | **0.724 / 0.708 / 0.690** | +0.029 [+0.007, +0.051] / +0.013 [−0.016, +0.046] / −0.004 [−0.037, +0.027] | +0.73 / +0.42 / +0.44 | 0.786 / 0.772 / 0.751 | 11.3 / 8.9 / **6.0** | 0.260 / 0.370 / 0.367 |
| legacy_v5, 20 epochs (seed 0) | 0.700 | +0.006 [−0.019, +0.029]; vs v5 at 11 epochs −0.024 [−0.044, −0.005] | +1.01 | 0.776 / 0.519 | 11.2 | 0.311 |

Seed-pooled v5 − v4: two seeds each +0.022 [−0.002, +0.048]; three v5
seeds against two v4 seeds, 400 tiles, **+0.014 [−0.011, +0.038]**; three
against three on the 300 tiles whose v4 seed-2 fold has finished (CCl4
and Christina missing, and CCl4 is where v5 loses) +0.028 [+0.009, +0.049].

**What this says.**

1. **The round-1 gain shrinks with every seed added: +0.029, +0.013,
   −0.004.** Three seeds of the v5 student span 0.690–0.724; three of the v4
   student span 0.693–0.720. The honest statement is now **+0.01 to +0.02,
   with a CI that includes zero**, and the v5 students are the more
   variable of the two (one seed's NASH minimum falls to 6.0% and its CCl4
   floor to 0.37%, against 9.8–10.2% and 0.28–0.29% for every v4 seed).
   The corrector-written labels are not only no better for the student,
   they make its training less reproducible.
2. **Training longer does not help.** Early stopping (patience 4) already
   ends most folds between epoch 5 and 10; given 20 the Evelyn fold runs
   to 19 and 08-25 to 14, and the pooled grade is 0.700 with the largest
   fat bias of any legacy run (+1.0 pp). The 11-epoch budget was not what
   held the student back.
3. The capacity arms (wider, larger crop) will say whether the student
   can be moved at all on this grade. Until they land, the project's
   claim stands as written in §8d: one model-reviewed round, propagated by
   the corrector, buys the student about +0.01–0.02 Dice toward the
   reviewers' consensus, within training noise; the labels themselves
   are 0.15 Dice closer to the reviewers than the teacher's were, and
   that is the deliverable the loop has actually produced.

### 8f. Where the student loses to the reviewers: an error taxonomy on the reference

`mashpath.hitl.student_errors` (2026-10-22; tables in `outputs/hitl/student_errors/summary.md`, montage `figures/student_errors_montage.png`)
splits the seed-0 v5 / v4 students' disagreement with the A/B consensus on the 400 reference tiles (out-of-batch folds, as in §8) into
objects (a candidate is fat for a side when ≥ 50% of its body is in that side's mask), pixels (each tile's XOR partitioned with a 3 px
band around objects both sides call fat) and tiles. Model-reviewed consensus, not ground truth: a "missed object" is one the reviewers called fat.

| mean Dice vs the consensus | tiles | v4 label | v5 label | v5 student | v4 student |
| --- | ---: | ---: | ---: | ---: | ---: |
| all | 400 | 0.725 | 0.868 | 0.724 | 0.695 |
| ≥ 500 consensus px, not lung | 221 | 0.926 | 0.918 | 0.895 | 0.889 |
| 1–499 consensus px, not lung | 31 | 0.787 | 0.658 | 0.669 | 0.587 |
| consensus empty, not lung | 122 | 0.459 | 0.877 | 0.525 | 0.484 |
| lung-flagged | 26 | 0.202 | 0.651 | 0.266 | 0.156 |

| share of the student's error, v5 / v4 | invented object | invented, part of one | invented, no candidate | boundary (3 px) | missed object |
| --- | ---: | ---: | ---: | ---: | ---: |
| of 1 − mean Dice (what the grade is made of) | 63% / 69% | 18% / 11% | 6% / 3% | 7% / 5% | 6% / 11% |
| of pooled XOR pixels (what the fat-rich tiles are made of) | 62% / 51% | 8% / 4% | 1% / 1% | 20% / 17% | 9% / 26% |

Recall of consensus-fat objects by body area, v5 / v4: < 100 px 54% / 49% (n = 68), 100–400 px 87% / 81% (3,492), 400–1,600 px 98% / 93%
(3,345), > 1,600 px 99% / 96% (647). Pooled pixel Dice (0.875 / 0.881) is the labels' level; 71% / 67% of boundary pixels are consensus-only (the student runs 1–2 px tight).

**Reading.** The 0.15 gap is not on the fat-bearing tiles: on the 221 non-lung tiles with ≥ 500 consensus px the students sit 0.02–0.03
under the labels, and what is left there is rim tightness and droplets under 100 px. It is on the fat-free tiles, and it is precision:
142 reference tiles have an empty consensus, the v5 student paints something on 73 of them (v4: 81), each scored 0, and those tiles are
66% of its deficit (58 non-lung tiles, 52%; the 26 lung tiles are a separate 17%). The v5 *label* on the 122 non-lung empty tiles is 0.877
-- the corrector removed the teacher's lumens -- but the student trained on it is at 0.525: it does not learn the removals. What it paints
is small (median 427 px a tile) and mostly objects the teacher labelled and both reviewers removed (42 of the 73 objects it invents on
non-lung empty tiles are `macro:accepted`): vessel lumens and sinusoidal spaces on CCl4 (28 tiles) and Evelyn (27). On fat-bearing tiles
the same habit is 42–44% precision on the `contested` / `rejected` classes (571 / 319 invented objects, v5) and 297 of 16,890 `micro`
specks. Per-tile Dice with empty = 1 is binary there, but that is the grade a chow or CCl4 slide needs (§7). The v5 student's +0.03 over
v4 is eight fewer Dice-0 tiles and contested-object recall (49% → 73%) bought with more invented objects (1,227 → 1,528); on the fat-rich tiles it nets +0.006.

**The next lever.** Not resolution (boundary is 7% of the deficit, its sign an offset a threshold shift fixes, ≤ 0.02) and not capacity
for recall (93% of consensus-fat objects, 98–99% above 400 px): false fat on fat-free tissue, in two parts. (a) Specks: a 100 px
minimum-component filter on the cached masks lifts v5 from 0.724 to 0.778 (v4 0.695 → 0.739) at no cost on the fat-rich tiles (0.895 →
0.897) and returns 21 of the 73 empty tiles to Dice 1 -- more than any training change in §8b–8e; at 200 px it eats droplets (0.876).
(b) Lumens: the other ~50 empty tiles carry components no area filter removes without the droplets (largest per tile: median 290 px,
upper quartile 1,908). That is a loss problem before an encoding one: the shipped legacy recipe scales each batch's loss by its mean vote
fraction (`legacy_batch_weight`), so a fat-free crop is trained only in proportion to the fat its batch-mates carry and a batch of
fat-free crops (CCl4, chow, most of Evelyn) not at all, and the per-pixel fix alone (`soft_v4`, 0.707, §8; folds on Fir, not taxonomised
here) did not move the grade. The arm to run next is a tile-level term that charges fat on an empty-label tile at the tile's price rather
than 300/262,144 of the BCE, with the corrector's removals as weighted hard negatives; of the capacity arms queued, the 384 px crop (a
lumen is told from a droplet by its wall and neighbours) is the one this taxonomy asks for, and the base-48 width is not.

### 8g. A minimum component area, chosen off the grade

`mashpath.hitl.minarea` (2026-10-22; `outputs/hitl/minarea/sweep_refine.md`, `sweep_refine_r2.md`, `reference_minarea150.md`). §8f's 100 px was swept on
the reference, i.e. on the grade. Here the threshold is chosen on the 1,516 usable round-1 REFINE tiles (1,600 less the 84 the reviewer called unusable or
nonliver; 188 slides, slide-disjoint from the reference), each predicted under the fold that held its batch out and scored against its single model read
applied by `apply.refine` -- the label `dataset_v5` trained on, so the student is graded against its own refined label, out of batch. Components are
8-connected on the thresholded, tissue-confined mask; grid {0, 25, 50, 75, 100, 150, 200, 300, 400} px. **Rule:** N = argmax of the mean tile Dice over all
usable REFINE tiles for the v5 student, ties to the smaller N; then the reference once. CIs are slide bootstraps of the paired Δ against N = 0.

| min area px | v5 Dice | Δ v5 [95% CI] | v4 Dice | v5 pooled | v5 bias pp | v5 on 427 empty | v5 on 1,089 non-empty |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.765 | — | 0.765 | 0.928 | +0.02 | 0.496 | 0.870 |
| 50 | 0.796 | +0.031 [+0.021, +0.041] | 0.785 | 0.928 | −0.00 | 0.604 | 0.871 |
| 100 | 0.805 | +0.040 [+0.028, +0.051] | 0.795 | 0.929 | −0.03 | 0.635 | 0.871 |
| **150** | **0.812** | +0.047 [+0.032, +0.063] | 0.798 | 0.927 | −0.11 | 0.691 | 0.859 |
| 200 | 0.788 | +0.023 [+0.001, +0.046] | 0.774 | 0.918 | −0.28 | 0.735 | 0.808 |
| 400 | 0.722 | −0.042 [−0.082, −0.000] | 0.708 | 0.862 | −1.04 | 0.897 | 0.654 |

**N = 150 px** for v5 and v4 alike (25 / 75 / 300 px: 0.788 / 0.801 / 0.755) -- 36.8 µm² at 0.495 µm/px, the teacher's own macro `min_area_um2` (40 µm²
= 163 px): the filter removes what the teacher's vocabulary never contained. 150 is a peak, not a plateau edge: it costs the non-empty tiles 0.011 and
three batches 0.01 each (Jaya, 2025-09-24, Christina; wins/losses 547/509 against 664/292 at 100, where no batch loses) and buys +0.08 / +0.12 / +0.19
on 2025-04-29 / Evelyn / CCl4. Of the 2.1% of predicted pixels it drops, 48% were in the refined mask: the gain is tiles, not pixels (pooled 0.928 → 0.927).

**Reference, once, at 150 px.** v5 0.724 → **0.782**, Δ +0.059 [+0.031, +0.092], 149 wins / 106 losses; v4 0.695 → 0.742, +0.047 [+0.020, +0.079]. Pooled
Dice 0.875 → 0.876 and the 258 non-empty tiles 0.854 → 0.853 (no cost on fat-bearing tissue); the 142 empty tiles 0.486 → 0.655 (69 → 93 at Dice 1); fat
bias +0.73 → +0.62 pp; non-lung 0.755 → 0.818. Per batch (v5): Jaya +0.018, 2025-04-29 +0.046, Evelyn +0.083, 2025-08-25 +0.025, 2025-09-24 +0.001,
2025-11-14 +0.005, CCl4 +0.265 (0.387 → 0.652), Christina +0.029 -- no batch loses; §8f's in-sample 100 px had given 0.778. **Round-2 check** (1,052 usable
of the 1,200 uncertainty-selected tiles, 181 empty, harder by construction): v5 0.732 → 0.762 at 100, 0.763 at 150 (+0.031 [+0.019, +0.046]; the rule picks
150); v4 0.735 → 0.747 at 100 (its argmax), 0.745 at 150 (+0.010 [+0.003, +0.017]). The 100–150 plateau holds; the gain is a third of REFINE's.

**Caveats.** Model-reviewed labels (one read on REFINE and round 2, the A/B consensus on the reference); one seed per label (`r3s1_*` have no `best.keras`
locally); the held-out `dice_vs_teacher` effect not re-run (`predictions_heldout.csv` keeps no masks). A prob-gated variant (drop a small component only when
its mean probability is under p) keeps rising to the grid edge at p ≥ 0.9 (0.824 at 400 px on REFINE): two parameters, not chosen, not spent on the reference.
A component filter is a measurement convention, not a model change: if adopted, the same N must be applied in the pipeline's slide-level fat fraction,
between the tissue confinement and the pixel count in `unet.predict_frame` (which `slide_summary` averages), where `teacher_rule_mask` -- the teacher's
area and shape projection, off by default -- already sits; neither is edited here.

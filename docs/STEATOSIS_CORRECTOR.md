# The corrector: propagating model-reviewed corrections to every tile

Written 2026-10-17, on round `r1_model` complete (2,400 / 2,400 tile reads).
Code: `mashpath/hitl/corrector.py` (features, fit, relabel) and
`mashpath/hitl/refeval.py` (REFERENCE agreement, teacher and corrector against
the A/B consensus, taxonomy, sanity, figures). Tests:
`tests/test_hitl_corrector.py`. Work dir: `outputs/hitl/corrector/`.

**Every label in this document is MODEL-REVIEWED.** The reviewers are Claude
vision agents (`reviewer_kind: model`) following
`docs/HITL_REVIEWER_PROTOCOL.md`. Their reads are not ground truth, are not
expert agreement, and are never admitted to the expert reference
(`ingest.py --reference-kinds pathologist`). Where this document says
"wrong", read "the reviewers disagreed with it".

---

## 1. Why a corrector

1,600 REFINE tiles were corrected, one read each; the training set has
37,650. Applying the corrections directly (`apply.refine_dataset`) changes 4%
of the tiles and leaves the other 96% with the v4 teacher's errors. But the
corrections are made at the level of OBJECTS -- every numbered candidate
outline (`candidates.enumerate_tile`) is kept, flipped in or flipped out --
and objects of the same kind look alike across tiles. So the reviewers'
verdict can be learned as a function of what is known about an object, and
that function applied everywhere.

The training target, per candidate on a REFINE tile (§ module docstring):
explicit `fat_macro` → 1; explicit vessel / clearing / artifact / nonliver /
fat_micro → 0; untouched → the teacher's call (a record lists only
disagreements); `unsure` → dropped. 68,841 candidate decisions on 1,558
tiles (1,600 records; 4 with `param_overrides` skipped because their ids name
another enumeration; 447 unsure dropped; 34 tiles have no modelled
candidate). 7,046 explicit verdicts, of which 6,944 disagree with the teacher.

**What is not modelled.** The `micro` class (10–40 µm² specks) keeps the
teacher's call (out): it is ~45% of candidates, never labelled, and flipped in
20 of 1,600 reads. Painted **regions** (missed droplets with no candidate)
cannot be propagated by an object model at all; §5 says how much of the
reviewers' change they are.

## 2. Features

`candidate_features`, deterministic (tested), 94 columns, grouped as the
protocol tells a reader to look ("read the rim, not the hole"):

| group | features |
| --- | --- |
| candidate table | area, label area / fraction, diameter, vote fraction / max, circularity, solidity, eccentricity, extent, aspect, border flag, distance to tile border, teacher red-cell fraction, teacher class one-hot, reason one-hot (15 + other) |
| the hole | grey mean / std / p10, RGB, H and E (`skimage.color.rgb2hed`), fraction of non-white "strands", red cells, core/full |
| the rim (3 px = 1.5 µm) | grey, darkness vs the tile's parenchyma, contrast with the hole, RGB, H mean and p90, E, red cells, nuclear-pixel fraction, tissue fraction |
| the ring (3–10 px, to 5 µm) | grey, H, E, red cells, nuclear fraction, other-white fraction (sinusoid network / fused cluster), non-tissue adjacency |
| stain-relative | object H, rim H, rim E, object grey minus the tile's parenchyma value |
| context | macro droplets and candidates within 50 µm, local label and white fraction, distance to the nearest large lumen (teacher vessel or ≥ 1,000 µm²) and to non-tissue |
| tile / stain | parenchyma median grey / RGB, H mean / p90, E mean, tissue fraction, teacher fat %, candidate / macro / contested counts, red-cell fraction |

**No batch identity.** The reserved R22-354 batch must pass through the same
rule, and a batch one-hot would learn "CCl4 → remove" as a prior instead of
from the objects. Every parameter is a `CorrectorConfig` field
(`--set key=value`).

## 3. Model and validation

`HistGradientBoostingClassifier` (lr 0.05, 400 iterations, 31 leaves, ≥ 40
per leaf, L2 1), sample weight = the record's trust (`confidence_scale` ×
`weight_label_not_ok`, as `apply` uses it). Five folds of **whole slides**
(`slide_folds`; 188 slides, 37–38 per fold, balanced in rows), out-of-fold
probabilities → isotonic calibration → final model refitted on all REFINE
rows. LightGBM is not installed; a CNN on the crop was not tried (§8).

**Out-of-fold, REFINE (68,841 decisions, 188 slides):**

| | value |
| --- | ---: |
| AUC | 0.990 |
| accuracy | **0.948** (teacher's own call: 0.899) |
| reviewer flips / corrector flips | 6,944 / 5,782 |
| flip-precision (corrector flips the reviewer also made) | **0.789** (in 0.747, out 0.919) |
| flip-recall (reviewer flips the corrector finds) | **0.657** (in 0.628, out 0.745) |
| Brier / ECE after calibration | 0.038 / 0.001 |

The AUC is high because the teacher's call is a feature and most decisions
are easy; accuracy against the teacher's 0.899 and the flip columns are the
numbers that describe the corrector. By teacher class:

| class | decisions | teacher acc | corrector acc | flips (model) | flip-precision | flip-recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contested | 14,372 | 0.756 | 0.841 | 2,889 in | 0.710 | 0.586 |
| rejected | 22,748 | 0.925 | 0.967 | 1,494 in | 0.818 | 0.715 |
| macro | 30,907 | 0.945 | 0.982 | 1,390 out | 0.919 | 0.745 |
| vessel | 814 | 0.979 | 0.990 | 9 in | 1.000 | 0.529 |

By batch (out-of-fold): accuracy rises on every batch (Jaya 0.905 → 0.935,
04-29 0.932 → 0.959, **Evelyn 0.777 → 0.986**, 08-25 0.915 → 0.947,
09-24 0.888 → 0.936, 11-14 0.911 → 0.952, CCl4 0.922 → 0.968, Christina
0.901 → 0.939). Flip-outs are precise everywhere they are frequent (Evelyn
0.991, CCl4 0.953); flip-ins are rare and unreliable on CCl4 (24 flips,
precision 0.08) and Evelyn (8, 0.38), which is the right direction for a
fat-free batch to fail in. `outputs/hitl/corrector/cv_by_{batch,class}.csv`.

**Operating point.** Threshold 0.5 on the calibrated probability (the
accuracy-optimal cut for a calibrated model; OOF accuracy 0.9476 there, vs
0.9459 at 0.4 and 0.9462 at 0.6). Raising it trades recall for precision:

| threshold | OOF accuracy | corrector flips | flip-precision | flip-recall |
| ---: | ---: | ---: | ---: | ---: |
| 0.3 | 0.943 | 7,059 | 0.716 | 0.728 |
| 0.4 | 0.946 | 6,568 | 0.745 | 0.705 |
| **0.5** | **0.948** | 5,782 | 0.789 | 0.657 |
| 0.6 | 0.946 | 4,913 | 0.830 | 0.587 |
| 0.7 | 0.942 | 4,314 | 0.842 | 0.523 |

**What it uses** (permutation AUC drop on its own rows): the teacher's call
(0.068), then tile-level counts and stain (`tile_n_macro`, `tile_h_p90`),
then size, border distance, vote, local droplet density and red cells in the
rim. Tile-level features matter because some reviewer decisions are
tile-level in substance -- the lung tiles of §6, where every accepted object
on a tile goes at once.

## 4. REFERENCE: A vs B, and teacher vs the A/B consensus

**Pending.** All 400 tiles have both reads (round complete 01:40), but the
evaluation (`python -m mashpath.hitl.refeval run`) is queued behind the relabel
in `outputs/hitl/corrector_run.sh`, and the laptop ran on battery at 4–5% from
~04:00, throttled to ~5 tiles/min. When it runs it writes
`outputs/hitl/corrector/refeval.{md,json}` and `ref_{all,agreed}_{pooled,batch,fat_bin}.csv`:
A–B object kappa (all, modelled, touched), pixel Dice, tile-call agreement;
teacher and corrector object precision/recall, pixel Dice and fat-% bias
against the consensus, with 95% slide-bootstrap CIs, pooled, per batch and
per fat bin.

The only number so far is a 12-tile dry run on two 09-24 slides (code check, **not a
result**): A–B pixel Dice 0.94; against the consensus, v4 Dice 0.90 with
fat bias −1.44 pp, v5 0.95 with +0.03 pp.

## 5. What the corrector cannot capture: regions

`python -m mashpath.hitl.corrector regions` → `region_share.csv` (pending, same queue).
Counted from the records: 22 `add` regions in the first 1,113 records, against
~4,000 object flips at that point. Regions are rare, but each one can be a
whole missed droplet.

## 6. Error taxonomy, and the lung finding

From the REFINE reads (out-of-fold rows, modelled classes; 6,944 flips):

| teacher said | reviewers said | flips |
| --- | --- | ---: |
| contested | fat_macro | 3,503 |
| rejected (shape) | fat_macro | 1,710 |
| macro | nonliver | 899 |
| macro | clearing | 436 |
| macro | vessel | 317 |
| macro | artifact | 57 |
| vessel | fat_macro | 17 |

75% of flips ADD fat (contested and shape-rejected droplets, many of them
edge-clipped); 25% remove it. The reason-level breakdown with `[edge]` flags
is `refeval taxonomy` → `taxonomy_{refine,reference}.csv`, plus
`figures/hitl_taxonomy.png` (pending).

**Lung in the Evelyn batch.** 933 of the 936 `nonliver` object verdicts are on
`2025-07-09_Evelyn_HE`, and reviewers called **72 of its 200 REFINE tiles lung**
(alveoli, thin capillary septa, bronchiolar epithelium; their notes). Every one
of the 23 Evelyn slides has some (1–11 of the sampled tiles), so the
sections carry lung beside liver on the same glass, and per-slide exclusion
cannot fix it. The teacher counts alveolar spaces as fat. That is the likely
explanation for two anomalies `STEATOSIS_TEACHER_V4.md` §2 left open: Evelyn's
derived-negative slides rising 0.78 → 1.15% under the watershed, and the v4
student's Dice dip on that fold. REFINE oversampled false-positive hunting,
so 36% overstates Evelyn's lung share. The v5 manifest's flip-outs per
Evelyn tile will measure it. **Recommendation:** a tile-level
liver/non-liver classifier, or a lung mask, before any Evelyn number is
quoted. The corrector removes lung objects one by one (out-of-fold flip-out precision
0.99 on Evelyn) but leaves the tiles in training as fat-free "liver".

## 7. The relabel: `outputs/dataset_v5_corrected/`

Same layout as `dataset_v4_local`: `images/`, `tissue/` are directory
symlinks; `labels/`, `confidence/` per tile; `weights/` for reviewed tiles;
`manifest.csv`, `manifest_excluded.csv`, `flips.csv`, `corrector.json`.

| tile kind | label | confidence (what `unet.py` reads as the fat vote fraction v) |
| --- | --- | --- |
| unreviewed, no flip | symlink to the v4 PNG | symlink to the v4 PNG (byte-identical) |
| unreviewed, flipped | v4 label; flipped-out candidates lose their whole reference component, flipped-in ones add their `core` pixels | the v4 vote everywhere the corrector agrees; **round(255 p)** on a flipped candidate's pixels, p = calibrated P(fat) |
| REFINE (reviewed) | `apply.refine` over the round's records | 0.5 ± 0.5 w, w = `apply.refine`'s weight map (as `refine_dataset`); `weights/` holds w |
| REFERENCE | **excluded from the manifest**; no file written | — |
| reviewed and called unusable / nonliver | excluded (`manifest_excluded.csv`, `unusable`) | — |

**Why p is the right confidence.** The trainer weights BCE by certainty
max(v, 1 − v) and Dice by v. A flip-out at p = 0.08 trains as certainty 0.92
background with Dice weight 0.08; a flip-in at p = 0.62 as certainty 0.62
fat with Dice weight 0.62. So a confident flip counts nearly in full and a
marginal one (p near the threshold) counts near "no information", on the
trainer's own scale, without any change to `unet.py`.

Manifest columns added or changed: `fat_fraction` (v5), `fat_fraction_v4`,
`label_px` (v5), `n_flipped_in`, `n_flipped_out` (the corrector's on
unreviewed tiles; the reviewers' on reviewed ones, with the corrector's
beside them as `corrector_flips_{in,out}`), `reviewed`. The v4 summary
columns (`unanimous_px`, `any_px`, `contested_of_label`) are the TEACHER's
and were not recomputed.

`outputs/dataset_v5_corrected_reserved/`: the R22-354 batch through the same
corrector, no reviews (none exist; `relabel_dataset(reserved=True)` refuses
corrections), so the diet contrast is measured under the same labeller.
Evaluation only, as before.

## 8. Sanity: v4 vs v5 (pending)

`python -m mashpath.hitl.refeval sanity` (queued) writes
`sanity_per_batch.csv` (slide fat, tissue-weighted, v4 vs v5 by batch and
cohort), `sanity_flips.csv` (corrector flips per batch), and
`sanity_reserved.json` (R22-354 chow vs NASH under v4 and v5: means, chow max,
NASH min, AUC, Cohen's d). `figures/hitl_fat_v4_v5.png` and
`figures/hitl_flip_montage.png` follow. What the CV predicts: CCl4 and
Evelyn fall (flip-outs dominate there, at precision 0.95 / 0.99), and the MASH
batches rise (flip-ins of contested and edge-clipped droplets, at precision
0.69–0.78).

**Run cost.** The full relabel is ~37k teacher enumerations. That was
~0.3–0.5 s per tile on an idle laptop, ~1 s under the GPU job, and far slower on the
lung tiles, where every alveolus is a "large lumen" and gets its own
distance transform in `candidate_features` (an exact KD-tree replacement
would remove that cost). `relabel --resume` continues a killed run from
`<dest>/_relabel_journal.jsonl`.

## 9. Caveats

1. **Model-reviewed, not ground truth.** The targets are Claude vision
   agents' reads. Their A–B agreement (§4) bounds what can be said; it is
   agreement between two reads of one model family, which will share
   systematic errors (a pathologist panel may disagree with both reads in the
   same way). Nothing here substitutes for the expert reference of
   `STEATOSIS_EXPERT_LOOP.md` §5.
2. **The corrector is the same family as its targets' producer.** It learns
   whatever the reviewers do consistently -- including consistent mistakes,
   and including reviewer habits that depend on rendering (the kit's overlay
   colours, dense-tile quadrants) rather than on tissue.
3. **Implicit acceptance is noisy toward the teacher.** An untouched
   candidate is taken as agreement. On a dense tile (150+ outlines) a reviewer
   cannot have adjudicated every one, so some "agreements" are omissions;
   flip-recall is a lower bound on what the reviewers would find given time.
4. **Sampling.** REFINE oversampled contested and false-positive-hunting
   tiles (`sample.py`), so its error rates are inflated relative to an
   ordinary tile, and the per-class rates are about candidates on those
   tiles. The REFERENCE set was drawn the same way.
5. **Regions are not propagated** (§5): missed droplets with no outline stay
   missed on unreviewed tiles.
6. **Tile-level decisions through an object model.** Lung tiles are removed
   one object at a time because every object on them looks like a lung
   object; the corrector has no notion of "this tile is not liver", and an
   unreviewed lung tile stays in the training set as a fat-free tile. A
   tile-level tissue classifier is the right fix (§6).
7. **No teacher change.** v5 is a label, not a teacher: object ids still refer
   to v4's enumeration, which is what makes the corrections and the corrector
   meaningful. A new reference version starts only with a new teacher.

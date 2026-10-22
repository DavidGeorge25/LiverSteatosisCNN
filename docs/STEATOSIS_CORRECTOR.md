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
0.99 on Evelyn) but leaves the tiles in training as fat-free "liver". **Built:
§10, the tile-level non-liver filter** (`mashpath/hitl/nonliver.py`), which
flags 27.6% of the Evelyn batch and takes its slide fat fractions from a
mean of 1.61% to 0.19%.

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

## 8. Sanity: v4 vs v5 (and v6, §11)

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
   tile-level tissue classifier is the right fix (§6); §10 builds it, and
   `outputs/hitl/nonliver/flagged.txt` is the exclusion list it produces.
7. **No teacher change.** v5 is a label, not a teacher: object ids still refer
   to v4's enumeration, which is what makes the corrections and the corrector
   meaningful. A new reference version starts only with a new teacher.

## 10. The non-liver tile filter

Written 2026-10-21. Code: `mashpath/hitl/nonliver.py`; tests:
`tests/test_nonliver.py` (7 tests, ~3 s, synthetic tiles only); work dir:
`outputs/hitl/nonliver/`; figure: `figures/nonliver_montage.png`.

**What it is.** A tile-level classifier, P(the reviewers would call this
512 px tile `nonliver` or `unusable`), applied to all 37,650 tiles of
`dataset_v4_local`, so that lung (and scanner background, tiles of blood,
necrosis, lymph node, duct epithelium) can be dropped or zero-weighted from
training and left out of slide fat fractions. It is the fix §6 and §9.6 ask
for. **The labels are model-reviewer tile quality calls, not pathologist
calls**: everything below inherits the caveats of §9.1-2.

### 10.1 Labels

`tile_calls["quality"]` from round `r1_model`. Positive = `nonliver` or
`unusable` (= `apply.UNUSABLE`, the set `refine_dataset` already excludes on
reviewed tiles); negative = `ok`, `edge`, `blurry`, `fold` (liver, if
imperfect); a read with no quality call is dropped (7 REFINE reads, 5
REFERENCE reads). The reviewed `nonliver` reads are overwhelmingly Evelyn
lung (111 of 123 reads). By the reviewers' notes, the 113 positive tiles
across both sets are lung 86 (all Evelyn), blood or clot 8, scanner
background / glass / out of focus 8, duct, airway or gut epithelium 6,
lymphoid tissue 5; only 20 positives lie outside Evelyn.

| set | tiles with a target | positive | of which `nonliver` / `unusable` | slides |
| --- | ---: | ---: | --- | ---: |
| REFINE (train) | 1,593 | 84 (5.3%) | 76 / 8 | 188 |
| REFERENCE (held out) | 399 | 29 any read (23 both reads) | 26 / 4 | 63 |

A REFERENCE tile has two reads. It is positive if **either** read is
(`y_any`, the primary target); the consensus (`y_both`) is reported beside
it. Of the 396 tiles with both reads, 21 are positive in both, 2 in A only,
4 in B only (Cohen's kappa 0.87); the splits are part-liver tiles one reader
called `edge`. For a filter whose false positive costs one tile in 37,650,
the recall-oriented reading is the right target. REFERENCE is used here as a
tile QUALITY label and is still never admitted to any set that trains the
U-Net.

### 10.2 Features (66 stain-robust + 9 stain, `tile_features`)

A pure function of the tile RGB, the exported tissue mask, the mpp and the
manifest row; 44 ms per tile. "White" is grey >= 200 (the loosest teacher
threshold) inside the tissue mask; "tissue" is the non-white part of it.

| group | features |
| --- | --- |
| white morphology (14) | white fraction; components per mm^2; share of white area in components >= 500 px, >= 2,000 px, >= 1,000 um^2 (a lumen), in the largest, in those touching the border; area-weighted solidity and circularity, p25 solidity, count of components >= 100 px; distance transform inside white (mean, p90, max) |
| tissue strands (6) | fraction of tissue within 2, 4, 8 px of white; mean / p50 / p90 distance to white. Alveolar septa are 1-3 cells thin, hepatocyte cords are not |
| nuclei (6) | Otsu on the haematoxylin OD (`rgb2hed`) within tissue: nuclear area fraction, nuclei per mm^2, mean and p90 nucleus area, share of small (< 40 px) nuclei; stain-relative darkness fraction |
| texture (28) | rotation-invariant uniform LBP histograms, P = 8 at R = 1 and 3 (monotone-grey invariant) over the tissue mask; GLCM contrast / homogeneity / correlation / energy at 2 and 8 px, 32 grey levels |
| quality (5) | tissue-mask fraction, dark fraction (grey < 60: scanner background), erythrocyte fraction (`detect.erythrocyte_mask`), bright fraction, grey SD |
| teacher (6) | manifest `fat_fraction`, `contested_of_label`, `unanimous_of_any`, any-vote and label fractions, `tissue_fraction` |
| stain (9, ablation only) | mean R, G, B of tissue; mean and p90 H and E; the Otsu H threshold; mean saturation. **Not in the carried model** |

No batch or slide identity. The 165 Evelyn `ok` reads are negatives in the
same training set, so "Evelyn stain" cannot be the positive class by itself.

### 10.3 Model, validation, results

Three candidates on the robust features, fitted on REFINE only:
`HistGradientBoosting` (300 iters, 15 leaves, min leaf 20, L2 1), a
median-imputed standardised logistic regression (C = 0.3), and the mean of
the two. Leave-one-slide-out over the 188 REFINE slides gives the
out-of-fold probabilities; the candidate and the threshold (max F1) are
chosen on those alone (`cv.json: selection`); the REFERENCE set is scored
once by the final refit. Chosen: **the mean, threshold 0.472** (OOF max-F1:
HGB 0.931, logistic 0.952, mean 0.958). The HGB learns thresholds and takes
NaN as a category; the logistic extrapolates along a feature the rare
classes sit at the end of (red fraction, dark fraction), which is where the
HGB alone missed.

| evaluation | n | pos | AUC | AP | precision | recall | tp / fp / fn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| REFINE LOSO OOF, t = 0.472 | 1,593 | 84 | 0.999 | 0.985 | 0.975 | 0.940 | 79 / 2 / 5 |
| REFINE 5-fold grouped (stability) | 1,593 | 84 | 0.999 | 0.979 | 0.938 | 0.905 | 76 / 5 / 8 |
| REFINE OOF, HGB + stain features (ablation) | 1,593 | 84 | 0.999 | 0.983 | 0.974 | 0.905 | 76 / 2 / 8 |
| REFINE OOF **outside Evelyn** | 1,393 | 12 | 0.992 | 0.707 | 0.875 | 0.583 | 7 / 1 / 5 |
| **REFERENCE, y_any** (held out) | 399 | 29 | 0.995 | 0.960 | 0.885 | 0.793 | 23 / 3 / 6 |
| REFERENCE, y_both | 399 | 23 | 0.992 | 0.912 | 0.769 | 0.870 | 20 / 6 / 3 |
| REFERENCE, `nonliver` reads only | 399 | 26 | 0.994 | 0.929 | 0.846 | 0.846 | 22 / 4 / 4 |
| REFERENCE **outside Evelyn** | 349 | 8 | 0.985 | 0.748 | 0.571 | 0.500 | 4 / 3 / 4 |

Adding the raw colour group does not help (F1 0.938 vs 0.931 for the HGB),
which is what one wants: the signal is morphology. Permutation importance on
REFERENCE (AUC drop when shuffled; evaluation only) is led by `lbp1_3`
(0.011), `white_solidity_w` (0.005), `red_frac` (0.002), `lbp3_3`,
`white_largest_of_tissue`, `nuc_area_p90`, `nuc_small_frac` -- texture,
white-space shape and nuclear size, no single feature dominating.

**Per-batch false-positive rate on reviewed liver tiles** (negatives
flagged), REFINE OOF and REFERENCE:

| batch | REFINE neg | FP | REFERENCE neg | FP |
| --- | ---: | ---: | ---: | ---: |
| 2025-03-07_Jaya HE | 195 | 1 | 45 | 0 |
| 2025-04-29HE | 199 | 0 | 50 | 0 |
| 2025-07-09_Evelyn_HE | 128 | 1 | 29 | 0 |
| 2025-08-25HE | 200 | 0 | 50 | 0 |
| 2025-09-24HE | 200 | 0 | 50 | 0 |
| 2025-11-14HE | 199 | 0 | 46 | 2 |
| 2026-04-20_CCl4_HE | 193 | 0 | 50 | 0 |
| P273-2026-02-13_Christina HE | 195 | 0 | 50 | 1 |

Every false positive is a reviewed `edge` or `blurry` tile: a large vessel
lumen with blood and a strip of wall (REFINE x2), a capsule/hilar portal
tract of ducts and vessels over a few hepatocytes (REFERENCE 2025-11-14 x2),
and one badly out-of-focus tile. None of the 1,408 REFINE `ok` reads is
flagged. The misses are the rare classes: tiles entirely of blood or clot
(4), necrotic/autolysed debris, glass with fragments, an out-of-focus tile,
biliary/gallbladder-type epithelium (2, one sitting exactly at the
threshold), a lymphoid capsule, gastric mucosa and stratified squamous
epithelium lining a lumen (Evelyn, 2). **Evelyn lung itself is caught: 72 of
72 REFINE positives out of fold, 19 of 21 on REFERENCE.** The `unusable`
class alone is caught 4 of 8 OOF and 1 of 4 on REFERENCE: this is a lung
filter with a weak hand on blood and debris, because the training set holds
12 non-Evelyn positives.

### 10.4 Applied to all 37,650 tiles (`scores.csv`, `slides.csv`, `batches.csv`, `flagged.txt`)

1,094 tiles flagged (2.91%). `fat_all` / `fat_kept` are the tissue-weighted
mean of the manifest (v4) `fat_fraction` per slide with and without the
flagged tiles, averaged over slides:

| batch | slides | tiles | flagged | % | slides with flags | fat all → kept (%) | Δ pp mean (worst slide) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 2025-03-07_Jaya HE | 29 | 4,350 | 92 | 2.11 | 22 | 3.90 → 3.97 | +0.07 (−0.01) |
| 2025-04-29HE | 43 | 6,450 | 6 | 0.09 | 4 | 2.34 → 2.34 | 0.00 |
| **2025-07-09_Evelyn_HE** | 23 | 3,450 | **953** | **27.6** | **23 of 23** | **1.61 → 0.19** | **−1.42 (−2.27)** |
| 2025-08-25HE | 40 | 6,000 | 3 | 0.05 | 3 | 9.04 → 9.04 | 0.00 |
| 2025-09-24HE | 25 | 3,750 | 0 | 0 | 0 | 7.82 → 7.82 | 0.00 |
| 2025-11-14HE | 24 | 3,600 | 10 | 0.28 | 6 | 9.65 → 9.66 | +0.02 |
| 2026-04-20_CCl4_HE | 37 | 5,550 | 16 | 0.29 | 12 | 0.16 → 0.16 | 0.00 (−0.02) |
| P273-2026-02-13_Christina HE | 30 | 4,500 | 14 | 0.31 | 10 | 8.62 → 8.64 | +0.02 |

What the flags are (by cheap image statistics; `dark` = grey < 60 on over
half the tile, `blood` = erythrocyte fraction > 0.25, `open` = white > 30%
of tissue): Evelyn 738 open (alveolar) + 213 dense (congested / collapsed
lung, bronchial wall) + 2 blood; Jaya 57 dark (black scanner background
that the slide-level tissue mask admits as tissue at `tissue_fraction` 1.0)
+ 8 blood + 23 dense (out-of-focus) + 4 open; the other six batches 3-16
tiles each: lymphoid tissue, blood, duct epithelium, and a few steatotic
liver tiles beside a large lumen or the tissue edge that are probably false
positives (see the 2025-11-14 and Christina rows of the montage). 940 of
the 1,094 flags have p > 0.9; 94 tiles sit within 0.15 of the threshold.

**Evelyn.** Every slide is flagged 17-39% (median 28%), consistent with §6's
72 / 200 on an oversampled REFINE and 21 / 50 on REFERENCE. Its slide fat
fractions fall from a mean of 1.61% to 0.19% (every slide drops, by 0.46 to
2.27 pp): on the v4 teacher, **almost all of Evelyn's "fat" is alveoli**. No
Evelyn number quoted from v4 or v5 should be read without this filter. The
other batches move by at most 0.07 pp (Jaya rises slightly because the
dropped tiles are fat-free background).

### 10.5 How to use it

`outputs/hitl/nonliver/flagged.txt` is a plain id list in the form
`corrector relabel --exclude` and `apply.read_ids` take; `scores.csv` has
`p_nonliver` per tile for a soft weight instead of a hard drop. Slide fat
fractions should sum over unflagged tiles (as `slides.csv: fat_kept` does).
The reserved R22-354 root is not scored here; `apply --src
outputs/dataset_v4_local_reserved` scores it the same way (features are
computed on the fly when `features.pkl` does not cover the root).

### 10.6 Caveats, and what a pathologist should spot-check

1. **Model-reviewed labels** (§9.1). "Lung" is what two Claude vision reads
   called lung. The montage is the check: `figures/nonliver_montage.png`
   shows the top-8 flagged tiles per batch and the 16 most borderline.
2. **The Evelyn confound was mitigated, not removed.** 111 of 123
   `nonliver` reads are Evelyn; the model saw 165 Evelyn liver tiles as
   negatives, has no batch identity and no raw colour, and adding colour
   did not help -- but the held-out proof outside Evelyn rests on 8
   positives (4 caught) and 349 negatives (3 flagged). Treat the non-Evelyn
   flags as candidates, not calls.
3. **Rare classes are under-learned.** Blood-filled and necrotic tiles,
   debris on glass, out-of-focus tiles: half are missed. A dozen more
   reviewed examples of each would fix most of it; the features that
   describe them (`red_frac`, `dark_frac`, `nuc_per_mm2`) are already there.
4. **The false-positive mode is a large lumen at a tissue edge** with a
   strip of liver beside it. Those tiles are nearly fat-free liver, so
   dropping them costs little; a pathologist should look at the
   2025-04-29, 2025-11-14 and Christina rows of the montage, where some
   steatotic parenchyma beside a vessel was flagged at p 0.5-0.8.
5. **Threshold.** Max-F1 on the REFINE out-of-fold probabilities; the
   precision-0.90 point (0.320) flags 8 instead of 2 REFINE negatives for
   the same recall. Either is defensible; the operating point is a
   `--threshold` away.
6. **Spot-check protocol** for a pathologist (about 20 min): the Evelyn row
   and borderline rows of the montage; 20 random Evelyn tiles with
   p < 0.1 (missed lung?); the 141 non-Evelyn flagged tiles
   (`scores.csv`, `flagged & batch != Evelyn`), sorted by p.

### 10.7 Commands and runtime

```
.venv/bin/python -m mashpath.hitl.nonliver features --workers 6        # 37,650 tiles: 407 s (44 ms/tile/core)
.venv/bin/python -m mashpath.hitl.nonliver fit                         # LOSO x 4 models + 5-fold: 64 s
.venv/bin/python -m mashpath.hitl.nonliver apply                       # < 1 s from features.pkl
.venv/bin/python -m mashpath.hitl.nonliver montage                     # figures/nonliver_montage.png
.venv/bin/python tests/test_nonliver.py
```

Outputs: `features.pkl/.json`, `model.pkl`, `cv.json`, `eval.md`, `oof.csv`
(per reviewed tile: every candidate's OOF probability and the REFERENCE
score), `scores.csv`, `slides.csv`, `batches.csv`, `flagged.txt`, and the
logs `features.log`, `fit.log`, `apply.log`.

## 11. Round 2: the corrector refit on r1 + r2, and `dataset_v6` (2026-10-22)

Round `r2_model` (`STEATOSIS_EXPERT_LOOP.md` §10b): 1,200 new tiles chosen
by `select.py` from the v5 students' uncertainty, student–teacher
disagreement and ensemble contest (840 active, 180 negative, 180 random;
slide-disjoint from the REFERENCE pool, none from round 1), read once each
by the same headless reviewers under the same protocol. 146 of the 1,200
came back `nonliver`: the active learner found Evelyn's lung on its own.

**Refit** (`outputs/hitl/corrector_r12/`; `corrector fit --corrections
outputs/hitl/rounds/r12_model --train-tiles sets/refine.txt --train-tiles
sets/refine_r2.txt`): 2,744 tiles, 188 slides, 16,370 explicit verdicts.
Out of fold (slide-grouped 5-fold, calibrated, threshold 0.5):

| | objects | teacher acc | corrector acc | flip-precision (in / out) | flip-recall (in / out) |
| --- | ---: | ---: | ---: | --- | --- |
| r1 fit, r1 tiles (§3) | 68,841 | 0.899 | 0.948 | 0.789 (0.747 / 0.919) | 0.657 (0.628 / 0.745) |
| r1+r2 fit, all tiles | 149,727 | 0.891 | 0.944 | 0.794 (0.735 / 0.920) | 0.654 (0.586 / 0.815) |
| r1+r2 fit, r1 tiles only | 68,841 | 0.899 | 0.947 | 0.807 (0.785 / 0.862) | 0.624 (0.579 / 0.763) |
| r1+r2 fit, r2 tiles only | 80,886 | 0.885 | 0.942 | 0.786 (0.698 / 0.952) | 0.676 (0.592 / 0.843) |

On the round-1 tiles the refit is at the same accuracy, more precise on
flip-ins (0.785 vs 0.747) and finds fewer of them (recall 0.579 vs 0.628):
the second round made it more conservative. The r2 rows are not comparable
to r1's -- those tiles were picked where the v5 students were unsure, so the
teacher is worse there (0.885; Evelyn 0.680 vs 0.777) and flips are denser.
Weak spots: 2025-04-29 on r2 tiles (flip-precision 0.63, recall 0.36) and
2025-11-14 (precision 0.66). Evelyn flip-outs are 0.995 precise.

**Relabel → `outputs/dataset_v6_corrected/`** with the REFERENCE pool and
`outputs/hitl/nonliver/flagged.txt` (§10) excluded: 36,179 tiles (v5:
37,166); excluded 1,471 = 1,094 flagged + 374 further REFERENCE + 3
unusable. 2,563 reviewed tiles, 22,711 unreviewed tiles changed, flips
91,149 in / 10,771 out (v5: 105,488 / 19,465 -- Evelyn's 9,697 flip-outs
are gone with the tiles rather than flipped). 47 min on 4 workers.

**REFERENCE (400 tiles, never in either fit) vs the A/B consensus**
(`corrector_r12/refeval.md`; A–B Dice 0.922):

| labels | object precision | object recall | pixel Dice (mean) | pixel Dice (pooled) | fat bias (pp) |
| --- | --- | --- | --- | ---: | --- |
| v4 teacher | 0.934 [0.883, 0.966] | 0.890 [0.875, 0.905] | 0.725 [0.654, 0.793] | 0.897 | +0.09 [−0.32, +0.54] |
| v5 (r1 fit) | 0.936 [0.923, 0.946] | 0.961 [0.951, 0.969] | 0.868 [0.831, 0.900] | 0.958 | +0.18 [+0.04, +0.35] |
| **v6 (r1+r2 fit)** | **0.951 [0.939, 0.960]** | 0.953 [0.942, 0.962] | **0.874 [0.842, 0.903]** | **0.963** | **+0.08 [−0.01, +0.21]** |

v6 ≈ v5 within the CIs, with the fat bias now centred on zero. Per batch
(Dice v4 / v5 / v6): Evelyn 0.31 / 0.76 / 0.77, CCl4 0.39 / 0.86 / 0.87,
04-29 0.79 / 0.90 / 0.92, 11-14 0.87 / 0.89 / 0.90, Jaya 0.82 / 0.90 / 0.89,
09-24 0.93 / 0.86 / 0.86 (still the one batch where v4 beats both). Flip
precision on agreed REFERENCE objects 0.863 (r1: 0.823), recall 0.724
(0.757).

**Sanity, v4 → v6** (slide fat, tissue-weighted, on the v6 tile set):
Jaya pos 4.63 → 5.25%; 04-29 pos 4.95 → 5.32, neg 0.27 → 0.17; **Evelyn pos
0.23 → 0.12, neg 0.11 → 0.03** (v4 on the v5 tile set read 1.65 / 1.01: the
filter alone removes almost all of Evelyn's "fat"); 08-25 pos 9.74 → 10.96;
09-24 7.82 → 9.07; 11-14 pos 10.08 → 11.09; **CCl4 0.154 → 0.019**;
Christina pos 8.93 → 9.93. R22-354 under the same corrector, no reviews:
chow mean 0.115 → 0.015%, chow max 0.155 → 0.024, NASH mean 11.85 → 13.29,
NASH min 9.80 → 11.45, AUC 1.0, Cohen's d 10.7 → 12.6 (v5: 13.0).

**Students on v6**: Fir `r4_v6_legacy` / `r4_v6_soft` / `r4_v6_hard`
(`/scratch/davidg25/outputs/dataset_r1v6`, jobs 66733629–31, score
66733632); results in `STEATOSIS_TRAINING.md` §8c.


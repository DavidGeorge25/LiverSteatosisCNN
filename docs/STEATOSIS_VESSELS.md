# Vessels, and the two places the pipeline could not see them

Design record for `configs/vessel.yaml`, `configs/hepatocyte_cap.yaml`, the
lumen fields in `steatosis/config.py`, and the loss change in `train/unet.py`.
Written 2026-09-18, after a visual audit of what the detector accepts and what
the student predicts.

The audit started from one complaint: *it goes on veins, and sometimes it does
not properly do it.* Both halves turned out to be true, and they turned out to
have four separate causes — one in the teacher, one in the student's loss, one
in the size cutoff, and one that is not a defect at all.

---

## 1. What a visual audit found that a survey could not

Every number in this project up to now has been a cohort mean. A mean over
tens of thousands of components is dominated by the easy ones, so the three
failures below all sat inside numbers that looked fine.

`tests/hard_tiles.py` exists because of that. It pins 27 tiles chosen for a
named reason — the largest lumen on a slide, a blood-filled vessel running
through fatty tissue, the tissue edge, the tiles where the shape filters throw
away the most area — and records what the detector says about each under two
config stacks. It is not ground truth and does not pretend to be; it records
what the detector DID, so a change to what it does is a decision rather than
something discovered later.

**The two false positives, both confirmed by eye on the fat-free cohort:**

*A perivascular space.* A wedge of clear space between a vessel wall and the
hepatocyte plate, accepted as one droplet worth **2.49% of its tile**. Roundish,
solidity 0.91, eccentricity 0.45 — it passes every shape filter because its
shape is not the problem.

*A vein lumen cut near its narrowest.* 46 × 55 µm, alone in otherwise
unremarkable tissue, worth **2.45% of its tile**, with erythrocytes plainly
visible inside it. A fat droplet is inside a hepatocyte and cannot contain red
cells.

**And the missed signal:** on the MASH cohort the shape filters reject
**3.809% of tissue area as `low_circularity` against 9.285% accepted** — 29% of
everything in the macro size band. Drawn with a colour per verdict, those
rejections are visibly fused pairs and triplets of real droplets. A merged pair
of tangent discs scores circularity ≈ 0.5 and eccentricity ≈ 0.87, so it fails
two filters at once and its whole area is lost. §4 is about that.

---

## 2. Asking whether it is a space, rather than whether it is the wrong shape

Circularity, solidity and eccentricity all answer *could this be a droplet*.
They answer it well for the elongated sinusoidal lumens they were tuned
against, and they cannot reach a vein cut round. The three rules in
`configs/vessel.yaml` ask the opposite question — *is there positive evidence
that this is a space* — and answer it three ways.

| rule | what it means | FP area removed | signal cost |
| --- | --- | ---: | ---: |
| `reject_erythrocyte_fraction` | red cells inside it | 10.5% | 0.1% |
| `reject_fused_to_lumen` | part of a raw white object too large to be fat | 0.5% | 0.0% |
| `reject_flooding_to_lumen` | floods into one when the threshold is relaxed | 0.7% | 0.0% |

Measured per component and weighted by AREA, since area is the reported
quantity, over 37 CCl4 slides against 14 MASH slides, 40 tiles each.

**Why the erythrocyte test is written the way it is.** The first draft was too
loose and found eosinophilic *cytoplasm*, which is everywhere — it read HIGHER
around real MASH droplets (0.32) than around CCl4 false positives (0.22), the
exact opposite of the intended meaning, and would have deleted signal where
signal is. The separation that works is the green channel: red cells are dark
in G where pink cytoplasm is not. Everything in it is a difference between
channels rather than an absolute level, because `LIMITATIONS.md` §11 names
absolute-unit thresholds as the component most likely to fail on a new
staining run.

It also opens by 3 × 3. Every white vacuole in these slides carries a
one-pixel reddish filigree from JPEG chroma subsampling at the hard dark/light
edge; read as blood, a ring of it inside a small droplet is a few percent of
that droplet's pixels, which is enough to trip an area-fraction rule. A red
cell is 6–8 µm, twelve to sixteen pixels here, so nothing real is at risk from
removing single pixels. That is the whole gap between the 1.1% signal cost at
`> 0` and the 0.1% at `> 0.005`.

**Why fusion is measured on the raw white mask.** The opening's job is to pinch
a bay off the vein it belongs to, after which the bay is a separate, round,
perfectly droplet-shaped component and nothing downstream can tell it was ever
attached. So the lumen mask is built *before* the morphology runs, and a
component counts as fused when a majority of its pixels lie inside a raw white
object over `lumen_min_area_um2`. Adjacency in the cleaned mask would be the
wrong test — after the opening there is a gap there by construction.

**Why flooding is a separate switch.** A neck can be pale rather than white:
above the relaxed cutoff, below the shipped one. Then the bay is its own raw
object, fusion does not see it, and only relaxing the threshold reveals that it
opens into the vein. `tests/test_vessel.py` pins that the two rules are not
measuring the same thing — if fusion alone caught the pale-neck case, one of
them would be redundant.

---

## 3. A size cap argued from anatomy rather than from tuning

`max_area_um2: 2000` admits a clear space 50 µm across. Macrovesicular
steatosis is **intracellular** — one droplet in one hepatocyte, nucleus pushed
to the rim — and a hepatocyte is 20–30 µm across, distended by a large droplet
to perhaps 40. A round clear space 50 µm wide is therefore not a droplet on
anatomical grounds, whatever its circularity says.

The accepted-component size distributions say the same thing. MASH's 99th
percentile is 960 µm² (35 µm); CCl4's is 1545 µm² (44 µm), larger than the cell
that would have to contain it:

| percentile | 50th | 90th | 99th | 99.9th |
| --- | ---: | ---: | ---: | ---: |
| MASH | 124 | 433 | **960** | 1518 |
| CCl4 | 57 | 246 | **1545** | 1808 |

| cap µm² | diameter µm | MASH area lost | CCl4 area removed | ratio |
| ---: | ---: | ---: | ---: | ---: |
| 1200 | 39.1 | 2.98% | 27.90% | 9.4:1 |
| **1500** | **43.7** | **1.12%** | **14.87%** | **13.3:1** |
| 1800 | 47.9 | 0.11% | 2.57% | 22.6:1 |

1500 is the conservative end and still well above any plausible hepatocyte, so
it rejects on anatomy rather than on tuning.

---

## 4. The merged droplets, and why the watershed is worth reopening

`fat.watershed` was implemented on 2026-08-29, measured, and deliberately left
off: it recovered droplets but raised the CCl4 false-positive floor **+61.8%**,
"roughly 4:1 against at every setting tried". The recorded diagnosis was
precise — CCl4's mean droplet size *rose* as its count rose, which identifies
what was being recovered as **vessel and sinusoidal lumens cut into pieces
round enough to pass `max_eccentricity`**, not fat.

That is exactly what §2 and §3 now reject. So the trade was worth re-measuring,
and it has moved (37 CCl4 slides, 14 MASH slides, 60 tiles each, identical
sampling):

| variant | CCl4 floor mean | MASH signal | worst CCl4 slide |
| --- | ---: | ---: | ---: |
| shipped | 0.1652% | 9.366% | 0.3416% |
| vessel + cap | **0.1299% (−21.4%)** | 9.263% (−1.10%) | 0.3416% (+0.0%) |
| watershed alone (Aug) | 0.2674% (+61.8%) | 10.695% (+14.19%) | 0.4991% (+46.1%) |
| watershed + vessel + cap | 0.1745% (+5.6%) | 10.549% (+12.63%) | 0.4325% (+26.6%) |
| …at `min_depth_um` 2.0 | 0.1632% (−1.2%) | 10.290% (+9.87%) | 0.4145% (+21.4%) |
| …at 2.5 | 0.1573% (−4.8%) | 10.059% (+7.39%) | 0.3998% (+17.0%) |
| …at 3.0 | 0.1514% (−8.4%) | 9.902% (+5.72%) | 0.3984% (+16.6%) |
| …at 4.0 | 0.1454% (−12.0%) | 9.702% (+3.59%) | 0.3602% (+5.4%) |
| …at 5.0 | 0.1437% (−13.1%) | 9.582% (+2.30%) | 0.3559% (+4.2%) |

**The mean trade has reversed.** Removing the lumens first cuts the watershed's
floor cost from +61.8% to roughly zero, and at depth 2.0 it recovers nearly 10%
of signal while the mean floor sits slightly *below* baseline. The August
conclusion was correct for the August detector and is not the right conclusion
for this one.

`watershed_min_depth_um` is the dial, and it is monotone in both directions at
once: deeper means fewer splits, so less recovered signal and less false
positive. The whole curve is above the old 4:1-against line.

**It stays off anyway, and that is the honest reading.** `evaluate.py` prints
the worst batch before the mean for a reason. At depth 2.0–3.0 the worst CCl4
slide still rises 16–21%, and at depth 3.0 the split helps 22 of 37 CCl4 slides
and hurts 15 — it redistributes rather than simply improving.

The interesting region is **depth 4–5**, where the mean floor is 12–13% *below*
baseline, the worst slide is only 4–5% above it, and the signal is 2–4% above
baseline instead of 1.1% below. That is better than `vessel + cap` alone on
every axis except the worst slide. Whether 5% on one CCl4 slide is worth 3–5
points of recovered droplet area is a judgement about what the number is for,
and it should be made deliberately rather than inherited from a default —
especially while §6 is open, since the slide driving the worst case is the one
that may not be fat-free at all.

---

## 5. The student had a different vessel problem, in its loss

The teacher rejects a vein lumen by measuring a whole connected component. A
convolutional student has no such step — it sees a neighbourhood and asks
whether the middle of it looks like fat, and the middle of a vein lumen looks
exactly like the middle of a droplet. Observed directly on the held-out CCl4
fold: a tile where the teacher reads **0.00%** and the student paints a whole
lumen at **1.27%**.

But that was the smaller half of it. `make_dataset` passed the confidence map
straight through as the Keras `sample_weight`, and confidence is the fraction
of ensemble members that voted **fat**. A pixel no member voted for therefore
had weight 0 — and `weighted_bce` reduces as `sum(bce*w)/sum(w)` while
`soft_dice_loss` forms both of its terms inside the same weight, so such a
pixel contributed to neither.

Measured on `dataset_v2`: **93.5% of the pixels in an average tile sat at
confidence 0** (median 95.9%, minimum 68.8%), and painting 3,600 px of invented
fat across them changed the loss by **exactly 0.0**. Every vessel lumen, tear
and sliver of glass the ensemble rejected was in that set — which is precisely
where the student was observed to invent fat while its loss stayed silent.

**The fix is not symmetric across the two terms, and the first attempt at it
was wrong.** Certainty weighting `max(c, 1-c)` was applied to both, and two of
eight folds collapsed to an empty mask (`dice_vs_teacher` 0.018 and 0.004,
external AUC 0.5); the survivors had validation loss oscillating between 0.38
and 1.78 epoch to epoch against a baseline that sat at 0.006 and was smooth,
which makes checkpoint selection a lottery. The cause, measured on empty-label
tiles:

| Dice weight | `sum(w*p)` | Dice term |
| --- | ---: | ---: |
| vote fraction | 11.5 | 0.9198 |
| certainty | 367.1 | **0.9985** |

Dice is **not symmetric**: numerator and denominator are both sums over the
positive class. Handing it certainty stops `sum(w*p)` being the model's
probability mass over the few thousand voted pixels and makes it the mass over
all 262,144 pixels of the tile, so on an empty label the term saturates with a
gradient of `1/(S+1)²`. 67% of the negative tiles carry an empty label.

So the two terms take different weights, and that division is the substantive
part:

* **BCE gets certainty.** It is a symmetric per-pixel classification loss, so a
  pixel nine members agreed about should weigh the same whichever way they
  agreed. This is what §5 of `STEATOSIS_TRAINING.md` always described.
* **Dice keeps the vote fraction.** Its behaviour is unchanged from the first
  eight folds, which were measured.

`weight_mode: vote_fraction` reproduces the published folds exactly, including
the blindness, because that is the thing being reproduced.
`tests/test_unet.py` pins all of it: that inventing fat now costs something,
that the old path is still reachable and still blind, and that switching
`weight_mode` does not move the empty-label loss — which is what would happen
if the Dice term were ever handed certainty again.

### And it does not pay off, which is the part to read

Eight folds, `lobo` against `lobo_certainty_bce`, same dataset, same
everything else. **External AUC is 1.000 on every fold of both runs**, so
neither model has lost the ability to rank the eight reserved animals. What
moves is the *gap*, NASH-min over chow-max:

| held-out batch | gap before | gap after | chow × | NASH × |
| --- | ---: | ---: | ---: | ---: |
| 2025-03-07_Jaya HE | 53× | 42× | 1.24 | 0.99 |
| 2025-04-29HE | 79× | 44× | **1.96** | 1.10 |
| 2025-07-09_Evelyn_HE | 55× | 57× | 0.90 | 0.92 |
| 2025-08-25HE | 62× | 55× | 1.14 | 1.01 |
| 2025-09-24HE | 43× | 49× | 0.92 | 1.04 |
| 2025-11-14HE | 82× | 49× | **1.75** | 1.05 |
| 2026-04-20_CCl4_HE | 70× | 63× | 1.13 | 1.00 |
| P273-2026-02-13_Christina HE | 64× | 44× | **1.72** | 1.18 |
| **mean** | **64×** | **50×** | | |
| **worst** | **43×** | **42×** | | |

Two things in that table are worth more than the mean.

**NASH barely moves (0.92–1.18) and chow moves a lot (0.90–1.96).** The folds
whose gap collapsed are exactly the ones whose chow rose. This is not a
detector becoming less specific in some general way; it is one end of a ratio
moving.

**The WORST gap is unchanged, 43× to 42×.** The mean falls because three folds
that had unusually *good* baseline gaps regressed toward the rest. And where
they regressed to is the interesting part: the teacher's own chow-max on these
slides is **0.182%**. The baseline student read 0.102–0.196% (mean 0.139),
mostly *below* its teacher. The corrected student reads 0.128–0.218% (mean
0.178), straddling it.

So fixing the loss made the student track its teacher more closely on normal
liver. §4 of `STEATOSIS_TRAINING.md` treats reading below the teacher as the
prize — "the one place the student can be shown to beat the teacher rather than
copy it" — and by that criterion this is a loss. But that criterion assumes the
teacher's 0.182% on chow is entirely false positive, and `LIMITATIONS.md` §1 is
exactly the statement that nothing in this repository can say so. A student
that under-reads its teacher on tissue where neither has been checked is not
obviously better than one that matches it.

### The gap is the wrong statistic, and this is what it looks like when it lies

`LIMITATIONS.md` §5 already says not to judge generalisation on `margin`,
because a min/max statistic over a handful of slides is sample-size dependent.
The same objection applies to the gap, and harder: it is a RATIO whose
denominator is a number near 0.001. Scored the way §5 asks for instead —
AUC, and a mean-based effect size — the picture is different:

| | baseline | certainty-BCE |
| --- | ---: | ---: |
| external AUC, every fold | 1.000 | 1.000 |
| **Cohen's d, slide level (mean)** | 9.53 | **9.86** |
| Cohen's d, worst fold | 8.94 | 8.56 |
| ratio of means (mean) | 111× | 91× |
| ratio of means, worst fold | 78.8× | 77.1× |
| chow mean | 0.0010 | 0.0012 |
| NASH mean | 0.1064 | 0.1093 |

**Discrimination is untouched.** Both models separate four chow animals from
four NASH animals by nine to ten standard deviations, with perfect AUC on
every fold, and Cohen's d is marginally *better* under the fix. What moved is
a ratio: chow rose from 0.0010 to 0.0012, two hundredths of a percentage
point, and that swings the headline by twenty per cent while changing nothing
about whether the animals are distinguishable.

Worth stating plainly because the project's own summaries lead with this
ratio — "the gap widens from 43.5× to 57.6×" in `STEATOSIS_TRAINING.md` §7 is
the same statistic. It is real, but it is a ratio of a large number to a tiny
one, and the tiny one carries the sampling noise `VIEWER.md` §2 measures.
**Report AUC and an effect size next to it, or the noise in the denominator
reads as a result.**

A threshold sweep on the P273 fold rules out the other explanation: at each
model's own best cut the gap is 69× and 50×, so the difference is not the 0.5
threshold meaning different things in two differently-balanced losses.

**What is settled and what is not.** The defect is settled: 93.5% of an average
tile carried zero loss weight, and inventing 3,600 px of fat there cost exactly
0.0. That is arithmetic. What the repair buys is settled too, and it is
*nothing measurable* — same AUC, same effect size, a slightly higher floor that
sits closer to the teacher's own. It costs nothing and it gains nothing that
these eight animals can show.

`weight_mode` therefore defaults to `certainty` on the grounds that a loss
which cannot see a false positive is not a defensible thing to build the next
change on — not on a claim that the numbers improved. They did not.
`--weight-mode vote_fraction` is one flag away, both runs are on disk, and the
40 annotated tiles are what would actually decide it.

`teacher_rule_mask` in `train/unet.py` is the complementary half: it keeps only
predicted components the teacher's own area/circularity/solidity/eccentricity
rules would accept. That is a projection, not a new rule — a component failing
one of those is not a disagreement with the teacher, it is an output the
teacher's vocabulary has no word for. On the held-out CCl4 fold it removes
**42.1% of predicted area** against **12.0%** on the training batches. Off
unless a caller asks for it, because it changes the reported fat fraction.

---

## 5a. The effect scales inversely with how much fat is really there

The 51-slide cohort survey in §2 and §3 is a laptop's worth of slides from two
batches. The `dataset_v3` export re-labels the whole collection with the new
teacher, which makes a much better test available: compare the two exports tile
for tile, same slides, same seed, same 150 tiles, and bin by how much fat the
OLD teacher found.

107 slides, four staining batches:

| baseline fat level | slides | v2 | v3 | change |
| --- | ---: | ---: | ---: | ---: |
| under 0.2% (reads as negative) | 15 | 0.110% | 0.067% | **−38.6%** |
| 0.2 – 1% | 16 | 0.751% | 0.707% | −5.9% |
| 1 – 5% | 38 | 2.663% | 2.620% | −1.6% |
| over 5% (clearly steatotic) | 38 | 9.445% | 9.355% | **−1.0%** |

Monotone, across batches the thresholds were never chosen on. A filter that
removed real fat would take a roughly constant *fraction* everywhere; this one
takes 39% from slides with nothing to find and 1% from slides that are
genuinely steatotic. That is the shape a false-positive filter should have, and
it is much stronger evidence than the two-cohort survey because the gradient
itself is the result — no single cohort's absolute number has to be trusted.

**It also speaks to an open question in LIMITATIONS.md §4**, which asks whether
`2025-04-29`'s 23 sub-1% slides are untreated controls or a detector failure:

| batch | all slides | its sub-1% slides |
| --- | ---: | ---: |
| 2025-04-29HE | −1.8% (n=38) | **−14.0%** (n=20) |
| 2025-03-07_Jaya | −1.0% (n=24) | −1.2% (n=4) |
| 2025-07-09_Evelyn | −10.0% (n=9) | −11.3% (n=4) |

A meaningful share of those near-zero readings was lumen rather than fat. It
does not make them controls — only the diet key can — but it moves the estimate
in that direction and says the residual floor on them is smaller than the
shipped numbers report.

---

## 5b. All nine staining runs, and the one measurement that is not self-graded

§2 and §3 were measured on the 51 slides that sit on a laptop: one positive
cohort and one negative one, both of which the thresholds were chosen against.
This is the same comparison on all 260 slides of the collection, seven of whose
staining runs these rules have never seen. 60 tiles a slide, same sampling,
`outputs/survey_9batches_both.csv` against the recorded
`outputs/survey_9batches.csv`.

| batch | slides | baseline | vessel + cap | change |
| --- | ---: | ---: | ---: | ---: |
| 2026-04-20_CCl4 (fat-free) | 37 | 0.165% | **0.130%** | **−21.4%** |
| 2025-07-09_Evelyn | 23 | 1.298% | 1.155% | −11.0% |
| 2025-04-29 | 43 | 2.176% | 2.130% | −2.1% |
| P273-2026-02-13_Christina | 30 | 8.067% | 7.964% | −1.3% |
| 2025-09-24 | 25 | 6.692% | 6.619% | −1.1% |
| 2025-03-07_Jaya | 29 | 3.709% | 3.672% | −1.0% |
| 2025-08-25 | 40 | 8.022% | 7.944% | −1.0% |
| 2025-03-28_Celina (reserved) | 8 | 4.749% | 4.702% | −1.0% |
| 2025-11-14 | 24 | 8.643% | 8.578% | −0.8% |
| **all** | **259** | **4.682%** | **4.614%** | **−1.45%** |

The ordering is the result. Every batch averaging 3.7-8.6% moves by 0.8-1.3%;
the two that move by 11% and 21% are the two with the least fat in them. The
CCl4 figure is **identical to the 51-slide local measurement**, on a cohort
that is the same, and the other seven batches did not degenerate, which is the
generalisation check `LIMITATIONS.md` §11 asks for.

### The reserved batch

R22-354 is held out on both axes — never trained on, and its staining run is
not in the training set at all. Per animal:

| slide | diet | baseline | vessel + cap |
| --- | --- | ---: | ---: |
| R22-354_3_WT-CHOW3 | chow | 0.0703% | 0.0703% |
| R22-354_1_WT-CHOW1 | chow | 0.0903% | 0.0903% |
| R22-354_19_ACLY656 CHOW4 | chow | 0.1469% | **0.0484%** |
| R22-354_16_ACLY656 CHOW1 | chow | 0.2023% | **0.1439%** |
| R22-354_7_WT-NASH1 | nash | 7.5844% | 7.5766% |
| R22-354_23_ACLY656 NASH4 | nash | 9.6448% | 9.6049% |
| R22-354_25_ACLY656 NASH 6 | nash | 9.7976% | 9.6660% |
| R22-354_8_WT-NASH2 | nash | 10.4565% | 10.4160% |

**Worst-case gap 37.5x -> 52.7x. Ratio of means 74x -> 106x.**

### Which overlay does the work

They are independent files because they buy different things, and on 260
slides the split is clear:

| | baseline | vessel only | + hepatocyte cap |
| --- | ---: | ---: | ---: |
| CCl4 floor, mean | 0.1652% | 0.1457% | **0.1299%** |
| 137 slides over 3% fat | 8.170% | 8.153% | 8.089% |
| R22-354 gap | 37.5x | 39.3x | **52.7x** |
| R22-354 ratio of means | 74x | 84x | **106x** |

`vessel.yaml` is close to free: half the floor reduction for **0.2%** of signal
across 137 steatotic slides. `hepatocyte_cap.yaml` takes the floor the rest of
the way and carries most of the diet-contrast gain, for a further 0.8%. So the
cap is where the trade actually lives, and the two can be adopted separately.

Read which animals moved. All four NASH animals are untouched: −0.01 to −0.13
percentage points on readings of 7.6 to 10.5%. Two chow animals do not move at
all. The two that do are precisely the two chow animals that were reading
HIGHEST — the ones whose "fat" was most likely lumen. The contrast widens
because chow was corrected, not because NASH was inflated, which is the only
version of that result worth having.

---

## 5c. Does a cleaner teacher make a better student? Yes, on the floor

`dataset_v3` is the whole collection re-labelled with vessel and cap on: 37,650
tiles, 251 slides, 8 batches, verified against its own fragments, and the same
tile count as `dataset_v2` so the two are directly comparable. Eight
leave-one-batch-out folds on each.

The control that matters is the MIDDLE column, not the left one:
`lobo_certainty_bce` shares the fixed loss weighting with the v3 run and
differs only in the labels, so it isolates the teacher.

| | worst chow | mean chow | worst gap | mean gap | CCl4 floor | floor worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lobo` (v2 labels, old weighting) | 0.196% | 0.139% | 43x | 64x | 0.120% | 0.284% |
| `lobo_certainty_bce` (v2 labels) | 0.218% | 0.178% | 42x | 50x | 0.125% | 0.311% |
| **`lobo_v3_certainty`** | 0.209% | **0.120%** | **44x** | **74x** | **0.099%** | **0.247%** |

Against its control the new teacher improves every column: mean chow 0.178 ->
0.120%, CCl4 floor 0.125 -> 0.099%, worst floor slide 0.311 -> 0.247%, dice
0.835 -> 0.848. Against the ORIGINAL run it is still ahead on mean chow, mean
gap, floor and worst floor slide. **Six of eight folds have lower chow than
either v2 run.**

**The prediction held.** §5b said the teacher removed false positives and left
real fat alone; if that were wrong, the student's NASH readings would have
fallen too. Mean NASH across folds: **8.457% / 8.751% / 8.470%** for the three
runs. It did not move.

**What did NOT improve, and should not be claimed.** External AUC is 1.000 on
every fold of all three runs, and Cohen's d is 9.53 / 9.86 / 9.66 --
indistinguishable. Discrimination between four chow and four NASH animals was
never the weak point and is not what this buys. What it buys is the FLOOR, and
the floor is what half the specificity argument rests on (`LIMITATIONS.md` §2).
The mean gap moving 50x -> 74x looks like the headline and is not: it is a
ratio whose denominator is 0.0012, and §5's warning about that applies here
too. **Quote the floor.**

One fold runs the other way: `2025-11-14` chow 0.102 -> 0.209%, and it is what
keeps worst-case chow at 0.209% rather than ~0.13%. Everything else improved,
so it reads as one fold's behaviour rather than a trend, but it is why the
worst-case column does not move.

---

## 6. What is not a defect

The worst CCl4 slide, `R26-122-33_HE_92` at 0.342%, does not move under any
rule in §2 or §3. Its highest tiles were read by eye, and they show round,
sharply bounded, optically empty vacuoles in a field, at the size and spacing
of macrovesicular droplets — one tile at 7.09%.

Carbon tetrachloride classically causes centrilobular **fatty change** as well
as necrosis, by inhibiting lipoprotein secretion. `LIMITATIONS.md` §3 already
records that the cohort's fat-free status rests on the model type and on visual
review of QC overlays, with **no study metadata** to confirm diet or treatment
arm. This is the first direct visual evidence against the assumption.

Nothing here has been tuned to suppress those vacuoles, and nothing should be.
Tuning a detector against a negative control that is not negative bakes the
error into every parameter chosen afterwards, and the CCl4 floor is the
quantity half this project's specificity argument rests on. It raises the value
of the metadata request in `LIMITATIONS.md`'s priority list, which costs an
email.

---

## 7. Running it

```bash
# The two overlays are independent and compose left to right.
python -m mashpath.cli survey --group MASH=... --group CCl4=... \
    --config configs/tuned.yaml \
    --config configs/vessel.yaml \
    --config configs/hepatocyte_cap.yaml

# The hard-tile bank: check, then look at what moved.
python tests/hard_tiles.py
python tests/test_vessel.py

# All nine staining runs, all four variants, one job. EIGHT workers, not
# thirty-two -- see the header of the script for the Lustre reason.
sbatch cluster/survey_variant.sbatch \
    base: vessel:configs/vessel.yaml cap:configs/hepatocyte_cap.yaml \
    both:configs/vessel.yaml,configs/hepatocyte_cap.yaml
```

**The control that matters most.** With every switch off, the survey reproduces
`outputs/survey_9batches.csv` to a maximum absolute difference of **0.0** across
all 51 local slides, and `tests/regression_steatosis.py` passes byte-identical
on both its cases. Nothing in this change moves a number until it is asked to.

(That CCl4 case had been SKIPping since the slides were filed under `data/` —
the golden files were committed but the case had not actually run. It is the
one that tests the REJECT path, which is what this whole change is, so it is
now looked up in both locations.)

---

## 8. What was left running, 2026-09-18

Everything below is queued on Fir with dependencies; none of it is needed for
§§1-6, which are measured and complete on the 51 local slides.

```
dataset_v3           252 array tasks, teacher = tuned + vessel + hepatocyte_cap
  -> dataset_finalize   refuses an incomplete export (see finalize_flat_dataset)
    -> lobo_v3_certainty  8 folds on the new labels
  -> survey_9batches_{both,vessel}.csv   nine batches incl. reserved R22-354
dataset_guard        resubmits Lustre-killed tasks, rebuilds the chain, max 4 rounds
```

**The export was STOPPED at 136 of 252 slides, deliberately.** Fir's nodes were
saturated — fc30554 at 178 of 192 CPUs and 766 of 768 GB allocated across nine
users — and this workload is memory-bound. Tasks whose work takes ~40 s on a
quiet node were 49 minutes in and climbing, with **zero completions in 21
minutes**. They were heading for the 90-minute wall, and this script's own
header says why that is the worst outcome: a TIMEOUT bills the full wall clock.
Seventeen tasks x 90 min x four guard rounds is on the order of 200 core-hours
of the group's fairshare to produce nothing.

**It is resumable, not wasted.** `export_one` writes one manifest fragment per
slide and re-exports nothing, so on a quieter day:

```bash
# the 116 slides with no fragment yet
cd $MASHPATH_ROOT && python - <<'PY' > /scratch/$USER/v3_missing.txt
from pathlib import Path
done = {p.stem for p in Path("/scratch/$USER/outputs/dataset_v3/manifest_parts").glob("*.csv")}
for ln in open("/scratch/$USER/train_slides.txt"):
    if Path(ln.strip()).stem not in done: print(ln.strip(), end="")
PY
sbatch --array=1-$(wc -l < /scratch/$USER/v3_missing.txt)%15 \
    cluster/dataset_array.sbatch /scratch/$USER/v3_missing.txt 150 dataset_v3 \
    configs/vessel.yaml configs/hepatocyte_cap.yaml
```

then finalize and train as in §7. `finalize_flat_dataset` refuses until all 252
are present, so a partial export cannot leak into a manifest.

The 136 slides already exported are not idle either — they are what §5a is
measured on.

**And a caveat on the cluster numbers generally.** Wall-clock per task on Fir is
not a measure of anything in this repository. Profile on a quiet node before
concluding anything about cost; two attempts to profile this workload were
themselves killed by the contention they were measuring.

# Small-droplet round

Opened 27 December 2026, after Dr. Wang marked missed steatosis on an analysed
field and asked for it to be improved.

## What the complaint turned out to be

Measured on the pathologist's held-back fields. The model's hit rate is a steep
function of droplet size and nothing else that was tested matters much:
crowding makes no difference, and rim contrast differs by about a tenth between
found and missed droplets at every size.

| droplet size | share of her objects | share of fat area | model finds |
|---|---|---|---|
| under 5 µm | 45% | 7% | 5% |
| 5-7 µm | 21% | 9% | 43% |
| 7-10 µm | 14% | 11% | 81% |
| 10-15 µm | 10% | 17% | 93% |
| over 15 µm | 10% | 56% | 100% |

Two thirds of what she counts is under 7 µm and it is a sixth of the area. That
is why "missed a quarter of the fat" and "missed most of the droplets" are both
true, and it is why the right fix depends on which number a paper reports.

## Why it misses them

Not a threshold problem and not only a filter problem. Reading the model's own
probability on her labelled droplets:

* under 5 µm: median peak probability 0.02. It is confidently blind.
* 5-7 µm: median 0.33. There is signal; the 0.5 cut and the 150 px floor lose it.
* 7-10 µm: median 0.98. It sees these clearly and the 150 px floor throws them away.

The training labels are not empty of small droplets, so this is not a missing
label problem either: 30% of training objects are under 7 µm against her 66%,
depleted about twofold but present. The likelier cause is the loss. Small
objects are 30% of the training objects and 5% of the training area, and soft
Dice is an area measure, so they contribute almost nothing to the gradient.

## The workaround

The model has a scale band rather than a size blindness. Shown a magnified tile
it finds small droplets and starts losing large ones:

| size | 1x | 1.5x | 2x | 3x |
|---|---|---|---|---|
| 0-5 µm | 5% | 22% | 31% | 21% |
| 5-7 µm | 43% | 72% | 66% | 47% |
| 15-25 µm | 100% | 96% | 91% | 19% |
| over 25 µm | 100% | 93% | 33% | 22% |

So run it at more than one magnification and take the higher probability per
pixel. No retraining. On the work fields, 1x with 1.5x against 1x alone:

| size | 1x | 1x + 1.5x |
|---|---|---|
| under 5 µm | 7% | 31% |
| 5-7 µm | 48% | 81% |
| 7-10 µm | 87% | 94% |
| 10-15 µm | 98% | 99% |
| over 15 µm | 99% | 99% |

The union adds false positives, and raising the threshold pays most of that
back, which single-scale cannot do because it has nothing in hand to spend.

## The rule, fixed before the held-back fields are read

**Selection** is on the pathologist's 69 work fields only. Candidates are the
scale sets {1x}, {1x,1.25x}, {1x,1.5x}, {1x,1.25x,1.5x}, {1x,1.5x,2x} crossed
with threshold 0.5, 0.6, 0.7 and minimum component 0, 50, 150 px.

**Pick:** the candidate with the highest recall of her under-7 µm droplets,
among those whose false fat on the work fields is no more than 1.5 points above
the live setting (1x, 0.5, 150 px) and whose pooled Dice is not below it.

**Gates, all three required before anything ships:**

a. False fat on the 36 held-back fields no more than 1.5 points above live.
b. Worst CCl4 slide at or under 0.35% fat, the protocol's standing floor.
c. Chow and NASH stay separated on the reserved R22-354 slides, every chow
   slide below every NASH slide.

**The held-back fields are read once, at the chosen point, after the gates.**
They have been used before in this round for diagnosis, so the size table above
is not blind; the operating point is what is being tested here and that choice
is made on the work fields alone.

## Standing caveat

This is a workaround at inference, not a model that understands small droplets.
Under 5 µm it reaches about a third of what she marks, from a twentieth. The
training-side fix is a loss that does not weight an object by its area, and that
is the next round.

## Results as they land

**Pick, made on the work fields by the rule above (27 Dec).**
1x + 1.25x + 1.5x, threshold 0.7, no minimum component size.

| work fields | live (1x, 0.5, 150 px) | pick |
|---|---|---|
| under-7 µm droplets found | 1.3% | 25.4% |
| false fat | 28.7% | 29.7% |
| pooled Dice | .727 | .746 |

**Gate (c), chow against NASH on the reserved R22-354 slides: passes.**

| setting | worst chow | mean chow | lowest NASH | separated |
|---|---|---|---|---|
| live: 1x, 0.5, 150 px | 0.197% | 0.118% | 12.32% | yes |
| 1x, 0.5, 50 px | 0.330% | 0.155% | 13.19% | yes |
| 1x+1.5x, 0.7, 0 px | 0.469% | 0.197% | 13.73% | yes |
| **pick: 1x+1.25x+1.5x, 0.7, 0 px** | **0.490%** | 0.203% | 13.80% | yes |
| 1x+1.25x+1.5x, 0.6, 0 px | 0.622% | 0.244% | 14.27% | yes |

The diet comparison is never close to failing: twenty-eight fold between the
worst chow slide and the lowest NASH one at the pick. But false fat on lean
liver more than doubles, 0.197% to 0.490%, and that is the number gate (b) is
about. Read against the standing 0.35% floor, chow would fail. Gate (b) is on
CCl4, which is the cohort the floor was written for, and it is running.

**Gate (b), CCl4 floor: running.**

**Gate (b), the CCl4 floor: FAILS.** r8 seed 0 with the CCl4 fold held out,
5,500 tiles over 37 slides. Ship gate is worst slide at or under 0.35%.

| setting | worst slide | mean | verdict |
|---|---|---|---|
| live: 1x, 0.5, 150 px | 0.245% | 0.106% | pass |
| 1x, 0.5, 50 px | 0.257% | 0.114% | pass |
| 1x+1.5x, 0.7, 0 px | 0.398% | 0.157% | fail |
| **pick: 1x+1.25x+1.5x, 0.7, 0 px** | **0.406%** | 0.159% | **fail** |
| 1x+1.25x+1.5x, 0.6, 0 px | 0.469% | 0.178% | fail |

So the pick does not ship. The held-back fields stay unread, and the web app
stays on the live setting. Magnification does find the small droplets, and it
also invents fat on scarred liver, which is exactly what this gate exists to
catch. The chow reading had already pointed the same way.

Two honest readings of this. Either a stricter multi-scale point clears the
floor and keeps enough of the gain to be worth the cost, or the union of scales
is not the answer and the retrained model is. The first is a search over
threshold and minimum size with the floor as a constraint; the floor is a
constraint, not a selection criterion, so searching under it does not spend the
held-back set. It is still a weaker claim than the blind pick was, and it is
recorded here as such.

## A correction, and a much simpler answer

The pick rule above optimises recall of droplets under 7 µm. That was the wrong
target and I set it myself. Dr Wang's five marks measure 9.2 to 12.3 µm, which
I had measured off his own image before any of this sweeping. His complaint is
about the 7 to 15 µm band, not the band below 7. The diagnosis found that size
explains the misses and I then went after the smallest size there is, rather
than the size he circled.

Read at the band he actually marked, single scale, no magnification anywhere:

| 1x, threshold 0.5 | 7-15 µm found | under 7 µm | false fat | pooled Dice |
|---|---|---|---|---|
| minimum 150 px (live) | 71.9% | 1.3% | 28.7% | .727 |
| **minimum 50 px** | **80.7%** | 10.6% | 29.0% | .742 |
| minimum 0 px | 81.7% | 12.6% | 29.1% | .745 |

1,207 droplets in that band over the 69 work fields. Dropping the minimum
component size from 150 px to 50 px recovers nine tenths of the gap in his band
for three tenths of a point of false fat, and pooled Dice goes up.

**It passes every gate, and they were already measured.**

| | live, 150 px | 50 px | gate |
|---|---|---|---|
| CCl4 worst slide | 0.245% | 0.257% | 0.35% ceiling, passes |
| worst chow slide | 0.197% | 0.330% | below every NASH slide, passes |
| lowest NASH slide | 12.32% | 13.19% | separated |
| held-back missed | 25.7% | 22.1% | |
| held-back false fat | 12.5% | 13.8% | |
| held-back pooled Dice | .804 | .819 | |

The held-back line needs no new read: those numbers come from the threshold and
minimum-size sweep already run on 2026-12-27, so the set is not spent again.

Why 50 and not 0. A minimum of 0 lets a single pixel over the threshold become
fat, and the gain over 50 px is one point in his band. 50 px is 12 µm², about
4 µm across, which is under anything a pathologist would call a droplet and
still a real floor against speckle.

So the answer to his email is a one-line change, not a new model, and not
magnification. Multi-scale was chasing a band he did not ask about and it fails
the floor doing it.

## Multi-scale against the one-line fix, on his band

Sweeping multi-scale up to threshold 0.95 to find a point under the floor, and
reading the same band:

| setting | 7-15 µm | under 7 µm | false fat | pooled Dice |
|---|---|---|---|---|
| **1x, 0.5, 50 px** | **80.7%** | 10.6% | 29.0% | .742 |
| 1x+1.25x+1.5x, 0.7, 50 px | 81.4% | 20.2% | 29.4% | .742 |
| 1x+1.25x+1.5x, 0.8, 50 px | 77.1% | 17.4% | 28.6% | .733 |
| 1x+1.25x+1.5x, 0.9, 50 px | 71.2% | 13.6% | 26.8% | .715 |

On the band he circled, multi-scale buys seven tenths of a point over the
one-line change, for four to five times the inference cost and a floor it does
not clear until the threshold is so high that his band is worse than live. Its
only real advantage is the band under 7 µm, which is not what he asked about.

So multi-scale is parked. It is written up because the scale band is a real
property of this model and worth knowing, and because the retrained arms are
aimed at the same band from a better direction.

## What shipped

`MIN_AREA` 150 to 50 in the analysis settings, one line. The record panel in
the app printed "about 7 µm across" as a constant; it now works the figure out
from the case's own scale and the setting, so it cannot drift from the number
it describes again. The test fixture's deliberate under-the-floor speck was
100 px, which the new floor would have counted, so it is 36 px now and still
tests what it says it does.

Not deployed. The change is on the branch and the live site is untouched,
because Dr Wang may have written numbers down from it.

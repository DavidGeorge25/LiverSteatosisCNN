# What it costs to make the model call smaller droplets

27 December 2026. Prompted by Dr. Wang's note that obvious steatosis is missed.

Measured on the pathologist's 36 held-back fields, with her labels as the answer
key, using the model the web app serves (`models/steatosis_final`). The 69 work
fields are used to pick a setting; the held-back fields are used to report it.

**Check on the method.** Run against r8 seed 0 at the live setting this
reproduces the published line exactly: field Dice .392, pooled .802, missed
25.4%, wrong 13.3%. The deployed model sits in the same place: field .388,
pooled .804, missed 25.7%, wrong 12.5%. So the trade-off recorded in
`docs/VESSEL_ROUND_PROTOCOL.md` is the trade-off the app is running.

## The size of the thing being argued about

Of the 1,362 droplets she labelled on those fields:

| droplet size | objects | share of objects | share of fat area |
|---|---|---|---|
| under 7 µm | 900 | 66% | 16% |
| 7-10 µm | 186 | 14% | 11% |
| 10-15 µm | 136 | 10% | 17% |
| 15-25 µm | 113 | 8% | 36% |
| over 25 µm | 27 | 2% | 20% |

Two thirds of what she counts is under 7 µm, but it is only a sixth of the area.
That gap is why "missed 26% of the fat" and "missed most of the droplets" are
both true at once, and it decides which number a report should carry.

## What the model finds now, by droplet size

| size | live (0.5, 150 px) | 0.5, 50 px | 0.3, 50 px | small-droplet rule t2=0.3 | t2=0.1 |
|---|---|---|---|---|---|
| under 7 µm | **1%** | 10% | 13% | 13% | 21% |
| 7-10 µm | 60% | 72% | 74% | 70% | 77% |
| 10-15 µm | 86% | 90% | 93% | 93% | 93% |
| 15-25 µm | 100% | 100% | 100% | 100% | 100% |
| over 25 µm | 100% | 100% | 100% | 100% | 100% |

Above 15 µm the model already finds everything, at every setting. Nothing here
is a fix for the under-7 µm band: the best any setting reaches is 21%, and
that is the model, not the filter. The droplets Dr. Wang circled measure 9-12 µm,
which is the band that does move.

## The cost of each lever (36 held-back fields)

| setting | missed fat | false fat | pooled Dice | field Dice |
|---|---|---|---|---|
| live: threshold 0.5, 150 px | 25.7% | 12.5% | .804 | .388 |
| threshold 0.5, 100 px | 23.3% | 13.5% | .813 | .428 |
| threshold 0.5, 50 px | 22.1% | 13.8% | .819 | .436 |
| threshold 0.4, 50 px | 20.9% | 14.6% | .821 | .439 |
| small-droplet rule, t2 = 0.3 | 20.3% | 14.3% | .826 | .397 |
| small-droplet rule, t2 = 0.1 | 16.8% | 16.5% | .833 | .402 |

Threshold alone is a poor lever. Taking it from 0.5 to 0.1 and keeping the
150 px floor buys 5 points of missed fat for 4.6 points of false fat, almost
one for one, and barely moves Dice (.804 to .811).

The minimum droplet size is the better lever. Going from 150 px to 50 px buys
3.6 points of missed fat for 1.3 of false fat, and raises both Dice measures.

## A setting picked on the work fields

Rule, applied to the 69 work fields: highest pooled Dice with false fat no more
than one point above the live setting. It picks **threshold 0.4, minimum 50 px**.
On the held-back fields that gives missed 20.9%, false fat 14.6%, pooled .821,
field Dice .439.

The protocol's gate (a) asks that false fat not exceed r8 seeds 0 and 1, which
were 13.3% and 14.8%. At 14.6% this passes, where the ensemble plus the
small-droplet rule failed it at 16.4%.

**Caveat, and it is not a small one.** The held-back grid was computed before
the work-field pick was made, so this is not the blind test the protocol
intends. It says the shape of the trade-off is real; it does not license
treating 14.6% as a clean held-back result. A setting chosen for shipping
should be fixed on the work fields first and the held-back fields read once.

## What it does to lean liver

The reserved R22-354 slides, 1,200 tiles over 8 slides, 4 chow and 4 NASH. This
batch is in no training set the deployed model saw, so it reads honestly.

| setting | worst chow slide | mean chow | lowest NASH slide | chow vs NASH |
|---|---|---|---|---|
| live: 0.5, 150 px | 0.197% | 0.118% | 12.3% | clean |
| 0.5, 100 px | 0.260% | 0.136% | 12.9% | clean |
| 0.5, 50 px | **0.330%** | 0.155% | 13.2% | clean |
| 0.4, 150 px | 0.232% | 0.130% | 12.6% | clean |
| 0.4, 50 px | 0.387% | 0.173% | 13.5% | clean |
| 0.3, 50 px | 0.464% | 0.197% | 13.9% | clean |
| 0.1, 150 px | 0.504% | 0.216% | 14.0% | clean |

Two things follow.

The diet comparison is never in danger. Chow sits near 0.2-0.5% and NASH never
below 12%, a gap of twenty-five fold, at every setting tried. Loosening the call
does not put a chow slide anywhere near a NASH one, which is what the
model-and-treatment study actually rests on.

But the ship gate does bite. The protocol's floor is a worst slide at or under
0.35% fat on tissue known to carry none. Read against chow here, **0.5 with a
50 px minimum passes at 0.330% and the work-field pick of 0.4 with 50 px fails
at 0.387%**. That reverses the recommendation above: the setting to put forward
is threshold unchanged at 0.5 with the minimum dropped to 50 px, which gives
missed 22.1%, false fat 13.8%, pooled .819 and field Dice .436, all of it
without touching the threshold.

This is a transfer, not the real gate: the floor was defined on the CCl4 cohort,
and chow is standing in for it. The CCl4 read is still running and should be
checked before anything is changed.

## The real gate: CCl4

5,500 tiles over 37 slides, graded by r8 seed 0 under the fold that held the
CCl4 batch out. The deployed model cannot be read here: CCl4 is in its training
batches, so its numbers on this cohort would mean nothing.

| setting | mean | worst slide | gate (0.35%) |
|---|---|---|---|
| live: 0.5, 150 px | 0.106% | 0.245% | pass |
| 0.5, 50 px | 0.114% | 0.257% | pass |
| 0.4, 150 px | 0.115% | 0.259% | pass |
| 0.4, 50 px | 0.125% | 0.276% | pass |
| 0.3, 50 px | 0.137% | 0.297% | pass |
| 0.1, 150 px | 0.174% | 0.355% | FAIL |

The real gate is looser than chow suggested. Everything passes except dropping
the threshold to 0.1, which fails by a hair. So the warning in the section above
was the stand-in being stricter than the thing it stood in for: 0.4 with a 50 px
minimum does not plainly breach the floor, it breaches the chow reading and
clears the CCl4 one.

Neither reading is clean on both axes. The CCl4 gate is the protocol's own, but
it is measured on a stand-in model; the chow figure is the deployed model, but
chow is a stand-in for the cohort the gate was written for. There is no way to
read the real gate on the real model, because the model was trained on the
cohort that defines it.

**What survives both.** Threshold 0.5 with the minimum at 50 px: CCl4 worst
0.257%, chow worst 0.330%, both inside the floor. It gives missed fat 22.1%,
false fat 13.8%, pooled .819, field Dice .436, and it leaves the threshold where
it is. That is the setting to put to Dr. Wang.

# An independent second opinion: Liver-Quant as an external baseline

Every steatosis number this project has produced comes from one detector, tuned
by us, against a negative control chosen by us. `LIMITATIONS.md` §1 is blunt
about the consequence: there is no reference segmentation, so "correct" has
never been tested — only "separates MASH from CCl4", which a great many wrong
detectors also do.

This document adds the cheapest available check on that. **Liver-Quant** is a
published, MIT-licensed, rule-based fat-globule detector that has never seen
these slides and was not written by anyone here. Running it unmodified on our
tiles turns a single assertion into a comparison.

- Code: <https://github.com/mfarzi/liverquant> (MIT), v0.0.4
- Paper: Farzi et al., *Liver-Quant: feature-based image analysis toolkit for
  automatic quantification of metabolic dysfunction-associated steatotic liver
  disease*, Computers in Biology and Medicine, 2025. Reports ρ = 0.92 against
  pathologist steatosis scores in its own cohort.
- It is **rule-based, not learned** — HSV colour segmentation plus
  morphological filters — so it brings no training-set bias of its own, and it
  cannot have been contaminated by our pseudo-labels.
- Its own worked example runs at `resolution=0.4942` µm/px. This cohort is
  0.4953. The detector is being used at the scale it was written for, with no
  resampling anywhere in the path.

## What is and is not being claimed

Liver-Quant is **independent, not ground truth**. It was validated on human
biopsies, not mouse liver, and it has its own failure modes — §4 shows a bad
one. A disagreement localises a place where two methods draw the boundary
differently. It does not, by itself, say which is right. The 40-tile
pathologist package at `outputs/annotation_set_v1/` is still the gate, and this
does not move it.

What the comparison *can* do is much narrower and still worth having: where two
independently written detectors agree, the pseudo-label is not an artefact of
one team's threshold choices.

## 1. How the two differ

Both start from the same biology — lipid dissolves out in processing, so a fat
droplet is a round white void — and then make four decisions differently.

| Question | `mashpath` (`configs/tuned.yaml`) | Liver-Quant (defaults) |
| --- | --- | --- |
| What counts as white | grey ≥ 210 | HSV S ≤ 25 **and** V ≥ 200 |
| Size band | area 40–2000 µm² | enclosing-circle ⌀ 5–100 µm (≈20–7850 µm²) |
| Roundness | circ ≥ 0.55, solidity ≥ 0.85, ecc ≤ 0.80 | roundness > 0.4, solidity > 0.85 |
| Splits touching droplets | **off** in `tuned.yaml` | always |
| Rejects vessel lumens | erythrocyte fraction, lumen fusion, flood test | not tested at all |

The roundness gates turn out to be nearly the same rule reached independently.
Liver-Quant's `elongation` is
`(mu20+mu02 − sqrt(4·mu11² + (mu20−mu02)²)) / (mu20+mu02 + …)`, which for an
ellipse of semi-axes a ≥ b reduces to **(b/a)²**. Their cut at 0.4 is therefore
eccentricity < 0.775, against our 0.80. Two separate tunings landed within 0.03
of each other on the shape question — a genuine, if small, external
corroboration of `max_eccentricity`.

The two substantive differences are **size band** and **vessels**. To keep
those separable, two presets are run:

- **`published`** — their defaults, untouched. The number to quote when asked
  what an independent tool says about these slides.
- **`adapted`** — the same detector with only the size band narrowed to match
  ours (⌀ 7.1–50.5 µm, the diameters of 40 µm² and 2000 µm² discs). Colour
  rule, shape rule and watershed all left exactly as published. This separates
  "their method disagrees with ours" from "their default size band disagrees
  with ours", which are very different findings.

## 2. Results

3 MASH slides and 3 CCl4 slides, 120 tiles sampled per slide, identical tissue
mask and MPP for both detectors. Slide-level figures are area-weighted totals,
not means of per-tile percentages. Full table: `outputs/baseline_compare/all_runs.csv`.

| Run | ours | Liver-Quant | pixel Dice | per-tile ρ |
| --- | --- | --- | --- | --- |
| **MASH**, `tuned.yaml` | 14.05% | 17.12% | 0.791 | 0.842 |
| **MASH**, `tuned.yaml` + `watershed.yaml` | **16.98%** | **17.12%** | **0.850** | **0.922** |
| **MASH**, `tuned.yaml`, their size band | 14.05% | 16.60% | 0.798 | 0.856 |
| **CCl4** (fat-free), `tuned.yaml` | 0.267% | 0.792% | — | — |
| **CCl4**, `tuned.yaml` + `watershed.yaml` | 0.405% | 0.792% | — | — |
| **CCl4**, `tuned.yaml`, their size band | 0.267% | 0.305% | — | — |

Whole-slide census on R25-264-1, every tissue tile, no sampling: the U-Net
reads **15.97%**, Liver-Quant reads **18.76%**.

## 3. The finding: we are under-calling fused droplets

As shipped, `tuned.yaml` reads **3.1 points low** against an independent
detector on MASH tissue, and the deficit is not spread evenly — it is
concentrated in exactly the tiles that matter most. This is the mechanism the
viewer's "missing parts" complaint was pointing at.

The cause is already documented in `configs/watershed.yaml` and has simply
never been turned on. In dense regions adjacent droplets threshold into one
white component; since `max_eccentricity` arrived, a fused pair is *elongated*,
so it is rejected outright and its whole area is lost. On one tile:

```
tile x14336 y2048, R25-264-1          ours     liverquant
  tuned.yaml (watershed off)          7.56%        13.16%     Dice 0.51
  + watershed on                     12.59%        13.16%     Dice 0.61
```

Rejection counts on that tile move from `low_circularity: 32, low_solidity: 11`
to `22 / 13` — the recovered area is precisely the components that were being
thrown away for being the wrong shape *because they were two droplets*.

Turning the watershed on moves the MASH mean from 14.05% to 16.98% against
Liver-Quant's 17.12%: **a 0.14-point gap between two independently written
detectors**, with per-tile ρ rising 0.842 → 0.922 and Dice 0.791 → 0.850.

`figures/Fig_liverquant_compare.png`, middle row, is this in one picture: large
obvious droplets left unpainted by column 2 and painted by column 3.

## 4. The cost, stated plainly

The watershed is not free, and `configs/watershed.yaml` itself names the test it
has to pass — *the CCl4 false-positive floor must not rise*. **It rises.**

| | MASH mean | CCl4 mean | separation |
| --- | --- | --- | --- |
| ours, `tuned.yaml` | 14.05% | 0.267% | 52.6 : 1 |
| ours, + watershed | 16.98% | 0.405% | 41.9 : 1 |
| Liver-Quant, published | 17.12% | 0.792% | 21.6 : 1 |
| Liver-Quant, their method, our size band | 16.60% | 0.305% | 54.4 : 1 |

Splitting touching white regions in fat-free tissue manufactures round objects
out of sinusoidal space: the CCl4 floor goes 0.267% → 0.405%, and worst-case
separation drops by a fifth. That is a real regression and it is the decision
to make, not a detail to wave through. The argument for accepting it is that
41.9 : 1 is still a wide margin and the alternative is a systematic 3-point
under-read on the primary measurement; the argument against is that the floor
is the one number tuned honestly against a known negative.

**Liver-Quant's own weakness is the mirror image.** At its published defaults it
reads 0.792% on tissue that contains no fat — three times our floor — and the
last row shows almost all of that is the size band, not the method: narrow it to
ours and its floor falls to 0.305% while it keeps 16.60% on MASH, the best
separation in the table. The mechanism is visible in
`figures/Fig_liverquant_compare.png`, bottom row: a large CCl4 vessel lumen,
round and white, that Liver-Quant paints entirely as fat (15.94% of the tile)
and that we correctly reject at 0.00%. It has no erythrocyte test, no lumen
fusion test and no flood test, and `max_diameter=100 µm` lets a whole vein
through. **Our vessel rejection is doing real work that the published baseline
does not do at all**, and that is the clearest thing this comparison says in our
favour.

## 5. What to do

1. **Do not silently flip the watershed on.** Run the full 9-batch survey with
   and without it and put the CCl4 floor and the R22-354 chow/NASH separation
   side by side — `docs/STEATOSIS_NINE_BATCHES.md` is the existing venue. The
   3-slide result here is a reason to run that, not a substitute for it.
2. **Consider Liver-Quant's size band.** The last row of §4 is the best
   separation measured anywhere in this table, and it is their method with our
   cutoffs. That is worth a sweep on its own account.
3. **For training, the obvious move is consensus.**
   `mashpath/features/steatosis/ensemble.py` already builds a consensus mask and
   a per-pixel confidence map from several plausible settings, precisely so a
   weakly supervised loss can down-weight contested pixels. Every member today
   is a different `FatConfig` — a different *parameter*, same method. Adding
   Liver-Quant as a member makes one vote come from a different *method*, which
   is a strictly stronger form of agreement. Pixels both methods call fat are
   the highest-confidence labels available without a pathologist; pixels only
   one calls fat are exactly the contested set the confidence map exists to
   describe. This needs a small API change — members are typed as `FatConfig`
   and the fast path is a per-label lookup keyed on `white_threshold`, neither
   of which fits an external detector — so it is a design decision, not a
   one-liner.

## 6. Reproducing

`liverquant` is an optional extra and is not in `requirements.txt`; the main
pipeline imports fine without it. Its declared dependencies match this venv's
versions exactly, so install it without touching anything else:

```bash
.venv/bin/pip install --no-deps liverquant cv2geojson geojson
```

(It also needs `scikit-learn`, which it does not declare and this venv already
has.)

```bash
# tile-level comparison, both presets, MASH and CCl4
.venv/bin/python -m mashpath.baselines.compare \
    --slide data/R25-264_MASH_HE/R25-264-1.svs \
    --config configs/tuned.yaml --preset published \
    --sample 120 --tag mash_published --out outputs/baseline_compare

# layer the watershed on to reproduce §3
.venv/bin/python -m mashpath.baselines.compare \
    --slide data/R25-264_MASH_HE/R25-264-1.svs \
    --config configs/tuned.yaml --config configs/watershed.yaml \
    --preset published --sample 120 --tag mash_ws --out outputs/baseline_compare

# whole-slide Liver-Quant pass -> viewer artifact (~200 s, CPU only, no GPU)
.venv/bin/python -m mashpath.baselines.precompute_liverquant \
    --slide data/R25-264_MASH_HE/R25-264-1.svs \
    --config configs/tuned.yaml --out outputs/viewer_liverquant

# two-overlay viewer: our U-Net and Liver-Quant on the same pixels
.venv/bin/python -m mashpath.baselines.export_compare_site \
    --model outputs/viewer/R25-264-1 \
    --baseline outputs/viewer_liverquant/R25-264-1 \
    --out share/viewer_compare

# the figure
.venv/bin/python -m mashpath.baselines.figure \
    --tile R25-264-30:22016,31744 --tile R25-264-1:19456,32256 \
    --tile R26-122-10_HE_79:9216,14336 \
    --out figures/Fig_liverquant_compare.png
```

The agreement figures in the viewer are exact rather than sampled: both
artifacts store masks on the same 512 px level-0 grid, so the intersection is a
per-tile bitwise AND over the union of the two tile sets.

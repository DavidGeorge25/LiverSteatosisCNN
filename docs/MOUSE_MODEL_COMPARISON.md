# Mouse models and treatment arms: what to measure and what is missing

Dr. Wang asked (19 December 2026) for two things on top of the figures already sent:

1. **Mouse models.** Measure steatosis in control, CCl<sub>4</sub>, TN-MASH and FAT-MASH
   livers and compare with the published values. Fiorella has the images.
2. **Treatments.** Control against GDF15, semaglutide, resmetirom and EVT0185.
   Suhrid has the images.

## Which paper is which

The two links name different papers from the ones the groups were listed under.

| Group he asked for | Paper it is actually in | Who |
|---|---|---|
| CCl<sub>4</sub>, TN-MASH, FAT-MASH, DIN-MASH, EVT0185 | Di Pastena et al., *Cell Metab* 2026;38(1):33–49.e10, [10.1016/j.cmet.2025.11.015](https://doi.org/10.1016/j.cmet.2025.11.015) (the link he sent) | Fiorella |
| Semaglutide, resmetirom, and the two together | Banskota et al., *J Clin Invest* 2026, [10.1172/JCI203357](https://doi.org/10.1172/JCI203357) (PMID 43153263, the link he sent) — **no EVT0185 arm** | Suhrid |
| GDF15 | Wang et al., *Cell Metab* 2026, [10.1016/j.cmet.2026.07.008](https://doi.org/10.1016/j.cmet.2026.07.008) | Dr. Wang's own paper |

So EVT0185 comes from Fiorella's paper, not Suhrid's, and the GDF15 slides belong to
a third study. Worth confirming with him before anyone goes looking for slides.

## What the papers publish for steatosis

Both papers score steatosis the same way: a pathologist blinded to the groups gives
each mouse a Kleiner steatosis grade of 0 to 3 on H&E, and it is added to ballooning
and inflammation to make the MASLD activity score. **Neither reports steatosis as an
area.** The percentages in those figures (PSR-positive area, measured in ImageJ with
the MRI_Fibrosis_Tool macro) are fibrosis, not fat.

So the comparison is our continuous steatosis area, as a % of tissue, against their
ordinal grade — the same comparison we already run against our own pathologist in
Figure 3, repeated on four independent cohorts that the model never saw. Agreement by
Spearman correlation and by grade boundaries; the grade is the reference, not a
gold standard. We cannot reproduce their numbers, because they did not publish a
number of the same kind.

The per-animal scores are already public, so nobody has to re-read a slide:

- *Cell Metab*: Data S1, "unprocessed source data", linked on the article page.
- *JCI*: the Supporting Data Values file, linked on the article page.

## The models, from the Cell Metab methods

| Model | Mice | Diet and housing | Treatment | n |
|---|---|---|---|---|
| DIN-MASH | male, Taconic | GAN diet (40% fat, 20% fructose, 2% cholesterol) from 6 weeks, 20 weeks, room temperature | vehicle or EVT0185 100 mg/kg daily by gavage, 5 weeks | 9 and 10 |
| Rapid HFCC + CDX | male C57BL/6J | 60% fat, 1.25% cholesterol, 0.5% cholic acid, cyclodextrin in the water, 1 week | vehicle or EVT0185, 2 weeks | not stated |
| TN-MASH | male C57BL/6J, DEN at 2 weeks | 40% fat, 20% fructose, 0.02% cholesterol from 10 weeks at 29 °C | vehicle or EVT0185 from 32 weeks, 4 weeks | 12 per group |
| Chronic TN-MASH | male C57BL/6J | same diet from 6 weeks at 26–29 °C, 72 weeks | vehicle or EVT0185, 4 weeks | 7 per group |
| FAT-MASH | male C57BL/6J, Mount Sinai | Western diet + sugar water + CCl<sub>4</sub> 0.2 µl/g weekly, 24 weeks | randomised at week 13, vehicle or EVT0185 for 11 weeks | 5 baseline, 10 and 10 |
| CCl<sub>4</sub> on chow | **female** C57BL/6J, 12 weeks old | chow | CCl<sub>4</sub> 0.25 µl/g three times a week for 3 weeks, with vehicle, bempedoic acid, EVT0185, semaglutide, or EVT0185 + semaglutide | 4 to 10 per group |

The FAT-MASH slides were scanned on an Aperio AT2 at Mount Sinai; ours are Aperio at
0.4953 µm per pixel. Scanner and stain differ between sites, which the app's stain
check will flag.

The CCl<sub>4</sub>-on-chow mice are reported as having no detectable steatosis
(Figure S2E). That is testable: it is a floor measurement, and it is the one place
where our number can be put directly against a published claim.

## What we already have

All 259 slides in `outputs/viewer_final` are measured. The label printed on each
slide was read off the scan, and it names the mouse (`figures/nature/prep_slide_key.py`):

| Accession | Staining batch | Slides | Mice | Sections per mouse | What the label says | Steatosis area, median (range) |
|---|---|---|---|---|---|---|
| R22-063 | 2025-09-24HE | 25 | 25 | 1 | `GDF15 KO-10` | 9.9% (1.9 to 16.4) |
| R22-354 | 2025-03-28_Celina 656D H&E | 8 | 8 | 1 | `WT-NASH1`, `ACLY656 / CHOW1` | 6.1% (0.06 to 14.8) |
| R25-079 | 2025-03-07_Jaya HE | 29 | 17 | 1 to 2 | `LIV 9B` | 2.9% (0.08 to 11.3) |
| R25-151 | 2025-04-29HE | 43 | 11 | 3 to 4 | `LIV S9-4` | 0.9% (0.02 to 22.5) |
| R25-223 | 2025-07-09_Evelyn_HE | 23 | 23 | 1 | `S10-6m-9` | 0.12% (0.04 to 1.3) |
| R25-264 | 2025-08-25HE | 40 | 10 | 2 to 5 | `4-3` | 9.8% (0.24 to 23.8) |
| R25-345 | 2025-11-14HE | 24 | 6 | 4 | `LIV3-1` | 10.1% (0.39 to 19.2) |
| R26-041 | P273-2026-02-13_Christina HE | 30 | 30 | 1 | `M14` | 10.9% (0.16 to 17.2) |
| R26-122 | 2026-04-20_CCl4_HE | 37 | 37 | 1 | `79` | 0.11% (0.04 to 0.41) |

Two things fall out of that.

**R22-063 is the GDF15 study.** Every one of its 25 labels reads `GDF15 KO-n`, so
one of the four treatment comparisons is already on our disks. The labels name only
knockout animals, so the wild-type controls are either in another accession or were
never sent; that is the first thing to ask.

**R26-122 looks like the CCl<sub>4</sub>-on-chow study**: 37 mice, one slide each,
every one between 0.04% and 0.41% steatosis area, which is what "no detectable
steatosis" should look like when it is measured. If it is that study, its arms
(vehicle, bempedoic acid, EVT0185, semaglutide, EVT0185 + semaglutide) are here too
and need only a group key.

**Slides are not mice.** R25-264 is 10 mice cut 2 to 5 times, R25-345 is 6 mice cut
4 times, R25-151 is 11 mice. Figure 4b counts slides, which is right for showing how
the measurement behaves but wrong for a test between groups: sections of one mouse
are averaged first, and the n drops a long way. The MASH group in Figure 4b is 40
slides from 10 mice.

So the first question is not "can we have the images" but **"which group is each
slide we already have"**, asked against the mouse numbers the labels already carry.

`reports/cohort_key_request/slides_to_label.csv` is one row per slide, with the label
text and our measured steatosis area, and empty `study`, `group` and `animal_id`
columns to fill in. `figures/nature/make_fig4_treatment.py` draws control against
treatment for each study straight from `figures/nature/group_key.csv`, which takes
the same four columns, so a filled sheet is a figure the same day.

## What is still needed, per cohort

1. The slide-to-group key, by the number printed on the label.
2. For cohorts we do not have: the slides themselves. They go on Fir, not the laptop
   — 262 slides already take about 75 GB and the laptop has 12 GB free.
3. Sex, diet, weeks on diet and weeks of treatment, to label the figure correctly.
   The CCl<sub>4</sub>-on-chow mice are female and the MASH models male; that cannot
   be guessed from a slide.
4. Which liver lobe, and whether one section per mouse or more. A test needs one
   value per mouse, so several slides from one animal are averaged first.
5. The per-animal published scores, if the source-data files do not cover the cohort.

## How the comparison will be reported

- One panel per study: steatosis area per slide, control against each treatment,
  with the Mann-Whitney test used in those papers and a bootstrap interval for the
  difference in medians. Slides are never compared between studies or batches.
- Our area against the published grade for every mouse we have both for: Spearman
  correlation, and the spread of area within each grade.
- The CCl<sub>4</sub> cohort reported as a floor, not as a group to rank: at 0.1% the
  measurement is at the limit of what the method can resolve.
- Every figure says which model made the number and that the slides were never in
  its training set — except where they were, which has to be stated per cohort.

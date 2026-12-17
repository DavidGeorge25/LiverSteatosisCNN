# Brief: steatosis figures for the AI-MASH manuscript, at Nature standard

The PI's layout (Figs 1-6) is a joint paper on AI quantification of MASH histology in mouse liver
(steatosis, inflammation, ballooning, fibrosis). We fill in steatosis. An earlier version
(`figures/paper/make_ai_mash_panels.py`, images in `figures/paper/out/ai_mash_fig*.png` and `fig1_overview.png`)
was rejected as unprofessional. Do not restyle it: rethink which evidence belongs, then draw it properly.
Audience: an editor and three reviewers at a top journal. Deadline Friday 18 Dec 2026.

## What was wrong before
Chart titles that instruct ("higher is better"); bars that each carry one number; explanations printed inside plots;
huge gaps and unaligned panels; one hue per panel; placeholder text; a headline figure that never showed the model's
own segmentation next to the pathologist's; single summary numbers with no uncertainty or individual data.

## Standard
- Each figure makes ONE claim, with panels in the order of the argument. Cut any panel that doesn't serve it.
- Real tissue leads. Large, sharp, full-resolution crops (interpolation none/lanczos, never upscaled blur), same field
  across columns, thin outlines (0.5-0.8 pt) or the HIT/MISS/WRONG map, so a pathologist can judge it by eye.
- Show the data: every field, slide or mouse as a point, with a 95% CI (bootstrap over slides, 10,000 resamples) or the
  median. Never a bar holding a single number. State n, unit, centre, interval and test in the legend, not in the plot.
- `figures/nature/nstyle.py` is the only source of sizes, fonts and colours. 183 mm wide, at most 170 mm tall, 5-7 pt Arial.
  Place every axes with `axes_mm` on a shared grid: panels align on common left/top edges, gutters of 4-7 mm,
  no dead space. Colour = role, as defined there. No colour-only coding, no coloured sentences, no gridlines, no boxes around plots.
- On-figure words: axis labels with units, short column/row heads, group names with n. Nothing else. Sentence case.
- No jargon anywhere: not teacher/student, r8, v4, corr, floorcal, fold names, accession numbers, "her". Use: pseudo-labels,
  U-Net, round 1, round 2, pathologist, Liver-Quant, held-out fields. Gene/strain/chemistry typography correct (CCl4 with subscript).
- Scale bars on images. White or black, whichever reads.

## Facts and honesty (a wrong claim is worse than an ugly plot)
- `outputs/fig_nature/fields36.csv`: per-field pixel counts on the 36 held-out pathologist fields (one field per slide, 36 slides):
  tissue, pathologist, `<method>_fat`, `<method>_inter`; methods teacher (= pseudo-labels), lq, and U-Net stages v4 (pseudo-label
  trained), corr (round 1), r8 (round 2), each `_run1/_run2` (two training runs). `unet_*` is r8 run 1, whose masks are in
  `outputs/fig_nature/unet36/<id>.png`; also `teacher36/`, `lq36/`. H&E, pathologist mask and tissue:
  `outputs/hitl/reference/r2_path/{images,labels,tissue}/<id>.png` (512 px, 0.4953 um/px).
  Dice 2I/(F+R), missed 1-I/R, wrong 1-I/F. Pooled over the 36 fields: pseudo-labels .71/37%/19%, U-Net .73/36%/15%,
  round 1 .79/26%/14%, round 2 .79/27%/14% (means of two runs), Liver-Quant .66/38%/30%. Mean PER-FIELD Dice is only about .39
  (11 fields have no fat; few are fatty): never hide that, say "pooled" where it is pooled, and give per-field in the legend.
- ONE pathologist, no second reader. n is small (7 fields at >=5% fat). Round 2 did not improve on round 1. Don't oversell.
- Each held-out field was predicted by a U-Net that never saw its staining batch. Round 1 = 46 corrected fields, round 2 = 23.
- `outputs/fig_nature/ccl4_slides.csv` (being written now, about 20 min from 18:05; log in ccl4.log): % fat called per CCl4 slide
  (37) on identical tiles for pseudolabel, liverquant and each U-Net stage (CCl4 batch held out). CCl4 is a fibrosis model
  expected to have essentially no steatosis, but the pathologist did mark a little fat on two CCl4 fields (2.4%, 1.5%):
  write "fat called on CCl4 liver", not "any fat is false".
- `outputs/viewer_final/<slide>/{meta.json,tiles.csv,mask/}`: whole-slide fat for 259 slides by the final U-Net, which was trained on
  all batches EXCEPT R22-354 (4 chow, 4 NASH-diet mice, unseen). Drop tiles flagged in `outputs/hitl/nonliver/wholeslide`.
  `make_ai_mash_panels.py` has the loading code. `outputs/lq_compare_fir/summary_*.csv`: pseudo-labels vs Liver-Quant, 85 slides.
- AI-assisted (model-reviewed) label work is never called pathologist annotation or ground truth.
- If a file doesn't support a number, leave the number out. Invent nothing; no mock data, no AI-drawn histology.

## Process
1. Read nstyle.py, skim the old figure's code for data loading. Write `figures/nature/make_figN.py` (one script, runs with
   `.venv/bin/python`), output `figN` through `nstyle.save`. Own only your files; don't edit nstyle.py, prep_*.py, this brief or old figures.
2. LOOK at the PNG (Read it, plus zoomed crops of every panel) and fix overlaps, clipped text, misalignment, weak crops,
   empty space. At least three rounds. Ask: would this pass next to a figure in Nature Medicine? If not, redo the layout.
3. `figures/nature/legends/figN.md`: first line a bold title stating the finding plainly, then the legend by panel (**a**, ...) in short,
   plain sentences a student would write. No em dashes, no arrows, no hype. Include n, statistics and definitions.
4. Write the plotted numbers to `outputs/fig_nature/source_figN_<panel>.csv`.
5. Laptop is in use: prefix heavier commands with `nice -n 15`, no model training, no bulk prediction, no network. Don't commit. Don't spawn agents.
Report back: what each panel shows and why, the key numbers you computed, anything in the data that contradicts the brief, weak spots left.

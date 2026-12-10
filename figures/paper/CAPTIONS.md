# Figure legends: steatosis paper, draft of 2026-12-09

Fourteen figures (11 main, 3 supplementary), redrawn from the project's source data in one style. Each PNG has a matching PDF with live text, sized for print: 183 mm wide (double column), 6.5 to 7 pt type. Do not rescale them in the layout program.

Every Dice against a reference in Figs. 6, 7 and S3 is against a **model-reviewed consensus** (two Claude vision reads), **not ground truth**; those panels are the rehearsal. Fig. 10 is graded against the pathologist herself. Every other number needs no annotation: the CCl4 negative control, the R22-354 chow vs NASH diet contrast, and agreement with the teacher. Fat fractions are uncalibrated, so read them ordinally. Scope is macrovesicular fat only.

Each legend ends with its source files and the script that draws it (`figures/paper/make_<name>.py`). Remove those lines before submission.


---
**Figure 1. Annotation-free steatosis quantification with an expert-in-the-loop refinement step.**
(1) Training without manual annotation. Whole-slide H&E images (259 slides from nine staining runs; 20× objective, 0.4953 µm/px) are reduced to tissue (Otsu threshold on HSV saturation) and cut into 512 × 512 px level-0 tiles. A rule-based teacher segments white regions and keeps components that pass area, circularity, solidity and eccentricity filters expressed in physical units (µm²); the exported pseudo-label is the consensus of a 9-member parameter ensemble, whose vote fraction is kept as a per-pixel confidence. A U-Net student is trained on these labels in eight leave-one-batch-out folds and run over every tissue tile of a slide at native resolution, giving a continuous fat-area fraction and a spatial map (right; per-tile fat fraction, R25-264-1, scored by the fold that held its staining run out). Images: whole slide and tile grid at 1/32 scale; teacher label on a 254 µm field; student mask on a ~1 mm window of the same slide. (2) Expert in the loop. Fields are selected where the student is uncertain or disagrees with the teacher and are corrected in a browser app (object re-classification, painted additions, field-level calls). A corrector model learns which teacher calls the reviewer overturns and propagates them to all unreviewed tiles; the relabelled set retrains the students. (3) Checks that need no dense annotation: a fat-free negative control (CCl₄ fibrosis model, 37 slides), a held-out diet cohort (R22-354, 4 chow vs 4 NASH-diet mice, never trained on and from a staining run absent from training), and held-back reference fields graded by the pathologist and excluded from training in every fold and round.

---
**Figure 2. Rule-based pseudo-labels of macrovesicular fat, made with no manual annotation, and the ensemble agreement that weights them.**

Three 512 × 512 px fields at level 0 (0.4953 µm/px, 20× objective; 254 µm across; scale bar 50 µm). Columns: severe and moderate MASH-model liver (R25-264-32 and R25-264-10) and a fat-free CCl₄-model control (R26-122-23). Pixels are the shipped first-generation label set (`outputs/dataset_v1`), not a re-run.

**(A)** H&E.

**(B)** The pseudo-label (green): the pixels that at least 5 of 9 members of a parameter ensemble call fat. Each member runs the same classical pipeline (tissue detection, white-region segmentation, connected components filtered on area in µm², circularity, solidity and eccentricity) at a different white threshold (200/210/220), size floor (20/40/60 µm²) and eccentricity ceiling (0.75–0.85). This is the label a network is later trained on, not the output of a trained model. Fat area as a percentage of the tile and the droplet count are given under each field: 27.8% and 46 droplets, 7.8% and 34, and 0.0% and 0 on the control, despite its pale, rarefied cytoplasm.

**(C)** Ensemble votes per pixel (1–9 of 9 members). Unanimous pixels (dark) cover droplet interiors. Pixels with few votes sit at droplet rims and on small or irregular white regions, which are the contested pixels the confidence-weighted training loss down-weights.

**(D)** What happens to every white region in the moderate tile, from re-running the detector's own component classifier on it (`configs/tuned.yaml`). Of 86 white components, 35 are accepted as macrovesicular droplets and 47 fall below the 40 µm² size floor, which excludes microvesicular-sized clearing by design. Four are rejected on shape: the portal vessel lumen (8,268 µm², eccentricity 0.97) and three ragged fragments of 41–53 µm². None of the rejected components larger than 150 µm² is round.

Labels cover macrovesicular droplets only. The panels show that labels can be generated and that the known confounders (vessel lumen, pale cytoplasm) are rejected. They are not a measure of pixel accuracy, for which no reference segmentation exists.

*Sources: `figures/panels/*.png` (exported by `figures/make_figures.py` from `outputs/dataset_v1`; vote counts recovered exactly from the stored viridis(k/9) confidence maps); `outputs/dataset_v1/manifest.csv` (fat fraction); `figures/README.md` (droplet counts); detector re-run for D. Script: `figures/paper/make_fig2_pseudolabels.py`.*

---
**Figure 3. The rule-based teacher separates steatotic from fat-free liver across nine staining runs, a held-out diet contrast and a 360-setting parameter sweep, without any manual annotation.**

**(A)** Macrovesicular fat fraction per slide for 259 slides from nine staining runs (2025-03-07 to 2026-04-20), each estimated from 60 random tissue tiles with the tuned parameters (`configs/tuned.yaml`) unchanged. The parameters were tuned on two of these runs (R25-264, MASH; R26-122, CCl₄) and had never been applied to the other seven. Each dot is one slide (vertical jitter only); the black tick is the run median; rows are ordered by median. The CCl₄ cohort (orange; n = 37) is a fibrosis model with no steatosis and serves as a known negative: mean 0.17%, worst slide 0.34%. No run collapses to zero or saturates, and six of the nine contain both a slide below 1% and one above 5%, so severity varies within staining runs as well as between them. The 2025-07-09 run reads about 1% largely because lung tissue sits beside the liver on its sections (see the non-liver supplementary figure). Grey rule, 0.5%: below this a slide-level call is treated as indistinguishable from zero.

**(B)** R22-354, the only slides in the collection whose names record diet, all cut and stained in one run (2025-03-28) that was never used for tuning. Chow-fed mice (blue) read 0.07–0.20% and NASH-diet mice (orange) 7.58–10.46%: complete separation (AUC 1.000; two-sided Mann–Whitney p = 0.029, the smallest p a 4-vs-4 design allows; Cohen's d = 10.5, pooled SD). Genotype is balanced, two wild-type and two ACLY656 mice per diet. Grey band, the range of the CCl₄ negative control (0.04–0.34%); chow liver falls inside it.

**(C)** Parameter sensitivity. Each dot is one of 360 parameter settings (white threshold 200/210/220 × minimum circularity 0.55/0.60/0.65 × minimum solidity 0.85/0.90 × minimum area 20/40/60/80 µm² × maximum eccentricity 0.70/0.75/0.80/0.85/1.0), plotted as the fat fraction of its worst CCl₄ slide against that of its weakest MASH slide (14 R25-264 MASH vs 37 CCl₄ slides, 60-tile survey). All 360 settings lie above the identity line, i.e. every setting separates the two cohorts completely (slide-level AUC 1.000); the smallest worst-case margin is 2.2-fold. Across settings the weakest MASH slide moves from 1.67% to 5.16% and the MASH cohort mean from 6.82% to 10.91%, while the rank order of the 14 MASH slides is preserved (Spearman ρ ≥ 0.91 over all 64,620 pairs of settings; mean 0.97). Orange ring, the shipped setting (weakest MASH 3.69%, worst CCl₄ 0.34%).

Absolute fat fractions are uncalibrated (no reference segmentation exists); the supported reading is ordinal, between slides measured with identical parameters. Scope is macrovesicular fat only. Log axes throughout.

*Sources: `outputs/survey_9batches.csv` (A, B); `outputs/sweep_ecc_14v37_per_slide.csv` (C). Script: `figures/paper/make_fig3_validation.py`.*

---
**Figure 4. U-Nets trained only on pseudo-labels transfer to staining runs they never saw, keep the fat-free floor, and reproduce the held-out diet contrast.**

Students are U-Nets trained on the v4 teacher labels (v2 ensemble + vessel guard + size cap + watershed splitting; Supplementary Fig. S2) by leave-one-batch-out cross-validation: 37,650 tiles (512 px, 0.4953 µm/px) from 251 slides in eight staining runs, each fold holding out one entire run; the eight R22-354 diet-validation slides are excluded from every fold. Recipe: depth-4 U-Net, 32 base filters, 256-px crops, batch 16, 15 epochs, binary cross-entropy + soft-Dice loss, strong colour/stain augmentation, no stain normalisation; a 12% development split of the training slides chose the checkpoint. Slide fat is the mean predicted fat fraction over that slide's 150 exported tiles.

**(A)** Agreement with the teacher on the held-out run: mean per-tile Dice between student mask and teacher pseudo-label (a tile where both masks are empty scores 1). Range 0.63–0.91, mean 0.82 (dashed line). This is agreement with a programmatic label, not accuracy. The two lowest folds are the CCl₄ negative control (0.63; 64% of its tiles carry an empty teacher label, where Dice is unstable by construction) and the 2025-07-09 run (0.65), whose sections carry lung beside the liver.

**(B)** Chow vs NASH effect size on the R22-354 mice (4 vs 4), scored by each fold's student; rows as in A. Cohen's d 10.4–12.4 (mean 11.1) against 11.0 for the teacher's labels on the same tiles (grey line). Slide-level AUC is 1.000 in all eight folds.

**(C)** The CCl₄ fold: fat per slide for the 37 fat-free CCl₄ slides, teacher (x) against the student that never saw this staining run (y); dashed line, identity. Student mean 0.148% vs teacher 0.165%; worst slide 0.330% vs 0.352%; the student reads lower on 26 of 37 slides. Both stay below the 0.5% level treated as zero.

**(D)** R22-354 per mouse (unseen staining run and unseen diet in every fold). Open diamond, teacher; dots, the eight fold students. Fold-mean student fat is 0.06–0.12% for chow (teacher 0.07–0.15%) and 10.3–14.0% for NASH diet (teacher 9.8–13.3%); across all 64 fold-by-mouse readings the highest chow value is 0.14% and the lowest NASH value 10.1%. Log axis.

Fat fractions are uncalibrated and macrovesicular only; the claims supported here are transfer without loss of the teacher's separation and specificity, not pixel accuracy.

*Sources: `outputs/unet/compare/folds.csv`; `outputs/unet/fir_lobo_v4_certainty/<fold>/predictions_{heldout,reserved}.csv`. Script: `figures/paper/make_fig4_students.py`.*

---
**Figure 5. Whole-slide measurement: the U-Net reads every tissue tile, so the slide value is a census rather than a sample.**

The model is the U-Net student from the leave-one-batch-out set that held out the 2025-08-25 staining run (trained on 186 slides from the other seven runs). All three slides are outside its training data: R22-354 is the reserved diet-validation run, never trained on by any fold, and R25-264-1 belongs to the held-out 2025-08-25 run. Inference runs once at native resolution (0.4953 µm/px) on every 512 px tissue tile, and the mask is thresholded at a sigmoid of 0.5. Display views downsample the mask, never the input.

**(A)** Slide overviews at 32× downsampling, all drawn at the same scale (scale bar 2 mm). The black square marks the field shown in C. Scanner background is whitened for display.

**(B)** Fat called by the model in each 512 px tile (254 µm), as a percentage of the tile's tissue, on a square-root colour scale. Slide census, i.e. total fat pixels over total tissue pixels: chow 0.07% (843 tissue tiles), NASH diet 12.04% (1,485 tiles), R25-264-1 15.97% (2,487 tiles). In the NASH-diet and MASH slides, fat is spread across the whole section with tile-to-tile variation and no large fat-free regions. The chow liver is essentially empty: 90% of its tiles read below 0.13%.

**(C)** One field per slide, chosen by rule as the full-tissue tile (≥ 97% tissue) whose fat fraction is closest to the slide's census value. Fields are 254 µm across, drawn from the 2× pyramid level (about 1 µm/px) with the model's native-resolution mask outlined (green). The fat percentage over each field is shown above it. Scale bar 50 µm.

**(D)** What a random sample of tissue tiles would have reported instead of the census: the 95% range of the sample estimate minus the census over 4,000 draws without replacement, for each sample size. At 60 tiles, the size of our cohort survey, a slide's value is uncertain by about ±1.3 percentage points on the two fatty slides. At 150 tiles, the per-slide training export, it is about ±0.8 pp. The chow slide stays within ±0.07 pp at every size because it carries almost no fat. Sampling error of this size is invisible in a two-decimal number, and the census removes it.

A census makes the slide value precise, not correct: there is still no reference segmentation (`meta.json`: `validated_against_reference: false`). Fat fractions are macrovesicular only and uncalibrated in absolute terms.

*Sources: `outputs/viewer/<slide>/{meta.json,tiles.csv,mask/l0}` (written by `mashpath.viewer.precompute`, checkpoint `outputs/unet/lobo_fir/2025-08-25HE/best.keras`); slide pyramids `share/viewer_site/<slide>/slide_files`. Script: `figures/paper/make_fig5_wholeslide.py`.*

---
**Figure 6. An expert-in-the-loop correction loop that turns object-level reviews into new training labels for every tile.**

**(A)** The review app. One 512 × 512 px field (254 µm, native 0.4953 µm/px) is shown with the teacher's (v4) candidate outlines; the reviewer reclassifies any outline with a keystroke (fat droplet, vessel/sinusoid, clearing/ballooning, artifact, not liver, microvesicular, unsure), lassoes fat that no outline covers, and records field-level calls (microvesicular none/focal/diffuse, large- and small-droplet macrovesicular present, image quality) and a confidence. Slide, batch and selection score are never shown. Each field produces one append-only record in a fixed correction schema (`mashpath.hitl.schema`), so a pathologist and a stand-in reviewer write identical records.

**(B)** What reviewers changed, on the 400 held-back REFERENCE tiles of the rehearsal round (50 per staining batch, 63 slides), each read independently by two Claude vision reviewers (A and B; 33,755 candidate objects; object-level fat/not-fat agreement κ = 0.92, mean tile pixel Dice 0.92). Bars count the 1,309 objects that both readers flipped the same way against the teacher: 833 the teacher had excluded and both called fat (blue), 476 the teacher had counted and both rejected (orange); 15 objects in minor classes are not shown. The lighter part of each bar is the share touching the tile edge: 232 of the 286 elongated rejections are droplets clipped by the tile border. All 258 "not liver" flips are lung on the 2025-07-09 batch (Supplementary Fig. S1).

**(C)** The corrector propagates the reviews to tiles no reviewer saw. A gradient-boosted classifier over 94 object features (shape, rim, ring, context and stain-relative measures; no batch identity), fitted on 68,841 object decisions from 1,600 single-read tiles, predicts each candidate's reviewed class (out-of-fold accuracy 0.948 vs 0.899 for the teacher's own call; precision of its flips 0.79), and relabels all candidates on the 37,650-tile training set (dataset v5). Three unreviewed tiles, each H&E beside the corrected label: green, teacher label kept; blue, added; orange outline, removed. Left to right: missed and edge-clipped droplets added (2025-08-25 batch, tile fat 16.2% → 28.3%); lung alveoli removed (2025-07-09, 21.1% → 0.0%); non-droplet spaces in a portal tract removed (2026-02-13, 3.2% → 0.0%). Scale bar, 50 µm.

All reviews in (B) and (C) are model-reviewed (Claude vision agents following the written reviewer protocol), not pathologist annotation and not ground truth; this is the rehearsal of the loop the pathologist round now runs through the same app and schema. About one in five corrector flips is one the reviewers would not have made.

*Short version:* The review app (A), what two model reviewers changed against the rule-based teacher on 400 held-back tiles (B), and the corrector applying those decisions to unreviewed tiles (C). Model-reviewed, not ground truth.

Sources: `reports/lab_meeting_2026-11-02/shots/app_main.png`; `outputs/hitl/corrector/taxonomy_reference.csv`, `refeval.md`; `docs/STEATOSIS_CORRECTOR.md` §3, §6; `outputs/dataset_v4_local`, `outputs/dataset_v5_corrected`. Script: `figures/paper/make_fig6_review_loop.py`.

---
**Figure 7. A full rehearsal of the loop with model reviewers: corrected labels move much closer to the reviewers than the students trained on them do.**

All scores are against the consensus of two independent Claude vision reads on the 400 held-back REFERENCE tiles (50 per staining batch; never trained on in any fold), i.e. a **model-reviewed consensus, not ground truth**. Every student tile is predicted by the leave-one-batch-out fold that held its batch out, so each score is out of tile and out of staining batch. Students: U-Net trained on the pseudo-labels with the legacy loss recipe (256 px crops, 11 epochs), eight leave-one-batch-out folds.

**(A)** Mean tile Dice by tile type for the teacher's labels (v4), the corrected labels written by the corrector (v5; Fig. 6C), and students trained on each (seed 0). Fat-bearing, ≥ 500 consensus fat pixels and not lung (n = 221); fat-free, empty consensus and not lung (n = 122); lung, tiles flagged non-liver (n = 26); the 31 tiles with 1–499 consensus pixels count only in "All tiles". The corrected labels gain 0.14 overall (0.73 → 0.87), almost entirely on fat-free (0.46 → 0.88) and lung tiles (0.20 → 0.65). The students sit 0.02–0.04 below the labels on fat-bearing tiles but do not learn the removals: the v5 student scores 0.52 on fat-free and 0.27 on lung tiles, against 0.88 and 0.65 for the labels it was trained on.

**(B)** The largest single gain is a measurement convention, not training: discarding predicted components below a minimum area. The threshold was chosen on 1,516 separately reviewed selection tiles (188 slides, slide-disjoint from the reference; one model read each), as the argmax of mean tile Dice; it is 150 px (36.8 µm²) for both students, matching the teacher's own 40 µm² macrovesicular floor. Applied once to the reference, it lifts the v5 student from 0.724 to 0.782 (Δ +0.059 [+0.031, +0.092]; v4 0.695 → 0.742) with no cost on fat-bearing tiles, by clearing specks from fat-free tiles (Supplementary Fig. S3).

**(C)** Paired change in Dice relative to the v4 student (seed 0, mean 0.695), by tile, with 95% confidence intervals from a slide-level bootstrap (2,000 resamples); right, tiles improved / worsened. Retraining on the corrected labels gives +0.029, +0.013 and −0.004 for three seeds; pooling the three v5 seeds against two v4 seeds gives **+0.014 [−0.011, +0.038]**, within the spread of a second v4 seed (−0.002 [−0.024, +0.021]). Fine-tuning the v4 student on the reviewed tiles alone gives −0.003 [−0.026, +0.017].

This figure is the dry run that the pathologist round replaces: the same endpoints (pre-registered in `docs/PATHOLOGIST_LOOP_PROTOCOL.md`) will be computed against her corrections, with her repeat-read agreement as the ceiling.

*Short version:* One model-reviewed round makes the labels much closer to the reviewers (A) but moves the retrained student only +0.01 to +0.03, within seed noise (C); a 150 px minimum-component filter, chosen on separate tiles, adds +0.06 (B). Model-reviewed consensus, not ground truth.

Sources: `outputs/hitl/student_errors/labels_vs_students.csv`; `outputs/hitl/student_eval/student_tiles_r6i.csv` (seeds 0–2) and `student_tiles_s1.csv` (fine-tune), deltas from `mashpath.hitl.student_eval.compare` (seed 0); `outputs/hitl/minarea/sweep_refine_summary.csv`, `reference_minarea150_summary.csv`; `docs/STEATOSIS_TRAINING.md` §8b–8g. Script: `figures/paper/make_fig7_rehearsal.py`.

---
**Figure 8. Large-droplet and small-droplet macrosteatosis are both panlobular in these mice, and about three quarters of macro fat area is large-droplet.**

Each macrovesicular droplet the rule-based detector accepts is assigned a subtype by its equivalent diameter. Large-droplet (Ld-MaS) means ≥ 12 µm across, half of a 23.5 µm mouse hepatocyte. This cut agrees with the onset of nuclear displacement measured on this cohort, 11.8 µm (95% CI 8.8–13.5). Small-droplet (Sd-MaS) means 7.1–12 µm. Droplets under 7 µm (40 µm²) are not counted, and microvesicular steatosis is not measured. Survey: 150 seeded tissue tiles per slide, detector `tuned + vessel + zonation`. Analysis set: slides with ≥ 1% macro fat and a zone map, excluding the 2025-07-09 run (lung tissue beside the liver). That leaves 151 slides in 7 staining runs.

**(A)** Native-resolution fields (128 µm across; scale bar 20 µm), H&E above and detected macro droplets below (blue Ld-MaS, orange Sd-MaS). Left: Ld-dominant MASH liver (R25-264-14). Centre: an Sd-rich field (R26-041-22), with many discrete vacuoles under half a cell and nuclei in place. Right: fat-free CCl₄ liver with glycogen-type perinuclear clearing, where the detector finds nothing.

**(B)** Fat density in ten bins along the porto-central axis (0 = portal vessel wall, 9 = central vein wall), relative to each slide's own mean. Lines show the median over 151 slides; bands show the interquartile range. Top: the real zone map. Bottom: the same map rotated 180° against the tissue, a null that keeps the tissue and the fat but breaks their relation to the vessels. Across the lobule core (bins 2–7) both subtypes are flat to within about ±10% and lie close to the null. The drop in the wall bins (0, 1, 8, 9) is expected from droplet geometry and from the detector's lumen rules, so it is not interpreted.

**(C)** Ld-MaS share of macro fat area per slide, by staining run (bar, run median; grey line, median over all 151 slides, 77%; 10th–90th percentile 63–86%). Run medians lie between 74% and 84%.

**(D)** Core ratio per slide (mean density in central-core bins 5–7 over portal-core bins 2–4; log scale; bars, run medians). Cohort medians: Ld 0.97 (IQR 0.86–1.06; Wilcoxon p = 0.002 vs 1) and Sd 1.02 (0.95–1.09; p = 0.10); on the rotated null map 1.00 and 1.02. Ld sits about 7% lower than Sd in the central core relative to the portal core (median log ratio −0.07, p = 7 × 10⁻⁵; null +0.01, p = 0.58). This tilt is opposite to the classic "Ld pericentral, Sd periportal" pattern. It is not readable on a single slide: split halves of each slide's tiles agree at r = 0.03. The 2025-03-28 run contributes only its four NASH-diet slides, because chow slides fall below the 1% inclusion threshold.

The conclusions are unchanged at every Ld/Sd cut from 8 to 20 µm. The Ld share itself depends on the cut (96% at 8 µm, 38% at 20 µm), so it is a descriptive number tied to the 12 µm definition. Measurements are from the rule-based detector, not from pathologist-labelled droplets.

*Sources: `outputs/subtypes/subtype_9batches_base.{csv,npz}`, `per_slide_base.csv`, `tables_base.json` (from `outputs/subtypes/analyze.py`); example tiles `outputs/dataset_v4_local/images`, re-detected. Details: `docs/STEATOSIS_SUBTYPES.md` §3–4. Script: `figures/paper/make_fig8_subtypes_zonation.py`.*

---
**Figure 9. Comparison with an independent, published fat detector (Liver-Quant) on 85 slides: the same ranking of fatty liver, and a lower false-fat floor on fat-free liver.**

Liver-Quant (Farzi et al., *Comput. Biol. Med.* 2025; v0.0.4, MIT) is a rule-based HSV detector written by another group and never tuned on these slides. It is run unmodified at its published defaults on the same pixels and the same tissue mask as our detector. Liver-Quant is independent, but it is not ground truth: it was validated on human biopsies, and agreement between two rule-based methods does not establish accuracy. "Ours" in A is our rule-based detector with and without the watershed split; in B–D it is the current teacher.

**(A)** Three 512 px level-0 fields (254 µm; scale bar 50 µm). Columns: H&E; ours with `configs/tuned.yaml`; ours with the watershed split of touching droplets added (`configs/watershed.yaml`); Liver-Quant; and pixel agreement between the last two (blue, ours only; orange, Liver-Quant only; green, both). Fat percentages of tissue and the pixel Dice are given in each panel.
- Top row: a MASH field with a vessel full of erythrocytes. Liver-Quant paints much of the lumen as fat (13.3%). The watershed alone also admits a lumen fragment (6.1%). With the vessel rules of our current teacher it reads 2.45% (not shown).
- Middle row: touching droplets, chosen by rule as the R25-264-1 tile (≥ 95% tissue, ≥ 10% fat) where the watershed changes our label most. Without the split, fused droplets are elongated and are rejected whole (12.4%). With it, our detector (22.1%) and Liver-Quant (19.9%) agree at Dice 0.84.
- Bottom row: a central vein in fat-free CCl₄ liver. Liver-Quant reads 15.9% of the field as fat and ours reads 0.0%. Liver-Quant has no test for erythrocytes or lumen fusion, and its 100 µm size ceiling admits whole vessels.

**(B–D)** Both detectors on every slide of three cohorts (85 slides; per slide, the same 120 random tissue tiles at level 0, slide value = fat pixels over tissue pixels across them). "Ours" here is the current rule-based teacher (`tuned` + vessel rules + hepatocyte cap + watershed; the teacher whose labels train the students of Figs. 4 and 10), not the U-Net. Liver-Quant runs at its published preset.

**(B)** 40 R25-264 MASH slides. The two detectors rank the slides almost identically (Spearman ρ = 0.996) and agree on level (mean 9.1% vs 8.8%); dashed line, identity. Mean pixel Dice between them is 0.75 over all 40 slides and 0.82 over the 27 slides at ≥ 5% fat, where most pixels are clear droplets.

**(C)** 37 fat-free CCl₄ slides, where every called pixel is a false positive (one line per slide; bar and number, mean). Ours reads 0.17% (worst slide 0.49%), Liver-Quant 0.63% (worst 1.20%). Liver-Quant reads higher on all 37 slides (median 4.0-fold; Wilcoxon signed-rank p = 1.5 × 10⁻¹¹).

**(D)** The R22-354 diet mice (4 chow, open; 4 NASH diet, filled), a staining run neither detector was tuned on. Both separate the diets completely. Liver-Quant's chow mice read 0.43–0.47%, about three times ours (0.07–0.20%), so its diet contrast is smaller in standardized terms (Cohen's d = 10.6 vs 15.1, pooled SD).

Macrovesicular fat only. Liver-Quant agreeing with us on fatty liver is evidence that both find the same droplets; it is not a measure of accuracy against a pathologist (Fig. 10).

*Sources: A, detectors re-run on `outputs/dataset_v4_local` tiles (`mashpath.features.steatosis.detect`, `mashpath.baselines.liverquant_fat`); B–D, `outputs/lq_compare_fir/summary_<slide>.csv` (`mashpath.baselines.compare`, `cluster/lq_compare.sbatch`). Script: `figures/paper/make_fig9_liverquant.py`.*

---
**Figure 10. A pathologist in the loop: how one expert differs from the rule-based labels, and what learning from her corrections does.**

In round 1, one pathologist corrected 70 fields in the review app (3.2 h; 6,309 object verdicts): 24 held back as the answer key and never trained on, 46 used as training corrections. Panels A and B describe round 1. (A) Share of candidate objects called macrovesicular fat, by object area, on her 46 work fields (counts above the axis): the teacher calls nothing under its 40 µm² floor (grey band). She calls 43–58% of objects fat in every size bin from 10 to 150 µm², so her calls follow shape and context, not a size floor. (B) Where her fat area comes from and what she removed, as shares of area on the same fields. 54% of her fat area is objects the teacher rejected, mostly ragged-outlined droplets (29%) and objects below 40 µm² (10%). She removed 35% of the teacher's fat area, mostly vessels and sinusoids (17%) and objects she called microvesicular (13%). On the 7 randomly chosen fields her total fat area matched the teacher's (ratio 1.02); the disagreement is object by object. (C) Dice to her 36 held-back fields (24 from round 1, 12 new in round 2; never trained on), each field predicted by the fold that held its staining batch out, paired by field against the same students trained without her input, two seeds pooled (dot and bar, 95% slide bootstrap; ticks, each seed alone). Grey row, the same student retrained with a second seed: the scale of training noise. Students retrained on labels from a corrector fitted to her object verdicts gain +0.025 [+0.000, +0.051] with the round-1 corrector and +0.027 [+0.007, +0.049] with the corrector refitted on both rounds (13 fields better, 4 worse). (D) The checks every arm is gated on, measured the same way as the primary endpoint (output ≥ 0.5, predicted components under 150 px dropped): false fat on tissue known to be fat-free, worst of 37 CCl₄ slides (circles) and highest of 4 chow-fed mice (squares), one point per seed; dashed line, the pre-specified 0.35% gate. The round-1+2 corrector students keep the worst CCl₄ slide at the level of the students without her input (0.25%, 0.23% vs 0.25%, 0.24%), with the chow maximum at 0.40% and 0.24%. Chow vs NASH-diet separation stays complete (AUC 1.000) in every fold of every run. Retraining with her corrected fields simply substituted, and fine-tuning on them, are reported in the text (round 1 only).

*Short version:* She disagrees with the rule-based labels object by object, not in total (A, B). A corrector fitted on her verdicts moves the students toward her on 36 unseen fields (C) while keeping fat-free tissue as clean as before (D).

*Sources:* `outputs/hitl/ingested/r1_path/objects_joined.pkl`; `outputs/hitl/ledger/tiles/r1_path.csv`; `outputs/unet/{r1,r3s1}_v4_legacy`, `{r1,r3s1}_v5_legacy`, `r7_path_s{0,1}`, `ft7_path_s{0,1}`, `r7_corr_s{0,1}` (`summary.json`); `outputs/hitl/floorcal_fir3/` (`mashpath.hitl.floorcal`, her 36-field reference `outputs/hitl/reference/r2_path`); `docs/PATHOLOGIST_ROUND1_RESULTS.md`. Script: `figures/paper/make_fig10_pathologist.py`.

---
**Figure 11. The final model measures every tissue tile of the cohort: 259 slides, 658,469 tiles.**

The final model is a U-Net trained on all eight exported staining runs with labels from the corrector fitted to both pathologist rounds (`final_r8`, seed 0; same recipe as the leave-one-batch-out students of Fig. 10). It was run over every tissue tile of every readable slide at native resolution (output ≥ 0.5, predicted components under 150 px dropped), and tiles flagged as non-liver (lung beside the liver, Supplementary Fig. S1; 16,648 tiles) were measured out. One slide (R26-122-14) is a truncated file and could not be read. (A) Macrovesicular fat per slide, by staining run (log scale; bar, run median; dotted line, 0.5%, below which a slide-level call is indistinguishable from zero). R22-354 is the only run the model never trained on: its 4 chow-fed mice read 0.06–0.21% and its 4 NASH-diet mice 12.0–14.8%. The CCl₄ fibrosis cohort is training data for this model, so its row (mean 0.13%, worst slide 0.41%) is a floor rather than a held-out test; the held-out version of that test is Fig. 4 and Fig. 10D. With the non-liver tiles removed, the 2025-07-09 run, whose sections carry lung, reads a median of 0.12% (1.04% without the filter). (B) The census against the rule-based teacher run over the same tissue tiles with the same non-liver tiles removed: rank order agrees (Spearman ρ = 0.99 over 259 slides), and on fat-bearing slides the model reads slightly higher than the teacher, in the direction of the pathologist's corrections (Fig. 10A–B: ragged and small droplets the teacher rejected).

*Short version:* The final model's census of the whole cohort keeps the diet contrast it never trained on (chow ≤ 0.21%, NASH ≥ 12.0%) and ranks every slide as the teacher does (ρ = 0.99).

*Sources:* `outputs/viewer_final/<slide>/{meta.json,tiles.csv}` (`mashpath.viewer.precompute --min-area 150 --no-tile-masks`, `cluster/viewer_pack.sbatch`, checkpoint `outputs/unet/final_r8/seed0`); non-liver flags `outputs/hitl/nonliver/wholeslide/<slide>/nonliver_tiles.csv`; teacher `outputs/hitl/nonliver/cohort_corrected.csv`. Script: `figures/paper/make_fig11_census.py`.

---
**Supplementary Figure S1. A tile-level non-liver filter finds lung on every slide of one staining batch and changes no other batch.**

**(A)** Macrovesicular fat fraction of every slide (259 slides, 9 staining batches; one truncated CCl₄ file unreadable) measured over all tissue tiles (blue) and over the tiles the filter keeps (orange); lines join the two values for a slide, bars are batch means. Above each batch: share of tiles flagged and the batch mean before → after. In the 2025-07-09 batch (R25-223, n = 23) the filter flags 26.1% of tiles and every slide's fat falls, batch mean 1.16% → 0.20%. Across the other eight batches 0.58% of tiles are flagged (scanner background, blood, duct epithelium, lymphoid tissue) and no slide changes by more than 0.23 percentage points. Fat by the rule-based detector (`configs/tuned.yaml`) on every tissue tile. Square-root scale.

**(B)** One 2025-07-09 slide (R25-223-9) tile by tile (512 px tiles, 254 µm). Left, detector macro fat per tile; right, tiles flagged as non-liver (380 of 2,331). The two separate lobes carrying most of the slide's apparent fat are lung, sectioned on the same glass as the liver. Removing the flagged tiles takes the slide from 0.61% to 0.10% fat. Scale bar, 2 mm.

**(C)** Tiles from the same slide: three flagged as lung (orange frame; alveolar spaces with thin septa, which a white-space detector reads as droplets) and one kept as liver. p, the filter's probability of non-liver. Scale bar, 50 µm.

The filter is a logistic regression on 60 image-only tile features (white-space morphology, thickness of tissue strands, nuclear density and size, LBP and GLCM texture; no stain, batch or slide identity), trained on the model reviewers' tile calls from 1,593 reviewed tiles and applied at a fixed threshold (p ≥ 0.658). Its labels are **model-reviewed, not pathologist calls**; a flagged tile outside the 2025-07-09 batch is a candidate for review, not a diagnosis. The filter is used for measurement only: removing flagged tiles from training lowered student agreement with the reviewers (`docs/STEATOSIS_TRAINING.md` §8d), because the lung tiles had served as hard negatives.

*Short version:* A non-liver filter finds lung beside the liver on the 2025-07-09 slides (A, B, C); that batch's fat falls from 1.16% to 0.20%, and no other batch moves by more than 0.23 points.

Sources: `outputs/hitl/nonliver/cohort_corrected.csv`; `outputs/hitl/nonliver/wholeslide/R25-223-9_HE/` (`nonliver_tiles.csv`, `nonliver_summary.json`); tile images from `outputs/dataset_v5_corrected/images`; `docs/STEATOSIS_CORRECTOR.md` §10, `docs/STEATOSIS_NONLIVER_SLIDES.md`. Script: `figures/paper/make_figS1_nonliver.py`.

---
**Supplementary Figure S2. Three teacher revisions on the same tiles, and how each carries into the students trained on it.**

All three teachers label the identical 38,850 exported tiles (the v2 export re-labelled; under v2's own configuration 400 of 400 control tiles reproduce byte for byte). v2, the tuned 9-member parameter ensemble; v3, v2 plus a vessel-lumen guard and a hepatocyte-size cap; v4, v3 plus watershed splitting of touching droplets.

**(A)** Mean macrovesicular fat on fat-positive slides (v2 slide mean ≥ 1%) per staining run under each teacher; n, positive slides per run. v2 and v3 nearly coincide on positive slides (grey under blue). Watershed splitting (v3 to v4) raises fat on every run, by +10% to +21% relative on six of the seven training runs, +46% on 2025-07-09 (a small 1.24% baseline) and +18% on the reserved R22-354 run, while within-run slide rank order is preserved (Spearman ρ v3/v4 ≥ 0.95 on every run with positive slides). Slide fat is tissue-weighted over 150 tiles per slide.

**(B)** The 37 CCl₄ slides under each teacher; bar, mean. Mean / worst slide: v2 0.163% / 0.403%, v3 0.125% / 0.267%, v4 0.161% / 0.296%. The watershed returns the mean floor to v2's level and keeps most of v3's improvement on the worst slide.

**(C)** Students trained on each label version with an identical recipe (eight leave-one-batch-out folds each): Cohen's d for chow vs NASH on the reserved R22-354 mice, one dot per fold; bar, mean. Mean (minimum): v2 9.86 (8.56), v3 9.66 (8.40), v4 11.10 (10.40). The v4 students' worst fold exceeds the v3 students' mean. AUC is 1.000 on every fold of every run.

**(D)** CCl₄ floor of the one fold per run that never saw CCl₄, against that version's teacher on the same held-out tiles (unweighted tile mean, hence small differences from B). Circle, mean slide; triangle, worst slide; open grey, teacher; filled, student. Teacher / student mean: v2 0.166% / 0.125%, v3 0.127% / 0.099%, v4 0.165% / 0.148%; worst slide: v2 0.445% / 0.311%, v3 0.315% / 0.247%, v4 0.352% / 0.330%. Every student reads below its own teacher on both.

The trade-off is a judgment, not a measured optimum: v4 buys a larger effect size on the only non-self-graded measurement (C) for a small rise in the fat-free floor relative to v3 (B, D). Without a reference segmentation, whether the extra area recovered by splitting is fat cannot be measured directly.

*Sources: `outputs/teacher_compare/{per_batch,slides}.csv`; `outputs/unet/compare/{folds,runs}.csv`. Script: `figures/paper/make_figS2_teacher_versions.py`.*

---
**Supplementary Figure S3. Where the student disagrees with the reviewers: false fat on fat-free tissue, not missed droplets.**

The v5 student (seed 0; each tile predicted by the leave-one-batch-out fold that held its batch out) on held-back REFERENCE tiles, against the consensus of two model reviewers (blue outline; **model-reviewed, not ground truth**). Yellow, the student's predicted fat. Labels give the staining batch and tile Dice. Tiles are 512 × 512 px (254 µm); scale bar, 50 µm.

**Row 1.** Fat invented on fat-free liver (empty consensus, not lung). Left two: vessel lumens on CCl₄ liver called fat, Dice 0; no area filter removes these without also removing droplets. Right two: specks under 150 px (circled), which the minimum-component filter of Fig. 7B removes, taking those tiles from Dice 0 to 1. Of the 142 reference tiles with an empty consensus the student paints fat on 73; the 150 px filter returns 24 of them to Dice 1.
**Row 2.** The tiles with the most consensus fat the student missed: the misses are a few large or irregular droplets (open blue outlines) on otherwise near-complete predictions (Dice 0.86–0.93).
**Row 3.** The tiles with the most invented fat are all lung on the 2025-07-09 batch (Supplementary Fig. S1): alveolar spaces called fat, Dice 0.
**Row 4.** The largest boundary-only disagreements (boundary pixels ≥ 50% of the disagreement): the student's outlines run 1–2 px inside the reviewers' (Dice 0.89–0.94).

Rows 2–4 are chosen by the rule in `mashpath.hitl.student_errors.pick_rows` (most missed pixels, most invented pixels, largest boundary error; Row 1 takes its two lumen tiles from that rule's lowest-Dice non-lung tiles and adds the two largest-speck tiles the filter fixes). On fat-bearing tiles the student's Dice (0.895) is within 0.03 of its training labels; 66% of its overall deficit against the reviewers comes from tiles with an empty consensus (`docs/STEATOSIS_TRAINING.md` §8f).

*Short version:* The student's remaining errors are vessel lumens and specks on fat-free liver (row 1) and lung alveoli (row 3); missed droplets and outline tightness (rows 2, 4) are small. Model-reviewed consensus, not ground truth.

Sources: `outputs/hitl/student_errors/v5_tiles.csv`, `v5_pred.npz`; `outputs/hitl/student_eval/consensus.npz`; `outputs/hitl/minarea/reference_minarea150_tiles.csv`. Script: `figures/paper/make_figS3_student_errors.py`.

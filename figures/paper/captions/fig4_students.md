**Figure 4. U-Nets trained only on pseudo-labels transfer to staining runs they never saw, keep the fat-free floor, and reproduce the held-out diet contrast.**

Students are U-Nets trained on the v4 teacher labels (v2 ensemble + vessel guard + size cap + watershed splitting; Supplementary Fig. S2) by leave-one-batch-out cross-validation: 37,650 tiles (512 px, 0.4953 µm/px) from 251 slides in eight staining runs, each fold holding out one entire run; the eight R22-354 diet-validation slides are excluded from every fold. Recipe: depth-4 U-Net, 32 base filters, 256-px crops, batch 16, 15 epochs, binary cross-entropy + soft-Dice loss, strong colour/stain augmentation, no stain normalisation; a 12% development split of the training slides chose the checkpoint. Slide fat is the mean predicted fat fraction over that slide's 150 exported tiles.

**(A)** Agreement with the teacher on the held-out run: mean per-tile Dice between student mask and teacher pseudo-label (a tile where both masks are empty scores 1). Range 0.63–0.91, mean 0.82 (dashed line). This is agreement with a programmatic label, not accuracy. The two lowest folds are the CCl₄ negative control (0.63; 64% of its tiles carry an empty teacher label, where Dice is unstable by construction) and the 2025-07-09 run (0.65), whose sections carry lung beside the liver.

**(B)** Chow vs NASH effect size on the R22-354 mice (4 vs 4), scored by each fold's student; rows as in A. Cohen's d 10.4–12.4 (mean 11.1) against 11.0 for the teacher's labels on the same tiles (grey line). Slide-level AUC is 1.000 in all eight folds.

**(C)** The CCl₄ fold: fat per slide for the 37 fat-free CCl₄ slides, teacher (x) against the student that never saw this staining run (y); dashed line, identity. Student mean 0.148% vs teacher 0.165%; worst slide 0.330% vs 0.352%; the student reads lower on 26 of 37 slides. Both stay below the 0.5% level treated as zero.

**(D)** R22-354 per mouse (unseen staining run and unseen diet in every fold). Open diamond, teacher; dots, the eight fold students. Fold-mean student fat is 0.06–0.12% for chow (teacher 0.07–0.15%) and 10.3–14.0% for NASH diet (teacher 9.8–13.3%); across all 64 fold-by-mouse readings the highest chow value is 0.14% and the lowest NASH value 10.1%. Log axis.

Fat fractions are uncalibrated and macrovesicular only; the claims supported here are transfer without loss of the teacher's separation and specificity, not pixel accuracy.

*Sources: `outputs/unet/compare/folds.csv`; `outputs/unet/fir_lobo_v4_certainty/<fold>/predictions_{heldout,reserved}.csv`. Script: `figures/paper/make_fig4_students.py`.*

**Deck caption:** The trained U-Net works on staining batches it never saw: no invented fat, chow vs NASH still separate perfectly.

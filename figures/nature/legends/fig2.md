**Figure 2. Correction by a pathologist lets the U-Net find fat that the pseudo-labels miss.**

**a**, Three held-out test fields. Black outlines show the fat marked by the pathologist. The maps compare each method with the pathologist: matched fat (blue), missed fat (yellow) and wrong fat (pink). The fields were chosen by rule from the seven test fields with at least 5% fat: the most fat, the median, and the lowest Dice after round 2. Dice for the pseudo-labels, the U-Net before correction and the U-Net after round 2 was 0.78, 0.80 and 0.93 (top), 0.86, 0.87 and 0.89 (middle), and 0.36, 0.44 and 0.62 (bottom). Scale bar, 50 µm.

**b**, Dice coefficient, missed fat (share of the pathologist's fat that was not called) and wrong fat (share of called fat that the pathologist did not mark), pooled over the 36 test fields. Lines are 95% bootstrap confidence intervals. Open circles are the two training runs. Grey lines are the seven fields with at least 5% fat. The dashed line leaves out one field that turned out to be lung. From pseudo-labels to round 2, Dice rose by 0.08 [0.02, 0.15] and missed fat fell by 11 points [2, 17]. Wrong fat did not clearly change. Round 1 gave the gain, and round 2 did not add to it.

**c**, Fat called on 37 slides of CCl<sub>4</sub> liver, where little fat is expected. Each point is one slide and bars are medians (0.15, 0.11, 0.10 and 0.09%).

**d**, Vessels called as fat. The pathologist marked 257 vessel objects in 28 test fields. All 17 that were called as fat at any stage are outlined. Filled circles show the stages that called them. The pseudo-labels called 13, the U-Net before correction 5, and the U-Net after round 1 and round 2 called 9 each, so correction did not help with vessels. Scale bar, 20 µm.

Regions smaller than 37 µm² (about 7 µm across) are not counted by the U-Net. All annotations are from one pathologist, who accepted or rejected outlines drawn by the pseudo-label method, which favours the pseudo-labels. All values are in Supplementary Table 1.

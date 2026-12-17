**Figure 3. The U-Net follows the pathologist's fat area in fatty fields and calls less wrong fat than Liver-Quant and a pixel classifier.**

**a**, **b**, Fat area in the 36 test fields by the U-Net (**a**) and Liver-Quant (**b**) against the pathologist (square-root axes). Dashed line, equal values. For the U-Net, r = 0.98, but this comes from the seven fields with at least 5% fat. In the 29 fields below 5% it did not follow the pathologist (Spearman ρ = 0.00). Numbers are the fields in **d**.

**c**, Share of the pathologist's fat area that each method found, by droplet diameter. Grey bars show how much of the fat is in droplets of each size. The U-Net does not count regions under 7 µm, which hold 15% of the fat. Lines are 95% confidence intervals.

**d**, Three test fields that contain a vessel, chosen by eye. Black outlines, the pathologist's fat. Maps show matched (blue), missed (yellow) and wrong fat (pink). Liver-Quant called all (field 1) or part (field 2) of the vessel as fat and the U-Net did not. In field 3 both called it and missed most of the fat, so the areas in **a** and **b** agree only by chance. Dice for fields 1 to 3 was 0.92, 0.47 and 0.06 for the U-Net and 0.70, 0.17 and 0.02 for Liver-Quant. Over all fields, 26 of 257 vessel objects were called as fat by Liver-Quant and 9 by the U-Net. Scale bars, 50 µm.

**e**, Dice, missed fat and wrong fat, pooled over the fields with at least 5% fat and the fields below it. Lines are 95% confidence intervals. In fatty fields the U-Net had a Dice of 0.88, against 0.75 for Liver-Quant. No method was reliable below 5% fat. The pixel classifier is a random forest on colour and texture, as in QuPath. We trained it on the 69 corrected fields, while the U-Net also had 37,250 pseudo-labelled tiles. Both left out the staining batch of the test field.

**f**, Fat called on 37 slides of CCl<sub>4</sub> liver, where little fat is expected. Each line is one slide and bars are medians (0.09 and 0.60%). Liver-Quant called more on every slide (two-sided Wilcoxon signed-rank test, P = 1.5 × 10<sup>−11</sup>).

Panels **a** to **d** show one training run, and **e** and **f** the mean of two. The pathologist judged outlines drawn by the pseudo-label method, which may favour the U-Net over Liver-Quant. All values are in Supplementary Table 1.

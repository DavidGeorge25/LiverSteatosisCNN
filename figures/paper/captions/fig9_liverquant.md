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

**Deck caption:** A published detector from another group ranks 40 fatty slides the same way we do (ρ = 0.996) but calls about four times as much false fat on fat-free liver.

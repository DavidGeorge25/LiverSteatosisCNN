**Figure 9. Comparison with an independent, published fat detector (Liver-Quant): close agreement on steatotic liver once touching droplets are split, and fewer false positives on vessels.**

Liver-Quant (Farzi et al., *Comput. Biol. Med.* 2025; v0.0.4, MIT) is a rule-based HSV detector written by another group and never tuned on these slides. It is run unmodified at its published defaults on the same pixels and the same tissue mask as our detector. Liver-Quant is independent, but it is not ground truth: it was validated on human biopsies, and agreement between two rule-based methods does not establish accuracy. "Ours" here is our rule-based detector (single configuration), not the U-Net.

**(A)** Three 512 px level-0 fields (254 µm; scale bar 50 µm). Columns: H&E; ours with `configs/tuned.yaml`; ours with the watershed split of touching droplets added (`configs/watershed.yaml`); Liver-Quant; and pixel agreement between the last two (blue, ours only; orange, Liver-Quant only; green, both). Fat percentages of tissue and the pixel Dice are given in each panel.
- Top row: a MASH field with a vessel full of erythrocytes. Liver-Quant paints much of the lumen as fat (13.3%). The watershed alone also admits a lumen fragment (6.1%). With the vessel rules of our current teacher it reads 2.45% (not shown).
- Middle row: touching droplets, chosen by rule as the R25-264-1 tile (≥ 95% tissue, ≥ 10% fat) where the watershed changes our label most. Without the split, fused droplets are elongated and are rejected whole (12.4%). With it, our detector (22.1%) and Liver-Quant (19.9%) agree at Dice 0.84.
- Bottom row: a central vein in fat-free CCl₄ liver. Liver-Quant reads 15.9% of the field as fat and ours reads 0.0%. Liver-Quant has no test for erythrocytes or lumen fusion, and its 100 µm size ceiling admits whole vessels.

**(B)** Macro fat per slide on three R25-264 MASH slides (120 random tissue tiles each; slide value = fat pixels over tissue pixels across the sampled tiles; bar and number, the mean of the three slides). Means: ours 14.0%, with watershed 17.0%, Liver-Quant 17.1%, and Liver-Quant restricted to our size band (diameter 7.1–50.5 µm, i.e. 40–2,000 µm²) 16.6%. Mean pixel Dice with Liver-Quant rises from 0.79 to 0.85 when the watershed is added.

**(C)** The same for three fat-free CCl₄ slides, where every called pixel is a false positive. Means: ours 0.27%, with watershed 0.40%, Liver-Quant 0.79%, and Liver-Quant in our size band 0.30%. Most of Liver-Quant's excess on fat-free tissue therefore comes from its size band, not its colour or shape rules. The watershed recovers fused droplets at the cost of a higher false-positive level on fat-free tissue.

Three slides per cohort: descriptive, with no test intended. Macrovesicular fat only.

*Sources: A, detectors re-run on `outputs/dataset_v4_local` tiles (`mashpath.features.steatosis.detect`, `mashpath.baselines.liverquant_fat`); B–C, `outputs/baseline_compare/all_runs.csv` (`docs/STEATOSIS_BASELINE_LIVERQUANT.md` §2–4). Script: `figures/paper/make_fig9_liverquant.py`.*

**Deck caption:** A published detector from another group agrees with ours on fatty liver but mistakes vessels for fat.

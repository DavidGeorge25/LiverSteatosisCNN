**Figure 2. Rule-based pseudo-labels of macrovesicular fat, made with no manual annotation, and the ensemble agreement that weights them.**

Three 512 × 512 px fields at level 0 (0.4953 µm/px, 20× objective; 254 µm across; scale bar 50 µm). Columns: severe and moderate MASH-model liver (R25-264-32 and R25-264-10) and a fat-free CCl₄-model control (R26-122-23). Pixels are the shipped first-generation label set (`outputs/dataset_v1`), not a re-run.

**(A)** H&E.

**(B)** The pseudo-label (green): the pixels that at least 5 of 9 members of a parameter ensemble call fat. Each member runs the same classical pipeline (tissue detection, white-region segmentation, connected components filtered on area in µm², circularity, solidity and eccentricity) at a different white threshold (200/210/220), size floor (20/40/60 µm²) and eccentricity ceiling (0.75–0.85). This is the label a network is later trained on, not the output of a trained model. Fat area as a percentage of the tile and the droplet count are given under each field: 27.8% and 46 droplets, 7.8% and 34, and 0.0% and 0 on the control, despite its pale, rarefied cytoplasm.

**(C)** Ensemble votes per pixel (1–9 of 9 members). Unanimous pixels (dark) cover droplet interiors. Pixels with few votes sit at droplet rims and on small or irregular white regions, which are the contested pixels the confidence-weighted training loss down-weights.

**(D)** What happens to every white region in the moderate tile, from re-running the detector's own component classifier on it (`configs/tuned.yaml`). Of 86 white components, 35 are accepted as macrovesicular droplets and 47 fall below the 40 µm² size floor, which excludes microvesicular-sized clearing by design. Four are rejected on shape: the portal vessel lumen (8,268 µm², eccentricity 0.97) and three ragged fragments of 41–53 µm². None of the rejected components larger than 150 µm² is round.

Labels cover macrovesicular droplets only. The panels show that labels can be generated and that the known confounders (vessel lumen, pale cytoplasm) are rejected. They are not a measure of pixel accuracy, for which no reference segmentation exists.

*Sources: `figures/panels/*.png` (exported by `figures/make_figures.py` from `outputs/dataset_v1`; vote counts recovered exactly from the stored viridis(k/9) confidence maps); `outputs/dataset_v1/manifest.csv` (fat fraction); `figures/README.md` (droplet counts); detector re-run for D. Script: `figures/paper/make_fig2_pseudolabels.py`.*

**Deck caption:** The image-analysis teacher outlines fat droplets with no hand labels and ignores vessels and pale cytoplasm.

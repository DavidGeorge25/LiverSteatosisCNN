**Figure 5. Whole-slide measurement: the U-Net reads every tissue tile, so the slide value is a census rather than a sample.**

The model is the U-Net student from the leave-one-batch-out set that held out the 2025-08-25 staining run (trained on 186 slides from the other seven runs). All three slides are outside its training data: R22-354 is the reserved diet-validation run, never trained on by any fold, and R25-264-1 belongs to the held-out 2025-08-25 run. Inference runs once at native resolution (0.4953 µm/px) on every 512 px tissue tile, and the mask is thresholded at a sigmoid of 0.5. Display views downsample the mask, never the input.

**(A)** Slide overviews at 32× downsampling, all drawn at the same scale (scale bar 2 mm). The black square marks the field shown in C. Scanner background is whitened for display.

**(B)** Fat called by the model in each 512 px tile (254 µm), as a percentage of the tile's tissue, on a square-root colour scale. Slide census, i.e. total fat pixels over total tissue pixels: chow 0.07% (843 tissue tiles), NASH diet 12.04% (1,485 tiles), R25-264-1 15.97% (2,487 tiles). In the NASH-diet and MASH slides, fat is spread across the whole section with tile-to-tile variation and no large fat-free regions. The chow liver is essentially empty: 90% of its tiles read below 0.13%.

**(C)** One field per slide, chosen by rule as the full-tissue tile (≥ 97% tissue) whose fat fraction is closest to the slide's census value. Fields are 254 µm across, drawn from the 2× pyramid level (about 1 µm/px) with the model's native-resolution mask outlined (green). The fat percentage over each field is shown above it. Scale bar 50 µm.

**(D)** What a random sample of tissue tiles would have reported instead of the census: the 95% range of the sample estimate minus the census over 4,000 draws without replacement, for each sample size. At 60 tiles, the size of our cohort survey, a slide's value is uncertain by about ±1.3 percentage points on the two fatty slides. At 150 tiles, the per-slide training export, it is about ±0.8 pp. The chow slide stays within ±0.07 pp at every size because it carries almost no fat. Sampling error of this size is invisible in a two-decimal number, and the census removes it.

A census makes the slide value precise, not correct: there is still no reference segmentation (`meta.json`: `validated_against_reference: false`). Fat fractions are macrovesicular only and uncalibrated in absolute terms.

*Sources: `outputs/viewer/<slide>/{meta.json,tiles.csv,mask/l0}` (written by `mashpath.viewer.precompute`, checkpoint `outputs/unet/lobo_fir/2025-08-25HE/best.keras`); slide pyramids `share/viewer_site/<slide>/slide_files`. Script: `figures/paper/make_fig5_wholeslide.py`.*

**Deck caption:** The model measures every tile of the slide, a full census. Chow reads near zero, NASH and MASH read high.

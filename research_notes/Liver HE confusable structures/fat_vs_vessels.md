# Distinguishing macrovesicular fat droplets from vessel lumens and other white spaces on H&E liver WSIs

Scope note: H&E only. Species is flagged as [Human], [Mouse], [Rat] or [Vet/multi-species]. Most full texts were read through Europe PMC's full-text XML. Three primary texts could not be read: Vanderbeck 2014 (paywalled), the Liver-Quant preprint (403), and pathologyoutlines.com (429 rate limit). Claims that depend on those are marked.

---

## Q1. Vanderbeck et al. 2014 (Human Pathology): features, most discriminative features, per-class accuracy; successors from the same group

### Takeaway
Vanderbeck et al. built a supervised classifier for white regions in 47 human biopsies scanned at 20x. It reached 89% overall accuracy, with precision and recall of at least 82% for macrosteatosis, bile ducts, portal veins and sinusoids. Central veins and portal arteries were the weak classes. I could not read the full text, so the exact feature list and per-class table are unverified. The group's mouse follow-up (Sethunath 2018) describes the human feature set as multi-scale texture statistics plus morphology, extends it to 554 features, and publishes a full confusion matrix. In that matrix, central vein vs macro-fat confusion is low (6 actual CVs called fat; 8 actual fat called CV). The large confusions are portal vein vs central vein and bile duct/artery vs portal vein.

### Cited Findings
- Authors are Vanderbeck S, Bockhorst J, Komorowski R, Kleiner DE, Gawrieh S (Hum Pathol 2014;45(4):785-792). The group is Gawrieh/Kleiner, not Rosen/Sanyal. — [Europe PMC record 24565203](https://europepmc.org/article/MED/24565203); [PubMed](https://pubmed.ncbi.nlm.nih.gov/24565203/)
- [Human] White-region classes were macrosteatosis, central veins, portal veins, portal arteries, sinusoids and bile ducts. The cohort was 47 biopsies (20 normal, 27 NAFLD) imaged at 20x, with supervised classifiers trained on annotations from two expert pathologists. — [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/24565203/)
- [Human] Results were 89% overall accuracy and precision/recall ≥82% for macrosteatosis, bile ducts, portal veins and sinusoids. Central veins and portal arteries were "less robust but still good". The authors call it the best reported macrosteatosis accuracy. — [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/24565203/)
- Successor paper (Sethunath, ..., Vanderbeck S, ..., Gawrieh S, Tuceryan M; PLoS One 2018) describes the 2014 features: "In our prior study [10 = Vanderbeck 2014], we used image texture statistics at various scales (σ = 0,1,2,4,8) as feature vectors". — [Sethunath 2018, PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- [Mouse] Sethunath 2018 found white-region candidates with gamma correction (6) plus k-means (k=2) and discarded white regions under 60 px. Features were computed in a band 20 px around each white region and in a 25 px bounding rectangle. It added 140 Gabor features (7 channels: RGB, HSV, gray) for a total of 554 features, with a linear SVM. — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- [Mouse] Macro-fat precision was 94.2%, recall 95% and AUROC 99.1%, with 84.2% overall 5-class accuracy (10-fold CV, 27 mouse slides). Pathologist review of unseen images gave 100% macro accuracy. — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- [Mouse] Sethunath 2018 confusion matrix. The header is printed as "Actual / Predicted", but the precision/recall arithmetic shows **rows = predicted, columns = actual** (CV precision 87.45 = 230/263 across the row; CV recall 90.91 = 230/253 down the column). Column order is CV / Macro / BD / PV / PA. These are the most useful published numbers on fat-vs-vessel confusion:
  - Predicted central vein: 230 / 8 / 0 / 25 / 0
  - Predicted macro fat: 6 / 343 / 0 / 12 / 0
  - Predicted bile duct: 0 / 1 / 17 / 27 / 5
  - Predicted portal vein: 15 / 8 / 14 / 298 / 2
  - Predicted portal artery: 2 / 4 / 4 / 7 / 13
  - Per-class precision/recall: CV 87.5/90.9, Macro 95.0/94.2, BD 30.9/41.5, PV 87.9/79.3, PA 37.1/52.0.

  — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- [Mouse] The authors say microsteatosis could be improved "by creating different types of features (orientation based)". This points toward orientation-field features. — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- Other papers from the same group include Vanderbeck et al. 2015, "Automatic quantification of lobular inflammation and hepatocyte ballooning in NAFLD liver biopsies" (Hum Pathol). — [ScienceDirect listing](https://www.sciencedirect.com/science/article/abs/pii/S0046817715000465)

### Inferences
- In the one published confusion matrix (mouse), the hard boundary was not fat vs central vein. Only 6 of 253 actual CVs were called fat, and 8 of 364 actual fat regions were called CV. The hard boundaries were among the vessel classes. With a context band and multi-scale texture, a round empty CV is mostly separable from a droplet.
- The features are computed in a band around the white region, not just inside it. That fits the idea that the surround (cytoplasmic rim, endothelium, collagen) carries most of the signal.
- Of the 361 regions predicted as fat, 12 were actually portal veins, the largest vessel contaminant. Of the actual fat regions, 8 were called PV and 8 called CV. Periportal macrosteatosis next to portal tracts is the likely failure mode, which is relevant for mouse HFD models where macro-fat is periportal (see Q2, Mairinoja).

### Gaps
- The Vanderbeck 2014 per-class table, exact feature list (morphology vs texture; shape descriptors used) and feature-importance ranking could not be read (paywall, ScienceDirect 403). Get the PDF to fill "which features were most discriminative".
- I found no successor paper from the Rosen or Sanyal groups specifically on white-region classification.

---

## Q2. What other automated steatosis papers did about vessels and non-fat white regions: features and performance

### Takeaway
Nearly every classical pipeline does the same two steps: (1) threshold bright, low-saturation pixels; (2) filter blobs by size plus shape (circularity, roundness, solidity/convexity, eccentricity/elongation). Several papers add one extra cue that helped:
- nucleus adjacency (Nativ)
- adjacency statistics, i.e. the blob's neighbourhood (Homeyer)
- relative saturation and flat internal brightness (Homeyer)
- texture in a surrounding band (Gawrieh group)

Deep-learning papers usually exclude portal tracts and large vessels by hand or with a separate parenchyma CNN. In Munsterman's logistic model, solidity was the strongest shape feature.

### Cited Findings

**Nativ et al. 2013, Liver Transplantation [Human, donor biopsies]**
- There were six features: radius/cross-sectional surface area (CSSA), mean colour intensity, circularity, convexity, aspect ratio, and LD–nucleus adjacency (a distance metric for nuclear displacement). A decision tree used low CSSA cutoff 174.9 µm², high cutoff 347.7 µm², and adjacency threshold 0.9. — [Nativ 2013, PMC3923430](https://pmc.ncbi.nlm.nih.gov/articles/PMC3923430/)
- An active contour segmentation relied on "strong edges at the boundaries, circular morphologies, smooth contours and homogeneous internal features". An object score cutoff separated lipid droplets from sinusoidal spaces. — [PMC3923430](https://pmc.ncbi.nlm.nih.gov/articles/PMC3923430/)
- Results: sensitivity ~99%, specificity ~93.7%, R² = 0.97 vs pathologist. No per-structure false-positive rate for vessels was reported. — [PMC3923430](https://pmc.ncbi.nlm.nih.gov/articles/PMC3923430/)

**Homeyer et al. 2015 (CMPB), 2017 (Diagn Pathol), 2018 (Diagn Pathol) [Human 2017; Mouse 2018]**
- Fat droplets "can be distinguished from other empty spaces, like vessels or tissue cracks, by their size and roundish shape". Fat droplets "tend to be differently sized and less elongated than other empty spaces". However, "cross-sectioned vessels can assume all kinds of shapes", so size plus eccentricity alone fails. — [Homeyer 2017, PMC5683532](https://pmc.ncbi.nlm.nih.gov/articles/PMC5683532/)
- The four methods compared at 20x (0.46 µm/px):
  - M1: green-channel threshold only
  - M2: plus pixel count and eccentricity (Random Forest)
  - M3: plus adjacency statistics features, from Homeyer 2015
  - M4: same blob features as M3, plus relative pixel features (saturation minus mean saturation within ~60 µm radius; local brightness derivative, because "brightness values within fat droplets are fairly constant")

  — [PMC5683532](https://pmc.ncbi.nlm.nih.gov/articles/PMC5683532/)
- Mean absolute error vs stereological point counting (area fraction):

  | Method | Low grade | High grade |
  |---|---|---|
  | M1 | 0.082 | 0.083 |
  | M2 | 0.032 | 0.062 |
  | M3 | 0.013 | 0.060 |
  | M4 (20x) | 0.011 | 0.036 |

  The authors: "sorting out vessels or tissue cracks is essential"; adjacency statistics "caused fewer vessels or tissue cracks to be misclassified as fat droplets". — [PMC5683532](https://pmc.ncbi.nlm.nih.gov/articles/PMC5683532/)
- [Mouse] The 2018 paper uses "focused scores" (high percentiles of tile-wise fat fraction, tiles 8–128 µm; best at 16–32 µm ≈ hepatocyte size). It notes "Very high percentiles... often capture inevitable artifacts, like vessels or cracks that were incorrectly classified as fat droplets". — [Homeyer 2018, PMC6146776](https://pmc.ncbi.nlm.nih.gov/articles/PMC6146776/)
- The original paper is "Fast and accurate identification of fat droplets in histological images" (Comput Methods Programs Biomed 2015, doi 10.1016/j.cmpb.2015.05.009). I did not read its full text. — [Europe PMC 26093386](https://europepmc.org/article/MED/26093386)

**Munsterman et al. 2019, Cytometry B [Human NAFLD biopsies, WSI 0.24 µm/px]**
- Candidates come from the HSB saturation channel, with a lenient threshold of 29/256 for area and a strict threshold of 15/256 to confirm. Objects must be 25–6000 µm² to pass (min 12 µm² for separation). — [Munsterman 2019, PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)
- The logistic classifier is: logit = −16.2 + 0.00272·size_µm² + 5.81·circularity + 7.054·roundness + 10.3·solidity. Circularity = 4πA/P², roundness = 4A/(π·major²), solidity = A/convex area. — [PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)
- **Solidity had the most influence**: "for steatotic areas it is relatively rare to have protrusions and cavities while flatness and elongation are less disqualifying factors". — [PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)
- Object-level performance: AUC 0.970, accuracy 91.9%, TP 16,612, FN 585, FP 850. By area, false positives were 4.71% of true-fat area and false negatives 2.64%. The method separates steatosis from "blood vessels, bile ducts, and tissue tearing on the basis of color, size, and roundness". — [PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)
- Measured droplet sizes by grade: median droplet area 108 µm² (grade 0) up to ~249 µm² (grade 2). — [PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)

**Roy et al. 2020 (DELINEATE), Laboratory Investigation [Human]**
- "Portal tract areas with bile ducts and large vessels were **manually excluded**, leaving only hepatic lobules for quantitative analysis." The paper focuses on splitting overlapping droplets (dil-U-Net + HED boundary module + FCN-8s, curvature/ellipse-fit post-processing). The joint region and boundary design "help[s] remove large false positive regions". — [Roy 2020, PMC7502534](https://pmc.ncbi.nlm.nih.gov/articles/PMC7502534/)
- The authors defer frozen-section artifacts that look like droplets to future work. — [PMC7502534](https://pmc.ncbi.nlm.nih.gov/articles/PMC7502534/)

**Salvi et al. 2020 (HEPASS), Comput Biol Med [Human donor]**
- A hybrid method (adaptive threshold plus CNN semantic segmentation) that starts "from all white regions". On 385 images from 77 donors it reports 97.27% accuracy and 1.07% average error, and beat 9 prior methods. The abstract gives no per-structure vessel numbers. — [Europe PMC abstract 32658781](https://europepmc.org/article/MED/32658781)

**Forlano et al. 2020, Clin Gastroenterol Hepatol [Human]**
- Fat detection used thresholding then morphological filtering with "a circular mask... to recognize lipid droplets, eliminating all other structures". Nuclei were found by thresholding and cells approximated with a Voronoi diagram of nuclear centres. Fatty regions show low nuclear density. — [Forlano 2020, PMC7397508](https://pmc.ncbi.nlm.nih.gov/articles/PMC7397508/)

**Liver-Quant (Farzi et al., Comput Biol Med 2025) [Human, GTEx]**
- Rule-based. HSV white segmentation (default H 0–180, S 0–25, V 200–255), then filters on size (diameter 5–100 µm), **solidity and elongation**, with watershed to split touching globules and the same filters applied again. Default resolution in their example is 0.4942 µm/px. — [liverquant GitHub README](https://github.com/mfarzi/liverquant)
- A secondary description says shape descriptors sort white regions into three groups: isolated fat globules, combined blobs that may be overlapping globules, and "other structures such as sinusoids, vessels, and portal tracts". I could not open the full text (403). — [medRxiv preprint](https://www.medrxiv.org/content/10.1101/2024.05.21.24305727v1.full) (search snippet only)
- The project repo's port of Liver-Quant records the thresholds as circularity ≥ 0.55, solidity ≥ 0.85, moment roundness/elongation > 0.4. Elongation (b/a)² > 0.4 is equivalent to eccentricity < 0.775. This is a local source (`mashpath/baselines/liverquant_fat.py`), not checked against upstream code.
- Note: "LiverQuant" (Hellen & Karpen 2023, Bio-protocol) is a different tool. It is a QuPath script set for IHC macrophage, cholangiocyte and picrosirius fibrosis, not H&E steatosis. — [PMC10367012](https://pmc.ncbi.nlm.nih.gov/articles/PMC10367012/)

**Malamutmann et al. 2026, J Pathol Inform [Human donor]**
- Four shape features (area, roundness, circularity, compactness) "separate vacuoles from vessels and processing artifacts". Anisometry and convexity are also computed. Large voids (>1.5×10⁶ µm²) plus a convexity rule remove folds and tears. Correlation with mean pathologist R² = 0.64. The authors suggest eccentricity, solidity and Haralick texture would "further separate vessels, artifacts, and true vacuoles". — [PMC13141805](https://pmc.ncbi.nlm.nih.gov/articles/PMC13141805/)

**Xu et al. 2022, Transplantation Direct (smartphone images) [Human]**
- Circularity = area / minimum enclosing circle area. At 20x (640×480): blobs > 2000 px, or > 600 px with circularity < 0.3, are background/lumen/tears. Droplets are 2–1999 px with circularity > 0.2. After watershed, droplets are 2–499 px with circularity > 0.7. The pipeline discounts "vascular lumen, white space, and processing artifacts". — [Xu 2022, PMC9355111](https://pmc.ncbi.nlm.nih.gov/articles/PMC9355111/)

**Liquori et al. 2009, Histol Histopathol [Rat CDD + 1 human]**
- A chromatic operator plus a morphological operator select droplets. "When using only the chromatic operator, [paraffin sections] produced overestimates" of steatosis degree and of the macro:micro ratio. — [Europe PMC 19012244](https://europepmc.org/article/MED/19012244)

**Marsman et al. 2004, Human Pathology [Human donors + rat CDD]**
- Image analysis software vs pathologist on 49 transplant donors. Macrovesicular fat correlated directly. The abstract has no details of vessel handling. — [ResearchGate record](https://www.researchgate.net/publication/8589616_Assessment_of_Donor_Liver_Steatosis_Pathologist_or_Automated_Software); [PubMed 15116323](https://pubmed.ncbi.nlm.nih.gov/15116323/)

**Sun et al. 2020, EBioMedicine (frozen donor sections; Brunt, Liu) [Human]**
- A deep-learning model (0.495 µm/px, 20x) was trained so that white areas present in frozen but absent in FFPE (artifacts) were left unlabelled. Agreement was r = 0.85 / ICC 0.85 on test, vs on-service pathologist r = 0.74. Frozen artifacts that "mimic steatosis" include "water droplets, holes". — [Sun 2020, PMC7522765](https://pmc.ncbi.nlm.nih.gov/articles/PMC7522765/)

**Mouse-specific work**
- [Mouse] Sethunath 2018 (above): SVM on 554 features. CV-vs-fat confusion was 6 actual CV→fat and 8 actual fat→CV. — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)
- [Mouse] Mairinoja et al. 2023 (Am J Pathol, Aiforia). CNN1 segments parenchyma and excludes background, artefacts and **blood vessels**. CNN2 handles micro/macro steatosis. Precision/sensitivity were >98%/>99% vs training ground truth, and 89%/97% vs a pathologist. In HFD mice, macro was usually periportal and micro pericentral. — [Mairinoja 2023, PMC12178343](https://pmc.ncbi.nlm.nih.gov/articles/PMC12178343/)
- [Mouse] Ramot et al. 2020 (Toxicol Pathol): deep learning for fatty vacuoles. A secondary summary says "selective tiling improves model performance in distinguishing between a lumen and a large vacuole". Not verified against full text. — [doi 10.1177/0192623320926478](https://doi.org/10.1177/0192623320926478)
- [Mouse] Budelmann et al. 2022 (J Pathol Inform), CNN detector of portal fields and central veins on H&E: F1 0.81 on normal liver (CV P/R 0.81/0.84). On unseen steatotic MCD-HFD liver, portal-field F1 fell to 0.37 (precision 0.30, because periportal steatosis confused it) while CV stayed at F1 0.82 (precision 0.96). — [PMC8860737](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)
- [Pig/other] Bafna et al. 2026 (nnU-Net vessels on GS-PSR, not H&E): Dice CV 0.795, artery 0.895, PV 0.665, BD 0.694. The paper also reviews related H&E work, e.g. Schwen 2016 distance-based zonation in steatotic mouse liver. — [PMC13171784](https://pmc.ncbi.nlm.nih.gov/articles/PMC13171784/)

### Inferences
- Ranking of computational cues by reported discriminative value. This is a synthesis; no paper ranks all of them head-to-head.
  1. **Solidity/convexity** (Munsterman's largest shape coefficient; Liver-Quant; Nativ). This is the cleanest single shape cue: droplets have few concavities, while collapsed vessels, tears and sinusoids are concave or branched.
  2. **Size window relative to hepatocyte** (every method; Munsterman 25–6000 µm²; Liver-Quant 5–100 µm diameter; Nativ CSSA cutoffs). This rejects large CVs, PVs and tears, plus sub-cellular noise.
  3. **Neighbourhood / context** (Homeyer adjacency statistics, which most reduced low-grade error from 0.032 to 0.013; Gawrieh band texture; Nativ nucleus adjacency). This is the main lever for small vessels that pass shape filters.
  4. **Circularity/roundness/eccentricity.** Useful but weaker; Munsterman notes "flatness and elongation are less disqualifying". Elongated droplets from compression are common.
  5. **Internal homogeneity / relative saturation** (Homeyer M4; Nativ). Droplets are flat-bright; lumens may hold RBCs, plasma or debris.
- Many deep-learning papers sidestep the problem by excluding portal tracts and large vessels by hand (Roy) or with a parenchyma mask (Mairinoja). So their high droplet scores do not measure fat-vs-vessel separation.
- Budelmann's CV precision of 0.96 on steatotic mouse tissue suggests CVs stay recognisable amid fat, but portal tracts become confusable with periportal fat. Checking portal regions for macro droplets is where to focus validation in HFD mouse models.

### Gaps
- No paper found reports a per-class confusion matrix for fat vs sinusoid on H&E with classical features, apart from Vanderbeck's (unread).
- Sciarabba et al.: I could not locate this paper via Europe PMC (author search returned unrelated papers). It may be a 2009 conference paper on lipid droplet recognition. Not verified.
- Salvi 2020 full text (vessel handling, per-structure errors) not read; paywalled.
- Liver-Quant full-text thresholds and reported ρ (0.92, per the project doc) not verified against the paper.
- I found no published classical method that uses structure-tensor or orientation fields of radial plates to spot central veins. Sethunath suggests orientation features but did not implement them.

---

## Q3. How pathologists tell a large single droplet (>50 µm) from an empty central vein at a glance

### Takeaway
The pathologist's cues are mostly the surround, not the hole:
- A droplet sits inside a hepatocyte, so it is ringed by a thin eosinophilic cytoplasmic rim, often with a flattened, crescent-shaped nucleus pushed to one edge (the "signet ring").
- A central vein is lined by flat endothelium, has a thin collagen rim, often holds RBCs or plasma, and has hepatocyte plates and sinusoids radiating toward it.
- Size relative to hepatocytes matters: a single droplet rarely exceeds one hepatocyte (~25–40 µm), while larger round spaces are fatty cysts (multinucleated rim, several fused cells) or vessels.

Direct primary sources for "at a glance" heuristics were thin; several cues below are from general histology sources rather than steatosis-vs-CV studies.

### Cited Findings
- Macrovesicular steatosis: one large vacuole displaces the nucleus to the periphery; "Nucleus is eccentric", "similar to mature adipose tissue". — [Libre Pathology, Steatosis](https://librepathology.org/wiki/Steatosis)
- [Vet/multi-species] Macrovesicles are "larger than the nucleus and tend to displace it to the periphery of the cell". Each hepatocyte usually holds one globule that "alters the contour of the cell". In severe cases "sinusoids are compressed" and tissue "resembles adipose tissue". — [Cullen & Stalker, Jubb, Kennedy & Palmer's Pathology of Domestic Animals ch. 2, PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/)
- [Vet/multi-species] **Fatty cyst**: groups of fat-laden cells "rupture or fuse and eventually form a multinucleated rim about a foamy mass of lipid". This is the main >1-cell fat structure a vessel could be mistaken for. — [PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/)
- [Vet/multi-species] Lipogranulomas are perisinusoidal macrophage clusters with lipid vacuoles, lipofuscin and hemosiderin, and may sit near hepatic venules. — [PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/)
- [Vet/multi-species] Spherical lipid vacuoles contrast with the ill-defined vacuolar boundaries of glycogen/steroid hepatopathy. A sharp, smooth boundary is a fat cue. — [PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/)
- Reference dimensions:
  - hepatocyte ~30–40 µm (polygonal), in single-cell-thick plates
  - sinusoids average 10 µm, up to 30 µm when dilated
  - collagen I/III/V surrounds portal triads and **central veins**
  - sinusoids radiate to the terminal hepatic vein (Matsumoto primary lobule)

  — [PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/)
- Vessels are generally recognised by "red blood cells enclosed within a thin endothelial membrane". RBC presence is inconsistent because blood may drain during processing. This comes from an oesophageal-cancer vessel paper, not a liver study. — [arXiv 2501.12323](https://arxiv.org/pdf/2501.12323) (via search summary)
- Nuclear displacement is used computationally as the hepatocyte-containment cue (Nativ's LD–nucleus adjacency, threshold 0.9). — [PMC3923430](https://pmc.ncbi.nlm.nih.gov/articles/PMC3923430/)
- Glisson's capsule, septa, portal triads and central veins carry conventional fibrillar ECM. Forlano's pipeline removes "structural collagen (eg ... blood vessel wall ...)", which confirms that vessel walls have a measurable eosinophilic collagen ring. — [PMC7149729](https://pmc.ncbi.nlm.nih.gov/articles/PMC7149729/); [PMC7397508](https://pmc.ncbi.nlm.nih.gov/articles/PMC7397508/)

### Inferences
Cues ranked by discriminative value for classical analysis at 0.5 µm/px. This is a synthesis of the above and is not validated as a set.

1. **Wall/rim composition.** A droplet has a 1–3 µm pink cytoplasmic rim whose intensity matches the neighbouring hepatocyte cytoplasm, with no collagen. A CV/PV has a thicker eosinophilic collagen ring plus flat elongated endothelial nuclei hugging the lumen. These are measurable as a radial intensity profile in a 2–6 µm band and as elongated hematoxylin objects whose major axis is tangent to the boundary.
2. **Lumen contents.** RBCs (eosinophilic, ~7 µm discs), plasma (pale pink haze) or debris mean a vessel; droplets are flat-white. Measure the variance or eosin fraction inside the blob (Homeyer's "fairly constant brightness"). Absence of contents is weak evidence because vessels can be empty.
3. **Radial organisation around the space.** Hepatocyte plates and sinusoids converge on a CV. Compute the structure-tensor orientation field in an annulus of 1–3 hepatocyte radii and score radial alignment (mean |cos| between dominant orientation and the radial direction). Droplets sit inside plates and show no long-range radial convergence. Not found in published steatosis methods; a novel feature.
4. **Size relative to hepatocytes.** A single droplet should be at most about one hepatocyte (≤ ~40 µm diameter in human; mouse hepatocytes are smaller). Spaces several hepatocytes across are vessels or fatty cysts; fatty cysts have a multinucleated rim and foamy contents.
5. **Crescent nucleus.** A flattened hematoxylin crescent tangent to the boundary, about one per droplet, supports a droplet. Endothelial nuclei are also flat and tangent but are several per perimeter, evenly spaced, with collagen behind them. Count and spacing separate the two.
6. **Neighbourhood.** Droplets cluster (zonal: periportal in mouse HFD, pericentral in human NAFLD). A CV is isolated, roughly equidistant from portal tracts, and surrounded by fat-free or microvesicular zone-3 tissue in mouse HFD (Mairinoja). A lone large round hole in otherwise fat-free parenchyma is more likely a vessel.
7. **Shape (solidity, circularity, boundary smoothness).** Necessary but not sufficient: a transversely cut CV is also round and smooth, which is exactly why shape-only methods fail at this boundary.

### Gaps
- I found no primary pathology text quantifying central vein wall thickness or endothelial nuclear density for human or mouse terminal hepatic venules on H&E. pathologyoutlines.com was rate-limited (429) and not read.
- No study found that measures how often pathologists themselves confuse large droplets with empty CVs.

---

## Q4. Quantitative reports of how often vessels/sinusoids are counted as fat by naive threshold methods

### Takeaway
There are few direct numbers. The best evidence is Homeyer 2017: a threshold-only method had 2.5–6x higher mean absolute error than methods with blob classification (0.082 vs 0.013 area fraction on low-grade biopsies). The authors blame vessels and cracks, and adjacency features cut the error further. Munsterman's shape-filtered pipeline still had false positives equal to 4.7% of true fat area. No paper reports "X% of detected 'fat' area is vessel" for a naive threshold.

### Cited Findings
- [Human] Threshold-only (M1) MAE was 0.082 (low grade) / 0.083 (high grade), vs 0.032/0.062 with size + eccentricity and 0.013/0.060 with adjacency statistics. "Sorting out vessels or tissue cracks is essential for accurate results." — [Homeyer 2017, PMC5683532](https://pmc.ncbi.nlm.nih.gov/articles/PMC5683532/)
- [Human] After size, saturation and logistic shape filtering: 850 FP objects vs 16,612 TP. FP area was 4.71% and FN area 2.64% of true steatotic area. — [Munsterman 2019, PMC6899563](https://pmc.ncbi.nlm.nih.gov/articles/PMC6899563/)
- [Rat/Human] Using only the chromatic (colour) operator on paraffin sections "produced overestimates" of steatosis; no magnitude is given in the abstract. — [Liquori 2009](https://europepmc.org/article/MED/19012244)
- [Mouse] At high percentiles of tile-wise fat fraction, vessels and cracks misclassified as fat dominate. Low-grade tissue is most affected. — [Homeyer 2018, PMC6146776](https://pmc.ncbi.nlm.nih.gov/articles/PMC6146776/)
- [Human, frozen] Frozen-section artifacts mimic steatosis and inflate estimates; the model was trained to ignore frozen-only white spaces. — [Sun 2020, PMC7522765](https://pmc.ncbi.nlm.nih.gov/articles/PMC7522765/)
- [Human] Smartphone-image algorithm: pathologists disagreed across the 30% transplant threshold on 30.8% (28/91) of livers, and the algorithm correlated only weakly with the experienced pathologists (R² = 0.26). Vessel and lumen exclusion relied on area and circularity rules. — [Xu 2022, PMC9355111](https://pmc.ncbi.nlm.nih.gov/articles/PMC9355111/)
- [Mouse] Of the 361 regions Sethunath's SVM labelled macro fat, 6 were actually CVs (of 253) and 12 actually PVs (of 378). Bile ducts and arteries contributed none. So 18/361 (5.0%) of objects labelled fat were vessels. These are counts, not areas, and vessels are larger than droplets, so the area share would be higher. — [PMC5945052](https://pmc.ncbi.nlm.nih.gov/articles/PMC5945052/)

### Inferences
- For low-grade tissue (most controls and early-diet mice), vessel and crack white space can match or exceed the true fat area. That is why MAE drops sharply in Homeyer's low-grade set once blobs are classified. A negative-control slide scored by a naive threshold gives a direct estimate of this floor.
- Area-weighted errors matter more than object counts: one 80 µm CV misread as fat equals about 25 droplets of 15 µm.

### Gaps
- No published estimate of the vessel/sinusoid share of naive-threshold "fat" area by structure (CV vs PV vs sinusoid vs tear) was found. This would have to be measured directly, e.g. by labelling the white blobs on a set of control tiles.
- Marsman 2004 and Salvi 2020 comparisons against prior methods (Salvi benchmarked nine) might contain such numbers but were not accessible.

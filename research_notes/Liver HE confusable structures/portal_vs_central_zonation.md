# Portal tracts vs central veins on H&E, and automated lobular zonation from H&E

Scope note: about 18 search/fetch calls. Several PMC and nature.com full texts were blocked by captcha or login redirects (PMC13171784, PMC13179316, s41467-021-27354-w, s41598-021-88699-2, eLife 11214). Where that happened, the details below come from the bioRxiv or Frontiers mirror, or from the search-result abstract, and are marked as such.

## 1. Measurable cues separating portal tracts (PT) from central veins (CV), ranked by discriminative value, with mouse specifics

### Takeaway
The most decisive H&E cues are those a CV can never have: a bile duct (a ring of cuboidal epithelium), a hepatic artery (a small, round, thick-walled lumen), and a cuff of fibrous stroma. In practice that means several lumens in a cluster inside pale pink collagen. A CV is a single thin-walled lumen lined only by endothelium, with hepatocyte plates and sinusoids radiating into it. In mouse, portal stroma is scant and lobules have no septa, so the bile-duct/artery cluster and radial context matter more than the amount of collagen. In mouse, ground truth for PT vs CV is usually checked with glutamine synthetase (GS) IHC, not H&E alone.

### Cited Findings
**Ranked cues (rank is my synthesis; each cue is sourced):**
1. **Bile duct present (PT only).** Its size is "roughly the same size as the hepatic artery" and it is "lined by a single layer of cuboidal (square-shaped) epithelium". A CV has no bile duct. — [AASLD Normal Liver Histology 101](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101)
   - The mouse Visium study annotated veins on H&E by exactly this rule: "presence of bile ducts and portal vein mesenchyme (PV) or lack thereof (CV)". Veins it could not call were marked "ambiguous". — [Hildebrandt et al. 2021, bioRxiv version of Nat Commun paper](https://www.biorxiv.org/content/10.1101/2021.01.11.426100v1.full)
2. **Hepatic artery present (PT only).** "HA is small with thick walls; PV is larger with thin walls." The PT is a triad of PV + HA + BD, so a cluster of 2 or more lumens of different wall types points to a PT. — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101); [Pathology Outlines, liver normal histology](https://www.pathologyoutlines.com/topic/livernormalhistology.html)
3. **Fibrous connective-tissue cuff / portal mesenchyme (PT).** PT structures "are surrounded by fibrous connective tissue". A CV has only a single endothelial lining and no thick fibrous investment. — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101)
   - Collagen-dense vessel walls are what a porcine vessel segmenter relied on. It used GS IHC plus a Picro-Sirius Red counterstain to boost exactly this contrast, which suggests H&E alone gives weaker collagen contrast. — [Bafna et al. 2026, Front Bioinform](https://www.frontiersin.org/journals/bioinformatics/articles/10.3389/fbinf.2026.1713736/full)
4. **Limiting plate.** "The single layer of hepatocytes immediately adjacent to the portal tract delineates the limiting plate." A CV has no limiting plate. — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101)
5. **Radial hepatocyte plates and sinusoids converging on the CV.** "Plates of hepatocytes radiate outward from the CV toward the PTs." — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101)
   - Sinusoids average about 9–12 µm in diameter and "converge to form the central vein". — [PEIR Histologic Ch. 12](https://peir.path.uab.edu/wiki/Histologic:Chapter_12)
   - In 3D mouse reconstructions, the cell-polarity "directors converge radially toward the central vein". — [Morales-Navarrete et al. 2019, eLife "Liquid-crystal organization of liver tissue"](https://elifesciences.org/articles/44860)
6. **Vessel size and wall thickness.** In a porcine nnU-Net study, the annotation criteria were PV = "large vessels (>80 µm) with thin walls" and CV = "thin-walled vessels (30–60 µm) at lobule centers". — [Bafna et al. 2026](https://www.frontiersin.org/journals/bioinformatics/articles/10.3389/fbinf.2026.1713736/full)
   - Size alone is weak: both the PV and the CV are thin-walled. — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101)
7. **Position in the lobule.** PTs sit at the corners of the hexagonal lobule and the CV at its center. — [AASLD](https://www.aasld.org/liver-fellow-network/core-series/pathology-pearls/normal-liver-histology-101); [Wikipedia: Lobules of liver](https://en.wikipedia.org/wiki/Lobules_of_liver)
   - Lobule borders follow a Voronoi diagram seeded on CVs. — [Lapis et al. 2021, Sci Rep, "Voronoi theory of the normal liver lobular architecture"](https://www.nature.com/articles/s41598-021-88699-2) (abstract/snippet only)
8. **Perivenular vs periportal hepatocyte features (weak, condition-dependent).**
   - Periportal hepatocytes have "larger mitochondria, Golgi, bile granules, glycogen, and less lipids". Lipid droplets concentrate pericentrally (Deane 1944; Uchiyama 1990, cited in review). — [Frontiers Physiol 2021 zonation review](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.732929/full)
   - After feeding, glycogen is deposited from the lobule periphery toward the CV and withdrawn in the reverse order during fasting. — [same review](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.732929/full)
   - On H&E, glycogen shows as cytoplasmic clear spaces with a central nucleus. — [Sci Rep 2022, Periportal steatosis in mice](https://www.nature.com/articles/s41598-022-26483-6) (search snippet)

**Mouse specifics and failure modes:**
- A CNN PT/CV detector trained on mouse H&E fell to F1 0.373 for portal fields on steatotic (MCD-diet) tissue, because periportal steatosis changes how portal fields look. Steatotic vacuoles therefore mask PT context. — [Albadry/Lambers et al. 2022, J Pathol Inform](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)
- The same group says the "appearance of PFs and CVs in histological images is highly variable". To label H&E reliably, they registered adjacent GS-IHC sections, because GS marks pericentral hepatocytes. — [J Pathol Inform 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)

### Inferences
- **Classical pipeline at about 0.5 µm/px (my inference from the cues above):**
  - Find candidate lumens as white or low-saturation blobs.
  - For each lumen, measure: the number of other lumens within about 50–100 µm (triad count); eosin-dominant, nucleus-poor stroma in a ring around it (collagen cuff); a ring of evenly spaced, small, round hematoxylin nuclei around a small lumen (bile duct, roughly 10–20 µm in mouse, not sourced); wall thickness relative to lumen radius (artery); and whether sinusoid or plate orientation is radial (a structure-tensor angle against the vector to the lumen center).
  - Score toward CV: a single lumen, no stroma ring, sinusoid gaps that break the outline, and a strongly radial tensor field.
- Lumen size should be a weak, last-ranked feature. Only one porcine source gives size thresholds, and PV and CV overlap.
- Because mouse portal stroma is thin, the bile duct and artery are probably the most reliable H&E-only PT cues in mouse. Their absence in an oblique section is the main source of "ambiguous" calls (cf. Hildebrandt's ambiguous category).

### Gaps
- I found no quantitative, sourced values for mouse PT dimensions (bile duct diameter, HA wall/lumen ratio, collagen cuff width) or CV wall thickness in µm at H&E resolution.
- I found no paper that ranks individual handcrafted H&E features by discriminative power (for example a feature-importance study). The ranking above is synthesis.
- I found no source on "sinusoid inlets breaking the CV outline" as a quantified cue. It is widely taught but was not located in a citable form within budget.

## 2. Published methods that detect or classify portal vs central veins, and their accuracy

### Takeaway
Few dedicated PT/CV detectors exist. The main H&E one is a Cascade R-CNN on mouse liver (F1 0.81, but 0.595 on steatotic tissue). Porcine nnU-Net segmenters reach CV Dice about 0.80 but PV Dice only about 0.61–0.67, and they used GS+PSR stains, not H&E. Spatial-transcriptomics papers classify veins from gene expression, not morphology. I found no evidence that methods named "LobSegNet" or "HistoZone" exist.

### Cited Findings
**Lambers/Albadry et al. 2022, J Pathol Inform** ([PMC8860737](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)):
- Data: mouse (C57BL/6N) H&E whole-slide images scanned at 227 nm/px, downsampled 4x (about 0.9 µm/px).
- Model: Cascade R-CNN with a ResNeXt101 backbone, run on tiles.
- Training data: 30 WSIs (22 train / 4 val / 4 test), 8,369 training box annotations.
- Ground truth: H&E labels aided by registration to GS IHC.
- Test accuracy:

  | Structure | Precision | Recall | F1 |
  |---|---|---|---|
  | Portal fields | 0.779 | 0.811 | 0.795 |
  | Central veins | 0.812 | 0.839 | 0.825 |
  | Mean | | | 0.81 |

- Steatotic dataset: F1 0.595 overall, portal fields 0.373.

**Bafna et al. 2026, Front Bioinform; bioRxiv 2025** ([Frontiers](https://www.frontiersin.org/journals/bioinformatics/articles/10.3389/fbinf.2026.1713736/full); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.09.08.674181v1.full)):
- Data: porcine liver stained with GS IHC + Picro-Sirius Red (not H&E), 227 nm/px.
- Models: a weight-boosted nnU-Net for 5 vessel classes and a standard nnU-Net for lobules.
- The published and preprint numbers differ:

  | Metric | Frontiers (published) | bioRxiv (preprint) |
  |---|---|---|
  | CV Dice | 0.795 | 0.801 |
  | PV Dice | 0.665 | 0.609 |
  | HA Dice | 0.895 | 0.909 |
  | BD Dice | 0.694 | 0.710 |
  | Lobule Dice | 0.968 | 0.960 |
  | CV ASSD | 2.89 µm | not extracted |
  | PV ASSD | 16.96 µm | not extracted |

- Frontiers HA and BD numbers come from a search snippet.
- The authors restrict applicability to GS-PSR healthy porcine liver. Pig lobules have visible septa, which human and rodent liver lack.

**Hildebrandt et al. 2021, Nat Commun, mouse Visium** ([bioRxiv](https://www.biorxiv.org/content/10.1101/2021.01.11.426100v1.full); [Nat Commun](https://www.nature.com/articles/s41467-021-27354-w)):
- Veins were annotated manually on H&E (bile duct and portal mesenchyme = PV).
- A logistic-regression vein classifier used "neighborhood expression profiles" within 210 µm, built from 5 periportal markers (Sds, Cyp2f2, Hal, Hsd17b13, Aldh1b1) and 5 pericentral markers (Glul, Oat, Slc1a2, Cyp2e1, Cyp2a5).
- It reassigned 72 ambiguous veins. Agreement was described only as "convincing", with no numeric accuracy found.

**Lapis et al. 2021, Sci Rep, Voronoi theory** ([Sci Rep](https://www.nature.com/articles/s41598-021-88699-2); [ResearchGate figure](https://www.researchgate.net/figure/Voronoi-diagram-through-the-algorithm-approach-on-a-pig-liver-section-A-black-lines_fig6_351200540)):
- Method: Python/OpenCV. GS-positive perivenular areas are turned into points and Voronoi diagrams are drawn from them.
- These diagrams outlined classic lobule borders in pig and human. CVs were identified with GS IHC, not H&E.
- Details come from the snippet only; the full text was blocked.

**Laue et al. 2026, Sci Rep, "Joint zonated quantification"** ([Sci Rep](https://www.nature.com/articles/s41598-026-46721-5); [PubMed](https://pubmed.ncbi.nlm.nih.gov/42129247/); [data](https://zenodo.org/records/16525400)):
- Data: stacks of 6 serial mouse sections stained HE, GS, and 4 CYPs.
- Portal fields and CVs were annotated and transferred between sections by image registration. This is the follow-up workflow to the J Pathol Inform detector.

**Human Visium/spatial atlases** ([Nature 2026 spatial atlas of healthy human liver](https://www.nature.com/articles/s41586-026-10377-y); [bioRxiv](https://www.biorxiv.org/content/10.1101/2025.02.22.639181v1.full)):
- Pericentral and periportal expression clusters "align well with visually annotated central and portal veins in H&E".
- Models can "predict the type of unannotated veins based on their surrounding gene expression" (search snippet).

### Inferences
- PV is consistently the hardest class (Dice about 0.6–0.67 vs CV about 0.8). This is consistent with the PV being a large, thin-walled lumen that looks like a CV unless its partners (BD, HA) and stroma are in the field of view.
- No published method I found does PT vs CV on mouse H&E with classical features. A classical triad-and-stroma rule would need its own validation against GS IHC on a registered serial section, which is the standard practice in this literature.

### Gaps
- "LobSegNet", "HistoZone", or a HoVer-Net-based vessel classifier: I found no papers under these names. They may not exist, or may be too obscure to index.
- I found no numeric accuracy for the Hildebrandt vein classifier against manual labels.
- I could not get the full text of the Voronoi paper. Its quantitative agreement with true lobule borders is not extracted.

## 3. Zonation inferred from H&E-only morphology, and gradients measured in mouse

### Takeaway
Morphological gradients exist in mouse but are modest:
- Pericentral hepatocytes are larger.
- 4n hepatocytes are about 1.3x enriched pericentrally.
- Glycogen is periportal-first, and lipid pericentral.

I found no validated method that infers continuous zonation position from H&E morphology alone. Existing pipelines get position from vein distance after locating veins, and they verify PT vs CV with GS IHC or expression.

### Cited Findings
- Mouse lobule morphology (3D, not H&E): hepatocytes "are arranged in particular zones within the tissue according to their size and DNA content". — [Morales-Navarrete et al. 2015, eLife](https://elifesciences.org/articles/11214) (summary; full text did not load)
- Zonation "is accompanied by increasing cell size from the periportal to the pericentral region". — [Comm Biol 2023, periportal hepatocyte proliferation at midgestation](https://www.nature.com/articles/s42003-023-05614-3) (snippet)
- Ploidy: 4n nuclei are relatively enriched 1.3-fold in the pericentral cluster (snRNA-seq2, mouse). — [Richter et al. 2021, Nat Commun](https://www.nature.com/articles/s41467-021-24543-5)
- A secondary source reports mouse hepatocyte volume of 3,126–10,606 µm³. It says 2n and 2x2n cells are more frequent in zones 1 and 3, and 2x4n in zone 2. These figures came from a search summary; the specific source could not be verified, so treat them as unconfirmed. Candidate source: [JHEP Reports 2023, "Distinct hepatocyte identities"](https://www.sciencedirect.com/science/article/pii/S2589555923001106). This zone-2 octaploid claim partly conflicts with the simple pericentral-larger picture.
- Glycogen and lipid zonation, and periportal organelle differences: [Frontiers Physiol 2021 review](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2021.732929/full). The review itself says it gives no quantitative H&E measurements.
- Spatial transcriptomics combined with an ML pixel classifier on H&E has been used to stratify zonal hepatocytes by lipid content, but zone position came from expression landmarks. — [Nature 2026 human spatial atlas](https://www.nature.com/articles/s41586-026-10377-y) (snippet)
- A related approach set spatial position from the 20 genes most correlated or anticorrelated with CYP2E1. — [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.02.22.639181v1.full) (snippet)
- Zonation coordinate formulas used in practice:
  - "Portality" is the relative distance from CV (0) to the nearest PF (1). The lobule is quantized into 12 zones using a preflooded watershed seeded at CVs. — [J Pathol Inform 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)
  - The ratio S = d_portal / (d_portal + d_central). — [Nat Metab 2026 spatial proteomics](https://www.nature.com/articles/s42255-026-01459-2) (snippet)
  - In mouse Visium, the distance coordinate is the minimal Euclidean distance from spot to vein mask. — [Hildebrandt 2021](https://www.biorxiv.org/content/10.1101/2021.01.11.426100v1.full)

### Inferences
- For a steatosis project, H&E morphological zonation cues are confounded by steatosis itself: lipid is pericentral-leaning in normal liver, and disease can be periportal (e.g., MCD). A vein-distance coordinate is more defensible than a morphology-inferred one.
- Nuclear-size and ploidy gradients (about 1.3x 4n enrichment) are too weak to localize a single cell. They may help only as lobule-averaged priors.

### Gaps
- I found no study reporting H&E-measured gradients in mouse of nuclear area, eosinophilia, or cytoplasmic clearing vs portality, with numbers.
- I found no H&E-only zonation predictor with reported accuracy against GS or CYP2E1 IHC.

## 4. How computational zonation papers handle oblique sections and missing CVs in 2D

### Takeaway
Handling is ad hoc:
- Use an "ambiguous" vein class and resolve it later from expression.
- Use nearest-vein distance or watershed/Voronoi tessellation, which degrades gracefully when a vein is missing.
- Register serial sections so landmarks can be transferred.

I found no paper that explicitly models section obliquity.

### Cited Findings
- Hildebrandt 2021 kept an "ambiguous" category when quality prevented identification. Its expression classifier later reassigned 72 ambiguous veins. — [bioRxiv](https://www.biorxiv.org/content/10.1101/2021.01.11.426100v1.full)
- The mouse J Pathol Inform pipeline defines portality relative to the closest PF in the CV–PF direction, with watershed regions seeded on detected CVs. Missing detections therefore merge or shift regions; the paper does not model this explicitly. — [PMC8860737](https://pmc.ncbi.nlm.nih.gov/articles/PMC8860737/)
- Laue et al. transfer PF/CV annotations across adjacent serial sections by registration. — [Sci Rep 2026](https://www.nature.com/articles/s41598-026-46721-5)
- Bafna et al. do not explicitly address missing veins or oblique sections. They note that zonation and lobule boundaries are a limitation for human or rodent tissue that lacks septa. — [Front Bioinform 2026](https://www.frontiersin.org/journals/bioinformatics/articles/10.3389/fbinf.2026.1713736/full)
- Voronoi tessellation seeded on CVs is offered as the principle for lobule borders. — [Sci Rep 2021](https://www.nature.com/articles/s41598-021-88699-2) (snippet)

### Inferences
- In 2D, a section that misses the CV still shows a radial sinusoid "sink". A structure-tensor convergence point could serve as a pseudo-CV seed. This is untested in the literature I found.
- An oblique PT may show the PV without its BD or HA. Classifiers should output a 3-way label (PT / CV / ambiguous), as Hildebrandt did, rather than force a binary call.

### Gaps
- I found no quantitative study of PT/CV misclassification as a function of section angle, or of the fraction of lobules without a visible CV in 2D mouse sections.
- The 3D-reconstruction papers (Morales-Navarrete 2015/2019) were not accessible in full, so I could not extract their 2D-vs-3D comparisons.

# Automatically identifying non-liver tissue on H&E liver WSIs (lung, adipose, lymph node, pancreas, gallbladder, diaphragm/muscle, other organs)

Scope note: about 20 search/fetch calls. Several primary pages (MMO-Net full text on ScienceDirect, a PMC mouse-steatosis paper) were blocked (403 or captcha), so their details come from abstracts or PubMed only. Many histology "cue" statements below are textbook knowledge that I could not tie to a specific fetched source. Those are listed under Inferences or Gaps, not under Cited Findings.

## Q1. What simple features most reliably separate liver from lung and adipose on H&E thumbnails or tiles?

### Takeaway
Liver parenchyma is a dense, nearly space-filling sheet of polygonal 20-30 um eosinophilic cells with round central nuclei. Adipose is large empty polygons (up to about 100 um) with thin membranes. Lung is thin septa around air spaces about 40 um across in mouse. So tissue fill fraction plus the size distribution of white spaces is the cheapest discriminator, and colour/texture adds to it. Classical texture features (intensity histogram, LBP, GLCM/Haralick) reach about 87% on an 8-class tissue problem that includes adipose (Kather 2016). Adipose is one of the easier classes, but generic "fat" detectors confuse loosely packed tissue with fat. That is a direct risk for steatotic liver.

### Cited Findings
- Hepatocytes are polygonal cells of 20-30 um with abundant granular eosinophilic cytoplasm, centrally placed round to ovoid nuclei and prominent nucleoli. Binucleation and some size pleomorphism are normal. — [PathologyOutlines, liver normal histology](https://www.pathologyoutlines.com/topic/livernormalhistology.html)
- White adipocytes are large round cells up to about 100 um in diameter (sometimes more), but size varies with metabolic state, and some differentiated adipocytes are under 10 um. — [Atlas of Plant and Animal Histology, white adipose](https://mmegias.webs.uvigo.es/02-english/a-imagenes-grandes/adiposo_blanco.php); [Am J Physiol Endo, adipose organ transdifferentiation](https://journals.physiology.org/doi/full/10.1152/ajpendo.00183.2009)
- Mouse lung airspace size: in normal C57BL/6 mice, mean alveolar diameter is about 42.5 +/- 1.6 um, and mean linear intercept is about 20.8 +/- 1.2 um in air-exposed controls. These come from search snippets of emphysema-model papers and were not verified in full text. — [Tandfonline, alveolar fractal dimension vs MLI in mice](https://www.tandfonline.com/doi/full/10.2147/COPD.S26493); [Frontiers Physiol 2015](https://www.frontiersin.org/journals/physiology/articles/10.3389/fphys.2015.00146/pdf); method reference: [semi-automated MLI, BMC Pulm Med](https://link.springer.com/article/10.1186/s12890-019-0915-6)
- Kather et al. 2016 classified 8 colorectal tissue classes (tumour epithelium, simple stroma, complex stroma, immune cells, debris, normal mucosal glands, adipose tissue, background) on 5,000 tiles of 150x150 px (74x74 um) using purely classical texture features. Results by feature set with RBF-SVM: lower-order intensity histogram 80.8%, LBP 76.2%, higher-order histogram about 76%. GLCM and perceptual (Tamura-like) features were weaker alone. The combined "best5" set (histogram-lower + LBP + histogram-higher + GLCM + perceptual) reached 87.4% for 8 classes and 98.6% for tumour vs stroma. RBF-SVM beat 1-NN, linear SVM and decision-tree ensembles. — [Kather et al., Sci Rep 2016](https://www.nature.com/articles/srep27988); [PMC full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC4910082/)
- HistoQC's classical approach to tissue and fat:
  - It works at 1.25x by default.
  - It finds tissue by intensity thresholds (Otsu, or a percent threshold with `upper_threshold: .9`, `lower_std: 10`) and dark tissue (`upper_threshold: .15`).
  - It has a morphological `MorphologyModule.removeFatlikeTissue` step (`kernel_size: 10`, `max_keep_size: 1000`, `fat_cell_size: 64`).
  - It also has texture modules (GLCM via `LocalTextureEstimationModule`), RGB histograms, brightness/contrast, stain deconvolution, and trainable classifiers by example or pixel-wise RGB.
  — [HistoQC wiki](https://github.com/choosehappy/HistoQC/wiki); [HistoQC config_v2.1.ini](https://raw.githubusercontent.com/choosehappy/HistoQC/master/histoqc/config/config_v2.1.ini)
- Known failure mode: HistoQC "tends to identify the region with relatively less dense tissue as fat" and has trouble separating foreground from greyish background, for example under air bubbles or coverslip artefacts. — [Efficient QC of WSIs with human-in-the-loop training, arXiv 2409.19587](https://arxiv.org/pdf/2409.19587)

### Inferences
- **Tissue fill fraction** (non-white tissue pixels / tissue-region area at about 1.25-2.5x) should separate the three cleanly in non-steatotic tissue. Liver is near-solid apart from sinusoids and vessels. Lung is mostly air with thin septa. Adipose is mostly empty with only thin membranes. This is inferred from the sizes above, not measured in a cited study.
- **White-space size distribution:**
  - Lung spaces in mouse are about 20-45 um across, irregular, interconnected, and bounded by septa only a few um thick.
  - Adipocyte spaces are larger (often 50-100+ um) and closed polygons with very thin membranes.
  - Macrovesicular steatosis droplets are round and surrounded by dense hepatocyte cytoplasm.
  So the separating features are (a) the thickness and stain intensity of the material between spaces (septum or membrane vs hepatocyte cords) and (b) whether spaces are closed and round. Space size alone is not enough. This is an inference from the cited dimensions.
- Severe macrovesicular steatosis can mimic adipose at thumbnail scale. The HistoQC "less dense tissue = fat" failure above shows that a naive fat filter would delete steatotic liver. Any adipose mask for a steatosis pipeline should therefore require low inter-space eosin mass and large contiguous extent, not just white-space content.
- Colour: liver cytoplasm is strongly and uniformly eosinophilic (cited above). After colour deconvolution, a high mean eosin OD with low variance over a tile is a plausible liver signature. Lymph node (hematoxylin-dominant) and pancreas (more basophilic acinar cytoplasm) would show lower eosin/hematoxylin ratios. This is inferred and not benchmarked in a source I found.

### Gaps
- I found no published study that benchmarks classical features (fill fraction, LBP, Haralick) specifically for liver vs lung vs adipose on liver WSIs, and no numbers for lung tissue fill fraction.
- I found no fetched source with quantitative cues for lymph node (lymphocyte nuclear density or size of about 7 um), pancreas (acini, zymogen granules, basophilia), gallbladder (columnar mucosa) or skeletal muscle/diaphragm (striated, elongated fibres, peripheral nuclei, strongly eosinophilic). These are standard histology but uncited here.
- The source for the mouse alveolar diameter figures was not confirmed in full text.

## Q2. Which published tools/classifiers do multi-tissue or "is this liver" classification on H&E, and with what accuracy?

### Takeaway
There are supervised organ classifiers with high reported accuracy in rodents:
- HistoNet: 46 rat tissues, 94.7-98.3% accuracy.
- MMO-Net: 7 rat organs including liver, AUROC 0.99-1.0, Dice at least 0.9 for most organs, segmentation masks on multi-organ slides.

A human TCGA/CPTAC thumbnail organ-of-origin classifier that includes liver gets 90% balanced accuracy on 5 classes but only 62% on a realistic 14-class external cohort. Classical texture (Kather) gives about 87% on 8 classes. HistoQC is QC and artefact detection, not organ classification, and it underperforms deep QC tools on artefacts.

### Cited Findings
- **HistoNet** (Hoefling et al., Novartis, Toxicol Pathol 2021):
  - Trained on 1,690 H&E slides of rat tissue from 6 preclinical toxicology studies, annotated into 46 tissue classes.
  - Accuracy of 94.7-98.3% on normal rat tissues.
  - Tried VGG-16, Inception-V3 and ResNet-50 at multiple magnifications. Reliability improved at lower magnification because of greater context, except for small tissues that need higher magnification.
  - Transferred to non-human primate and minipig with minimal retraining.
  — [Toxicol Pathol, doi:10.1177/0192623321993425](https://doi.org/10.1177/0192623321993425); [summary in review, PMC8609289](https://pmc.ncbi.nlm.nih.gov/articles/PMC8609289/)
- **MMO-Net** (Multi-Magnification Organ Network, J Pathol Inform 2022):
  - A multi-magnification CNN tested on 320 rat WSIs from 3 CROs.
  - Detects and segments 7 organs (liver, kidney, thyroid, parathyroid, urinary bladder, salivary gland, mandibular lymph node), with and without lesions.
  - AUROC 0.99-1.0 for all organs. Dice at least 0.9 except parathyroid (0.73).
  - Validated between and within CROs. Proposed both as WSI-metadata QC and as an organ-masking preprocessing step for organ-specific AI.
  - Dataset is on Synapse.
  — [PubMed 36268069](https://pubmed.ncbi.nlm.nih.gov/36268069/); [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2153353922007209); [Synapse dataset syn30282632](https://www.synapse.org/Synapse:syn30282632/datasets/)
- **Organ-of-origin from thumbnails** (Aswolinskiy et al., PAICON, J Pathol Inform 2026):
  - ConvNeXt-Small (ImageNet-pretrained) on whole-slide thumbnails (coarsest pyramid level, at least 1024 px side).
  - 14 classes including Liver, Lung, Pancreas and Other. Trained on 16,624 TCGA + CPTAC slides.
  - 90% balanced accuracy on the PAIP cohort (5 classes, 2,857 slides).
  - 62% on the VML cohort (14 classes, 12,348 slides): 67% on primary tumours, 39% on biopsies. 74% on the 53% of slides with confidence of at least 0.8.
  - Runtime 0.2 s per image on an NVIDIA L4 GPU, 1.4 s on CPU.
  — [PMC13194538](https://pmc.ncbi.nlm.nih.gov/articles/PMC13194538/)
- A patch classifier over 32 TCGA cancer types (more than 270K patches from 8,736 slides) reported over 82% accuracy. This comes from a search snippet; the paper is a cell-morphology-aware network. — [arXiv 2407.08625](https://arxiv.org/html/2407.08625v1)
- **Classical texture baseline:** 87.4% for 8 tissue classes including adipose and background (Kather 2016, details under Q1). — [Sci Rep 2016](https://www.nature.com/articles/srep27988)
- **HistoQC:**
  - Open-source QC tool for pen marks, bubbles, blur and similar artefacts. It identified foreground correctly in over 95% of WSIs, and kidney-biopsy reviewer agreement aided by HistoQC was Gwet's AC1 0.79-0.93.
  - On 5 artefact types, the deep-learning SlideQC averaged sensitivity/specificity/F1 of 0.93/0.99/0.93. HistoQC averaged 0.65/0.79/0.54.
  - It has no organ-classification module.
  — [HistoQC paper (ResearchGate)](https://www.researchgate.net/publication/332459352_HistoQC_An_Open-Source_Quality_Control_Tool_for_Digital_Pathology_Slides); [kidney biopsy HistoQC study](https://www.researchgate.net/publication/347270876_Assessment_of_a_computerized_quantitative_quality_control_tool_for_whole_slide_images_of_kidney_biopsies); [SlideQC abstract, Cancer Res 2023](https://aacrjournals.org/cancerres/article/83/7_Supplement/5442/724810/Abstract-5442-SlideQC-An-AI-based-tool-for); [HistoQC wiki](https://github.com/choosehappy/HistoQC/wiki)
- **Foundation and vision-language models:**
  - CONCH was trained on about 1.17M image-caption pairs. It beats PLIP, BiomedCLIP and OpenAI CLIP zero-shot, for example 90.7% on NSCLC subtyping and 90.2% on RCC subtyping.
  - The authors note it still performs poorly on zero-shot tasks with many classes or rare diseases.
  - I found no reported zero-shot organ or "is liver" benchmark.
  — [Lu et al., Nat Med 2024, PMC11384335](https://pmc.ncbi.nlm.nih.gov/articles/PMC11384335/)
- Zero-shot tissue segmentation from foundation models is an active area ("Mixture of Local-to-Global Experts"), but I did not retrieve its metrics. — [PubMed 42340907](https://pubmed.ncbi.nlm.nih.gov/42340907/)

### Inferences
- For a mouse liver pipeline, a small supervised tile classifier will probably beat zero-shot. Options are a handful of labelled tiles per contaminant class with classical features plus an SVM (Kather-style), or frozen foundation-model embeddings plus a linear probe. HistoNet and MMO-Net show that low-magnification context is what makes organ identity easy. The weaker results of the human thumbnail model on biopsies (39%) suggest small fragments are the hard case, which matches small slivers of diaphragm or lymph node on a liver section.
- MMO-Net's mandibular lymph node class and HistoNet's 46 classes show lymph node vs liver is learnable. However, neither model is public as a mouse-liver "non-liver mask" tool, and both were built on rat tissue.

### Gaps
- I found no published classifier aimed specifically at "liver vs everything else" for mouse liver WSIs, and no per-class confusion figures (liver vs pancreas, for example) in any of the papers above.
- I found no public weights for HistoNet or MMO-Net (only the MMO-Net dataset on Synapse).
- I found no benchmark of foundation-model linear probes for organ identity.

## Q3. In mouse toxicologic pathology, how common are multiple organs on one slide, and what automated organ segmentation exists?

### Takeaway
Putting several organs on one slide is routine. Rodent IND-enabling studies sample about 60 tissues per animal, RITA/NACAD guidance explicitly endorses combining tissues per cassette, and example protocols put liver with spleen, pancreas and kidney. Mouse liver sampling also deliberately includes the gallbladder in the median lobe section. Automated organ segmentation for such slides exists (MMO-Net for rat, segmentation masks) alongside organ classification (HistoNet, 46 rat tissues), and the toxicologic pathology literature names organ identification as a necessary preprocessing step.

### Cited Findings
- A standard IND-enabling rodent study has about 60 tissues for each of 80-100 animals. — [Deep learning in toxicologic histopathology review, PMC8609289](https://pmc.ncbi.nlm.nih.gov/articles/PMC8609289/)
- "Multiple organs often appear on the same whole slide image" in toxicological digital pathology, which makes organ identification "a fundamental and non-trivial step." — [MMO-Net, PubMed 36268069](https://pubmed.ncbi.nlm.nih.gov/36268069/)
- RITA/NACAD revised trimming guides say the number of cassettes and blocks "can be considerably reduced by combining a few tissues and organs in one cassette."
  - Mouse liver: left lateral lobe (one section from hilus to periphery) plus median lobe, with one section to include the gall bladder.
  — [NIEHS-hosted Revised guides for organ sampling and trimming in rats and mice, Part 1](https://www.niehs.nih.gov/sites/default/files/research/atniehs/labs/assets/docs/q_z/revised_guides_for_organ_sampling_and_trimming_in_rats_and_mice_508.pdf)
- Example protocol: first cassette contains liver, spleen, pancreas and kidney. Tissues of similar density (heart, liver, spleen, kidney) are combined because they cut well together. — [MMPC protocol](https://www.mmpc.org/shared/document.aspx?id=132&docType=Protocol); [Rutgers necropsy and sampling procedures](https://research.rutgers.edu/sites/default/files/2022-02/Necropsy%20and%20Sampling%20Procedures%20in%20Rodents.pdf)
- Automated organ handling in rodent toxicologic pathology:
  - MMO-Net (rat, 7 organs, segmentation masks, AUROC 0.99-1.0) — [PubMed](https://pubmed.ncbi.nlm.nih.gov/36268069/)
  - HistoNet (rat, 46 tissues, 94.7-98.3%) — [Toxicol Pathol 2021](https://doi.org/10.1177/0192623321993425)
  - A 97.8% Dice for segmenting splenic compartments directly from H&E was reported in the toxicologic DL review. — [PMC8609289](https://pmc.ncbi.nlm.nih.gov/articles/PMC8609289/)
- A USPTO patent titled "Organ identification using AI" exists. I did not read its contents. — [USPTO 12711789](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12711789)

### Inferences
- For mouse liver slides from tox-style or core-facility workflows, expect gallbladder, plus pancreas, spleen, kidney, diaphragm or lymph node fragments if cassettes were shared. A per-slide organ mask is therefore needed before any per-liver-area metric (steatosis %). Without it, adipose or pancreas can inflate or deflate the denominator.
- Liver is the dominant tissue by area on a liver-focused slide. A practical pipeline would be a low-magnification connected-component split followed by per-component classification of liver vs other (MMO-Net-style). This is cheaper than per-tile classification across the whole slide.

### Gaps
- I found no quantitative survey of how often mouse (as opposed to rat) toxicology or research liver slides carry other organs.
- I found no mouse-specific multi-organ segmentation model with reported accuracy. The cited models are rat-trained, although HistoNet transferred across species with minimal retraining.
- The review I fetched does not state outright that liver is the most frequently analysed organ in toxicologic DL. A search snippet claimed so, but the fetched text did not confirm it.

Software | Measures | Slides it needs | Tested on | Agreement with pathologists for steatosis | Run on our slides
This study | Steatosis area, with every region outlined | H&E | Mouse, 36 held-out fields | Dice 0.79 (0.88 in fields with at least 5% steatosis); r = 0.98 for steatosis area, driven by seven fields with at least 5% steatosis | Yes
Liver-Quant (Farzi 2025) | Steatosis area; collagen area | H&E; collagen stains | Human, 414 and 109 slides | ρ = 0.92 with pathologist scores | Yes, open source (Fig. 3)
QuPath-type pixel classifier (Lee 2026) | Steatosis, vessel and inflammation area | H&E | Mouse MASH diet and control | Steatosis area rises with NAS | Yes, our own version of the method (Fig. 3)
PathAI [15] | Area of steatosis, inflammation and ballooning; fibrosis stage | H&E and trichrome | Human biopsies, STELLAR and ATLAS trials | ρ = 0.60, steatosis area against steatosis grade | No. Company software, code not public
AIM-MASH [10, 22], made by PathAI | Grades for steatosis, inflammation and ballooning; fibrosis stage | H&E and trichrome | Human trial biopsies | 0.74 with the consensus grade (single pathologists, 0.69) | No. Company software, code not public
qFibrosis [23, 24] | Collagen fibres; steatosis by a related score (qSteatosis) | Unstained sections, imaged by SHG/TPEF microscopy | Human trial biopsies | Not given in the abstracts | No. Cannot use H&E slides
FibroNest [25, 26] | Collagen fibres only | Sirius red | Human liver microtissues; FAT-NASH mice | Does not measure steatosis | No. Suits the fibrosis figures
Aiforia model (Mairinoja 2023) | Area of large- and small-droplet steatosis | H&E | Mouse, 20 test slides | r = 0.94 and 0.82 with two pathologists (large droplets) | No. Company cloud platform

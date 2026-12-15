# Round r10_vessel_model: classify the objects a U-Net called fat

Mouse liver, H&E, 512 x 512 px tiles at 0.495 µm/px (one tile = 254 µm; one
hepatocyte = 20–30 µm = 40–60 px in the tile, 60–90 px in the image). These are
training tiles. The U-Net (trained without this tile's staining batch) called
fat on each numbered object. Most numbered objects are NOT in the current
label (the label is blue); some ARE in the label but have vessel signs (red
cells nearby, or attached to a large white space).

Your job: say what each numbered object really is.

## What you get, per tile (in KIT/)

* `<tile_id>.png` — left: the H&E at 1.5x, nothing drawn. Right: the same tile,
  current label filled blue, each object to classify outlined in YELLOW with
  its number on a black tag.
* `<tile_id>.json` — the object list: n, in_label, area_um2, ery_frac (red
  cells in a ring around it), lumen_um2 (size of the white space it touches;
  over ~3000 µm² is a vessel-sized space). Use the image first; the numbers
  are hints, not answers.

## Verdicts (one per numbered object)

* `fat_macro` — a macrovesicular lipid droplet: sharp-edged, round or oval,
  optically EMPTY white vacuole INSIDE a hepatocyte, with a thin rim of
  cytoplasm; nucleus pushed to a crescent at the edge (large droplet) or
  central with one or a few discrete vacuoles (small droplet). Fused droplets
  count. Droplets cut by the tile edge count.
* `vessel` — vessel lumen, sinusoid, portal space, bile duct lumen: lined by
  flat endothelial nuclei, red cells or pink plasma/fibrin inside or at the
  edge, collagen ring, continuous with other spaces, often elongated or larger
  than a cell, sits BETWEEN hepatocyte plates rather than inside a cell.
* `fat_micro` — microvesicular steatosis: a cell full of foamy cytoplasm made of
  many tiny, uncountable vesicles, nucleus central. If the outlined object is
  part of such foam (not one discrete countable droplet), it is `fat_micro`.
  A discrete droplet sitting among foamy cells is still `fat_macro`.
* `clearing` — cytoplasmic clearing (glycogen, hydropic change, ballooning):
  ragged/lacy edge, strands of cytoplasm crossing it, pale grey not white,
  nucleus stays central in a swollen pale cell.
* Some tiles are pale or greyish overall (stain or scan): droplets may look grey rather
  than white there. Judge them by shape and rim, not brightness.
* `artifact` — tear, crack, fold, tissue edge, bubble, out-of-focus.
* `nonliver` — adipose, lung alveoli, lymphoid tissue.
* `unsure` — you genuinely cannot tell. Use it rather than guess, not as a default.

Read the rim, not the hole. A droplet has hepatocyte cytoplasm all round it;
a vessel has endothelium, red cells, collagen. CCl4 tiles (batch
2026-04-20_CCl4_HE) have essentially no steatosis, so expect vessels and
clearing there, but judge each object on its own.

## Output

For each tile, append ONE line of JSON to your verdict file (path given in
your task), exactly:

{"tile_id": "...", "reviewer_id": "model:claude-opus-5.5/<agent>", "round": "r10_vessel_model", "objects": [{"n": 1, "verdict": "vessel"}, {"n": 2, "verdict": "fat_macro"}], "confidence": 2, "notes": "short, optional"}

Every numbered object gets a verdict. confidence: 3 every call clear; 2 most
clear; 1 mostly guesses. Do not skip tiles.

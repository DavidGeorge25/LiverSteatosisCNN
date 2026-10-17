# Reviewer protocol: correcting the fat label on one H&E tile

For pathologists and for model reviewers alike. Paste this whole file into a
reviewer prompt. Mouse liver, H&E, 512 x 512 px tiles at 0.495 µm/px (one
tile = 254 µm across; one hepatocyte = 20–30 µm = 40–60 px).

## 1. What the label is, and is not

The label marks **macrovesicular lipid droplets**: sharp-edged, round,
optically EMPTY white vacuoles inside hepatocytes (lipid dissolves out in
processing). Both large-droplet (fills the cell, nucleus pushed to a crescent
at the edge) and small-droplet (one or a few discrete vacuoles smaller than
half the cell, nucleus central) count. Fused droplets count.

Size floor: about **7 µm across ≈ 14 tile px** (40 µm²). Smaller white specks
(**yellow** outlines) are out of scope: do not call them, unless one is
plainly part of a droplet the label should hold.

NOT fat (must not be in the label):

| looks like | how to tell it from a droplet |
| --- | --- |
| **vessel / sinusoid / portal space** | lined by flat endothelial nuclei (several, evenly spaced on the wall), red cells or pink plasma/fibrin inside, collagen ring, continuous with other spaces, bile duct or artery nearby; often larger than a cell or elongated |
| **cytoplasmic clearing** (glycogen, hydropic change, ballooning, microvesicular "foam") | ragged/lacy edge, wisps or strands of cytoplasm crossing it, pale-grey not white, nucleus stays CENTRAL in a swollen pale cell; cell-shaped rather than round |
| **artifact** | tear or crack (sharp straight/angular edges, crosses cell borders), fold, tissue edge, bubble, out-of-focus area |
| **nonliver** | adipose (huge thin-walled polygons), lung, lymph node |

The single most useful cue: **read the rim, not the hole.** A droplet has a
thin rim of hepatocyte cytoplasm and at most one crescent nucleus against it.
A vessel has endothelium, red cells, collagen. Clearing has strands.

CCl4 tiles (batch `2026-04-20_CCl4_HE`) are from a model with essentially no
steatosis: expect almost everything the teacher accepted there to be vessel
or clearing — but judge each object on its own; true droplets do occur.

## 2. What you get, per tile (`KIT/<tile_id>/`)

* `raw.png` — the tile at 2x, nothing drawn on it. Rulers = tile px (0–512).
* `overlay.png` — **blue fill = the current label.** Outlines, by what the
  teacher said:
  **blue** accepted (in label) · **magenta** contested (droplet-sized, some
  of the 9 detector settings voted fat, not enough) · **orange** rejected on
  shape · **red** rejected as a space (too large / red cells / lumen) ·
  **yellow** small, out of scope. Numbers are object ids.
* `q1.png`–`q4.png` (dense tiles) — overlapping quadrants at 3x, every id
  numbered, rulers still in TILE px. On dense tiles blue droplets carry their
  ids only here.
* `candidates.txt` — one line per id: class, reason, area µm², diameter,
  centroid x y, vote fraction, circularity, solidity, eccentricity, B = on
  the tile border. For looking ids up, not for reading end to end.
* `draft.json` — your correction, pre-filled with the tile id.

## 3. What to do

Look at `raw.png` first, then the overlay (and quadrants). Record only
DISAGREEMENTS — anything you do not mention is taken as agreement with the
current label.

1. **Blue that is not fat** → object verdict `vessel`, `clearing`,
   `artifact` or `nonliver`. This removes the whole object.
2. **Outlined but not blue, and it is a droplet** → object verdict
   `fat_macro`. Typical: droplets cut by the tile edge (orange/magenta,
   marked B), fused clusters rejected on shape, pale droplets with a split
   vote.
3. **A droplet with no outline at all, or blue that covers only part of
   one** → region `add` / `fat_macro` with a polygon around it, in tile px
   read off the rulers. 4–8 vertices are enough: the polygon is snapped to
   the white pixels inside it.
4. **Blue spilling onto non-fat that no single id covers** (e.g. a lumen
   merged with a droplet) → region `remove` with a polygon; removes exactly
   the polygon.
5. A fused group the label holds correctly but as one blob → `fat_macro`
   with `"split": true` (label unchanged; flags it for the splitter).
6. Genuinely cannot tell → `unsure` (label unchanged, weight lowered). Use
   it rather than guessing, but not as a default.
7. Tile calls (optional; omit a key rather than guess):
   `quality` ok | blurry | fold | edge | nonliver | unusable;
   `micro` none | focal | diffuse (foamy microvesicular cells present);
   `macro_large_present`, `macro_small_present` yes | no.
8. `param_overrides` — ONLY when the boundaries are systematically wrong
   across the whole tile (e.g. a pale stain where every droplet is
   under-filled: `{"white_threshold": 200}`; default centre is 210). It
   re-runs the detector and **renumbers every id**; rerender, then use the
   ids in `candidates_overrides.txt`. Rarely needed.

Priorities when time is short: (1) false positives in blue, (2) large missed
droplets, (3) edge-clipped droplets, (4) everything else. Do not try to
perfect every rim pixel — the boundaries come from the detector.

## 4. Iterate (at most 3 passes)

    python -m mashpath.hitl.review_kit rerender --draft KIT/<tile>/draft.json

writes `KIT/<tile>/after.png`: the refined label filled blue, **green
outline = added** relative to the teacher, **magenta outline = removed**,
and prints the fat % before → after. Check that every change is what you
meant (a polygon in the wrong place shows up immediately). Add `--quadrants`
for 3x views of the result.

Stop when the label is right, or after 3 passes, whichever is first. Set
`iterations` to the number of passes, `label_ok` to `true` if you would
sign off the result, `false` if errors remain you could not fix (say what in
`notes`).

`confidence`: **3** every call clear; **2** most calls clear, a few
judgment calls; **1** poor image or mostly guesses.

## 5. Submit

    python -m mashpath.hitl.review_kit validate KIT/<tile>/draft.json
    python -m mashpath.hitl.review_kit submit --draft KIT/<tile>/draft.json \
        --round <round> --reviewer model:<model>/<agent-id>

`submit` fills `teacher_said` from the enumeration, stamps the time and
appends to `outputs/hitl/rounds/<round>/<reviewer>.jsonl`. Re-submitting a
tile supersedes your earlier record; nothing is edited in place.

## 6. The draft, exactly

```json
{
  "tile_id": "R25-264-30__tile_x018432_y012800",
  "reviewer_id": "model:claude-opus-5.5/agent07",
  "round": "r1_model",
  "teacher": "v4",
  "objects": [
    {"object_id": 3,  "verdict": "fat_macro"},
    {"object_id": 17, "verdict": "fat_macro"},
    {"object_id": 41, "verdict": "vessel"},
    {"object_id": 52, "verdict": "clearing"},
    {"object_id": 88, "verdict": "fat_macro", "split": true},
    {"object_id": 90, "verdict": "unsure"}
  ],
  "regions": [
    {"op": "add",    "cls": "fat_macro", "polygon": [[212, 30], [240, 26], [258, 40], [250, 58], [222, 60]]},
    {"op": "remove", "cls": "fat_macro", "polygon": [[400, 300], [430, 300], [430, 330], [400, 330]]}
  ],
  "tile_calls": {"quality": "ok", "micro": "focal", "macro_large_present": "yes"},
  "param_overrides": {},
  "label_ok": true,
  "confidence": 2,
  "iterations": 2,
  "notes": "edge droplets 3, 17 recovered; 41 has endothelium and red cells"
}
```

`verdict` ∈ fat_macro, fat_micro, vessel, clearing, artifact, nonliver,
unsure. `fat_micro` = the object is microvesicular foam (removed from the
macro label, recorded for the subtype analysis). Region `cls` ∈ fat_macro,
fat_micro (an `add`/`fat_micro` region marks a foamy area without changing
the label). Coordinates are `[x, y]` tile px, origin top-left.

# Which slide is which mouse

`slides_to_label.csv` is every liver slide we have measured: 259 slides, nine
accessions. One row per slide.

Filled in already:

| Column | What it is |
|---|---|
| `accession` | the pathology accession, from the file name |
| `slide` | the file name |
| `staining_batch` | the folder it was stained and scanned in |
| `scanned` | the date on the scanner |
| `label_text` | what is printed on the slide label, read off the scan |
| `mouse_on_label`, `section_on_label` | the mouse and section read out of that label |
| `steatosis_area_pct` | our measurement: fat as a % of the tissue on the whole slide |
| `tissue_mm2`, `fields` | how much tissue was measured |

To fill in:

| Column | What to write |
|---|---|
| `study` | the experiment the mouse belongs to, as it should read on a figure, e.g. `TN-MASH`, `FAT-MASH`, `CCl4 on chow` |
| `group` | the arm, e.g. `Vehicle`, `EVT0185`, `Semaglutide`, `GDF15` |
| `animal_id` | the mouse number in your own records, if it is not the one on the label |
| `notes` | anything odd about the section |

Leave a row blank if the slide is not part of one of these studies; blank rows are
skipped, not guessed.

The label carries the numbers the lab uses, and they are already pulled out into
`mouse_on_label`: `R26-122 / -10 / 79` is mouse 79, `R25-151 / 36 / LIV S9-4` is
mouse 9, section 4, `R22-063 / 10 / GDF15 KO-10` is GDF15 knockout mouse 10. Several
accessions are a few mice cut many times, so the group only has to be written once
per mouse.

`accessions.csv` is the same thing one row per accession, if it is easier to say
"this whole batch was study X" and leave the rest.

Nothing else is needed to draw the figures: the slides are already measured. Where we
do not have the slides at all, say so against that study and we will arrange the
transfer to the cluster.

See `docs/MOUSE_MODEL_COMPARISON.md` for what the comparison will be and what each
paper published.

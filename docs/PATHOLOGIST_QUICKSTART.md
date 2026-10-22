# Correcting fat labels: a one-page guide

Thank you for doing this. It takes two minutes to read, and nothing technical
is needed.

## What you are looking at

A program has outlined every white object in each field of mouse liver
(H&E, 512 × 512 pixels at full scan resolution, about 250 µm across) and
decided which ones are **fat droplets**. A model learns from those decisions.
Where the program is wrong, the model learns its mistakes, and **your
corrections are how they get fixed.**

- **Filled yellow**: the program called it a fat droplet.
- **Dashed blue**: it looked at the object and said no.
- **Dashed red**: it called it a vessel.
- **Dotted cyan**: too small, or microvesicular.

## What we are asking

For each field, **fix what is wrong, then press Enter.** If nothing is
wrong, just press Enter. That counts and is useful.

| to do this | do this |
| --- | --- |
| mark an outline as a fat droplet / not a droplet | **click it** (each click cycles the class) |
| set the class directly | hover over it, then press **1** fat droplet · **2** microvesicular · **3** vessel / sinusoid · **4** clearing / ballooning · **5** artifact · **6** not liver · **7** unsure |
| undo your change to one outline | hover + **0** |
| a fused cluster: right call, wrong outline | hover + **S** |
| add a droplet nobody outlined | **A**, then click points around it (or drag a lasso), **Enter** to close |
| remove a slab of false fat | **E**, then draw around it the same way |
| see the tissue without any outlines | hold **Space** (**O** cycles all / fat only / off) |
| zoom / pan | scroll / drag · **Z** = native pixels · **0** = fit |
| undo | **⌘Z** / **Ctrl+Z** |

**Field calls** (only when relevant; leave blank otherwise):
microvesicular change **M** (none / focal / diffuse), large-droplet macro
present **L**, small-droplet macro present **K**, image quality **Q**
(blurry, fold, edge, not liver, unusable). **C** sets your confidence (1–3).
**W** means "the label is still wrong and I could not fix it", for example a
field too crowded to correct. **N** writes a note.

### Definitions we use

- **Fat droplet (macrovesicular, including small-droplet):** a sharply
  bounded, round, optically empty vacuole. Large-droplet if it is more than
  about half the cell and displaces the nucleus.
- **Microvesicular:** foamy cytoplasm of many tiny droplets around a central
  nucleus. Mark the field with **M**. Individual micro-droplets do not need
  outlining.
- **Not fat:** vessel lumens, sinusoids, portal spaces (often with
  erythrocytes or endothelium), cytoplasmic clearing (glycogen, hydropic
  change, ballooning), tears, folds and bubbles.

**Please use "unsure" (7) freely.** An honest "cannot tell" is information.
A forced guess is noise.

## Practical notes

- The link you were sent carries your **reviewer number**; the start page
  shows it pre-selected. If it ever asks for one, use the number in the email.
  Type your initials (the same ones every time) and press Start.
- **Your progress saves itself** every time you move to the next field. You
  can stop whenever you like. To continue, open the same link and type the
  same initials: it resumes at the first field you have not done.
- If the page says **"saved in browser"** rather than "saved ✓", nobody is
  collecting your work automatically. Press **Download my results** at the
  end (and now and then), and email the file back (two files if you did the
  A/B comparisons: `...jsonl` and `...prefs.jsonl`).
- Some fields appear for every reviewer, and a few reappear in later rounds.
  That is deliberate: it measures how reproducible the task is. It is not a
  test of you. Just answer each field as you find it.
- There is an optional **A/B** mode: two labels for the same field, side by
  side. Press **1** if A is better, **2** if B is better, **3** if they are
  equally good, **4** if both are wrong. About 5 seconds each.
- Expect about **one minute per field** on average. Empty fields are faster.
  A session is about 80–110 fields, roughly 1.5–2 hours. The page shows your
  pace and the time remaining.
- Press **?** at any time for the full shortcut list.

## What happens to your answers

Your corrections replace the program's labels on the fields you reviewed and
fine-tune the model. Where reviewers disagree, the model is told those pixels
are uncertain rather than being forced to pick a side. A set of fields seen
by every reviewer becomes the reference that the model's accuracy is measured
against. That is the first real accuracy measurement this project will have.
Nothing is used to assess any reviewer, and no result attributes a call to a
named person.

If anything looks wrong (images, outlines or the tool itself), stop and email
David George, davidg1091620@gmail.com. A problem found in the first ten
minutes is much cheaper than one found at the end.

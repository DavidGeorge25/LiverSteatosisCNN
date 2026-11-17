# Correcting fat labels: a one-page guide

Thank you for doing this. It takes two minutes to read, and nothing technical
is needed. The page itself starts with a three-minute practice that shows you
everything below on fields that do not count.

## What you are looking at

A program has outlined every white object in each field of mouse liver
(H&E, about 250 µm across, full scan resolution) and decided which ones are
**fat droplets**. A model learns from those decisions. Where the program is
wrong, the model learns its mistakes, and **your corrections are how they get
fixed.**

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
- **Not liver:** lung, adipose tissue, lymph node on the same glass. Press
  **Q** and choose *nonliver* for the whole field.

**Please use "unsure" (7) freely.** An honest "cannot tell" is information.
A forced guess is noise.

## Practical notes

- Open the link you were sent, type your initials (the same ones every time)
  and press **Start with a 3-minute practice**. The practice is four fields
  that walk you through the four things you will do. Nothing from it is saved.
- **Your progress saves itself** every time you move to the next field. You
  can stop whenever you like, in the middle of a field if you need to. To
  continue, open the same link and type the same initials: it resumes at the
  first field you have not done.
- If the page says **"saved in browser"** rather than "saved ✓", nobody is
  collecting your work automatically. Press **Download my results** at the
  end (and now and then), and email the file back.
- About **50 fields**, about **one minute each** on average; empty fields take
  ten seconds. Under an hour in total. The page shows your pace and the time
  remaining.
- Some fields will come back in a later round. That is deliberate: it
  measures how reproducible the task is. It is not a test of you. Just answer
  each field as you find it.
- Press **?** at any time for the full shortcut list.

## What happens to your answers

Your corrections replace the program's labels on the fields you reviewed and
retrain the model. A set of your fields is held back from training and
becomes the reference the model's accuracy is measured against, round after
round. That is the first real accuracy measurement this project will have,
and it is what tells us when the model is good enough to stop asking you.
Nothing is used to assess you, and no result attributes a call to a named
person.

If anything looks wrong (images, outlines or the tool itself), stop and email
David George, davidg1091620@gmail.com. A problem found in the first ten
minutes is much cheaper than one found at the end.

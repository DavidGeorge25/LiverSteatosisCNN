# What the paper still needs, in order

State on 2026-11-28: figures 1–10 and S1–S3 drafted (`figures/paper/`), pathologist
round 1 graded (`PATHOLOGIST_ROUND1_RESULTS.md`). Ordered by what a reviewer would
reject the paper for first.

## 1. Pathologist round 2 (blocks the expert-loop claim)

- **Why:** round 1 has 24 answer-key fields from one reader and no measure of her
  own consistency. A reviewer's first question is "how close can anyone get to
  her?"; repeat reads answer it.
- **What:** `select` with `--reference-n 12 --reference-repeat 5`, and raise the
  negative quota (CCl₄ and chow fields): only 7 of her 46 work fields were
  fat-free, and fat-free tissue is where every arm failed.
- **Ask her in the brief:** where she draws macro vs microvesicular for isolated
  10–40 µm² objects. She split them about evenly (Fig 10A), and the paper has to
  state one definition.
- **Cost:** one ~70–90 min session.

## 2. One definition of "macro fat", stated and applied everywhere

- The teacher uses a 40 µm² floor; she has none. Either adopt her calls (the
  corrector arm) or keep the floor and report her agreement under it. Decide
  after round 2, then re-run every figure under that one definition.

## 3. A shipped model

- The corrector arm (`r7_corr`) is the one that moves the students toward her
  (+0.030 [+0.012, +0.052], each seed clearing zero). It fails the CCl₄ gate
  at the default output; `mashpath.hitl.floorcal` sets its output on CCl₄ alone.
  If it passes there, train one model on all batches with that recipe for the
  whole-slide census; the eight folds stay as the evidence.

## 4. Whole-slide census for every figure that uses a sample

- Fig 3 uses 60-tile surveys (±1.3 pp on fatty slides, Fig 5D). With the shipped
  model, run `mashpath.viewer.precompute` on all 259 slides on Fir and redraw
  Figs 3, 4 and 8 from full-slide values. Needs the slides on Fir (they are not
  on the laptop).

## 5. Wider Liver-Quant comparison

- Fig 9 rests on 3 + 3 slides. Run both detectors on all 51 R25-264 / CCl₄
  slides (or the whole cohort) with the same tiles.

## 6. Writing

- Methods: teacher (rule set, ensemble, tuning on CCl₄), students (LOBO, recipe),
  loop (app, corrector, protocol and its deviations), statistics (slide
  bootstrap, pre-registered endpoints).
- Every model-reviewed number stays labelled as such; the pathologist's numbers
  replace them wherever she has read the same thing.

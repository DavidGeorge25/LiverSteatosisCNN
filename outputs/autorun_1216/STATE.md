# Autonomous model search, 2026-12-16 → 12-17 (read this first)

Goal: best steatosis model vs the pathologist, all compute on Fir.
Protocol: docs/VESSEL_ROUND_PROTOCOL.md, section "Autonomous search".
Select on her 69 work fields (`--set work`); held-back 36 fields only for the final pick.

## Fir jobs (wave 1, submitted 2026-12-16 ~11:40 MST)
- r11ves train 11164617/18, grade (held-back) 11164619 → hitl/floorcal_r11; work grade 11169880
- regrade existing runs on work fields: 11169878 (15 runs) → hitl/floorcal_sel
- TTA4: 11169879 (r8_tta4, r8_s1_tta4, r8ens_tta4)
- r12micro build 11169881, train 11169882/83, grade 11169884
- r12add train 11169885/86, grade 11169887 (dataset_r12micro)
- r12addE train 11169888/89, grade 11169890
- r8_corr seeds 2,3: train 11169905/06, grade 11169907

## Compare (local, after `rsync -a fir:/scratch/davidg25/hitl/floorcal_sel/ outputs/hitl/floorcal_sel_fir/`)
    S=outputs/hitl/floorcal_sel_fir
    .venv/bin/python -m mashpath.hitl.arms --set work --base r8=$S/r8.pkl,$S/r8_s1.pkl --arm X=$S/X.pkl,$S/X_s1.pkl

## Log
- 11:40 wave 1 submitted (see above). Also r12addM (dataset_r11ves, plain recipe) 11170067/71, grade 11170072.
- 12:00 full-H100 queue ~2,300 deep: moved every pending job to MIG 2g.20gb slices, raised limits (train 6 h, grade 8 h). Jobs started within minutes.
- 12:10 wave 1b: r8bf48 (11170851/52, grade 11170853), r8c384 (11170854/55, grade 11170856) on dataset_r8corr.
- ~11:55 MST: existing-runs regrade (11169878) DONE on Fir → hitl/floorcal_sel has r8, r8_s1, r8ens, v4, v4_s1, r9lab(_s1), r9neg(_s1), r10rev(_s1), r10auto(_s1), r9negens, r10autoens. NOT yet pulled or analysed.
- ~13:20 MST: CLI session restarted (Wi-Fi drop). Then SSH to ALL Alliance clusters blocked from McMaster IP 130.113.109.153 (port 22 times out; fir:443 fine; github:22 fine) — likely an Alliance IP block. Fix: other network / hotspot, or wait. Fir jobs keep running.
- 15:50 EST: resumed in the desktop app. SSH config and key are fine here; port 22 to fir and fir-dtn still times out on campus Wi-Fi (github:22 open). Added `cluster/sel_pull.sh` (NEXT steps 2-5 in one command; tested on stand-in data only). Waiting for the user's `ssh fir` login.
- ~16:00 EST CORRECTION: not an IP block. Alliance has an open incident "Problem with login nodes" on Fir, Nibi, Narval, Rorqual, Trillium, Killarney, tamIA (https://status.alliancecan.ca/view_incident?incident=1812: "Access to login nodes is disrupted. We are investigating."). Times out on a hotspot too. Nothing to fix on our side; wait for it, then `ssh fir` + Duo. Whether running jobs are affected is not stated: check sacct first.

- 20:25 MST: Fir login back (login-node outage only; nothing was lost, no failures). NO wave-1 training had started: raising the limits to 5-8 h this morning left the jobs in partition gpubase_bygpu_b1 (max 3 h), so they could only backfill. Fixed with scontrol: builds 1g.10gb, training and grading 3g.40gb, r8bf48/r8c384 whole H100, all 2:55 h. First six jobs started within 90 s. `arm_submit.sh` defaults changed to match (folds need 25-40 min on a whole H100).
- Work-field grades of the existing runs pulled (sel_pull.sh). Pooled Dice, two seeds averaged: r8 .722, r9neg .714, r9lab .712 (fails the CCl4 gate), r10auto .647, v4 .628, r10rev .613. Same order as on the held-back fields, so the selection set is usable. CIs of r9neg and r9lab vs r8 include 0.
- Inference only: r8 seed ensemble .721 at the default rule, .733 at its best gated (t, a); with TTA4 .723 / .734; r9neg ensemble .717 / .739 (t 0.3, a 0). Best-of-grid values are optimistic. No meaningful gain over r8 yet; decide after wave 1.

- 22:20 MST: 24 training folds and both builds done, 0 failures (r8bf48 both seeds complete; r8c384_s0 4/8 done, 1 running; r8_corr_s2 4/8). A fold takes 17-33 min even on 3g, so training limits are now 1:20 and grading 1:10 to backfill sooner.
- Averaged candidates fixed in docs/VESSEL_ROUND_PROTOCOL.md before any wave-1 grade and queued with `cluster/ens_submit.sh`: r8bf48ens 11252453, mix4 11252454, r8c384ens 11252455, mix6 11252456, r8ens4 11252457, r11vesens 11252458, r12microens 11252459, r12addens 11252460, r12addEens 11252461, r12addMens 11252462. `sel_pull.sh` includes them.
- 00:24 EST: Fir login dropped (control socket gone; port 22 answers). Queued jobs carry on by themselves. Needs the user's `ssh fir` + Duo, then `bash cluster/sel_pull.sh`. A failed fold makes its averaged job never start (afterok): resubmit the fold, then the average.

- 2026-12-17 15:30 EST: login back, 0 failures. Graded: r8bf48, r11ves, r12micro, r8 seeds 2/3 and their averages. No arm beats r8. r11ves lost its held-back test too (.753/.740 vs .802/.782). r8 seeds 0-3 = .733/.712/.695/.676 on the work fields: seed noise is as big as the arm differences. Full numbers in docs/VESSEL_ROUND_PROTOCOL.md "Results so far, and wave 3". Intervals: `.venv/bin/python outputs/autorun_1216/seed_ci.py`.
- Wave 3 queued: r8cos (cosine step, 16 epochs, last weights, seeds 0-3): train 11373837-40, grade 11373841, average r8cosens4 11373842. Still running/queued from wave 1: r12add_s1, r8c384_s1 (moved to 3g), then r12addE / r12addM (Nice=20000, lowest value). r8c384ens, mix6 and r12 averages follow by dependency.

- 2026-12-17 15:50 EST: GOAL from the user: best model and best figures by Friday Dec 18; decide everything, only ask for the Fir login.
  - 1g.10gb slices are the fast lane (first epoch ~7 min while the cache fills, then ~4; a fold fits in 1:20, cosine in 1:50). Short limits backfill.
  - SMALL-DROPLET RULE found on the work fields (`floorcal.context_rule`, protocol section): +.02 to +.03 Dice for every candidate. Whole-slide code has it: `precompute --context 0.02 --context-threshold 0.3`, checkpoints joined with `+` are averaged.
  - Regrades with cut-offs down to 0.1: 11380119 (2-9) + 11382129 (1) = r8, r8_s1, r8_corr_s2, r8_corr_s3, r8ens, r8ens4, mix4, mix8, r9negens. floorcal SKIPS a run whose .pkl is already in the output folder: move it aside first (old ones are in hitl/floorcal_sel_before_lowt).
  - All-batch models for whole slides: final_r8 seeds 2,3 = 11380268; final_r8cos seeds 0-3 = 11380270. r12addE / r12addM cancelled.
  - Figures rebuilt after a critical review (grades removed, Fig 3 c by droplet size, e by fat level, short legends, Supplementary Figure 1 and Table 1, Fig 6 with the current model). Word v4 + figures + email are in ~/Downloads/AI-MASH_steatosis_2026-12-16/ and can be sent as they are (current model).

## NEXT (resume here)
0. If the winner changes the model: 36-field masks + fields36.csv columns, ccl4_slides.csv, 85 whole slides (precompute on Fir), Fig 6 masks and capture, then make_fig1-4,6,S1, make_tableS1, legends, fill_docx.py, email.
1. `bash cluster/sel_pull.sh` (needs `ssh fir` + Duo). Resubmit failed folds, then the average that depends on them (afterok).
2. r8cos seeds 0-3 against r8 seeds 0-3 (r8, r8_s1, r8_corr_s2, r8_corr_s3): mean, spread and bootstrap interval with seed_ci.py; then r8cosens4, r8c384, mix6, r12add.
3. Pick ONE candidate and its (t, a) on the work fields, write it in the protocol, then the single held-back test against r8 seeds 0/1 (four-seed mean beside it).
4. Report in plain words; update the email to Dr. Wang if the model changes (due Friday Dec 18).

## 19:10 EST Dec 17
- Graded with rule (t2 0.3 / 0.15): r8ens4 .738/.744, mix8 .743/.749, r12add pair .727, r12addens .731, r8cos_s0 .746/.753, r8cos_s1 .751/.757, r8cos2ens (early look, not a planned candidate) .752/.759. r8ens still .755/.758.
- Cosine seeds: each above every r8 single seed with the rule (r8 singles mean .731), and CCl4/chow false fat lower (.17-.19 vs .23-.27).
- Waiting on r8cos_s3 folds 3-8 -> graders 11373841 (four singles) + 11373842 (r8cosens4). Then apply the candidate rule as written (tie within .005 -> more r8-recipe seeds).
- final_r8 s3 and final_r8cos s0-3 (all-batch) running.

## 20:40 EST Dec 17: DONE with the model search
- Pick (protocol "The pick", commit 1ad5e48): r8ens + small-droplet rule t2 0.3. Cut-off moved to 20:20 (r8c384_s1 never started; it and mix6/r8c384ens cancelled).
- Held-back test, once: Dice up (pooled .792 -> .812, field +.007 [+.002,+.014]), missed 26.6 -> 21.1, wrong 14.0 -> 16.4 -> fails rule (a). **r8 stays; figures/docx v4 stay as they are.**
- Email in ~/Downloads/AI-MASH_steatosis_2026-12-16/ updated with this result (old copy in scratchpad email_before_final.txt). User sends it.
- No more training queued. Fir queue empty.

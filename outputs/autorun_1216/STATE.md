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

## NEXT (resume here)
0. Once `ssh -O check fir` works: `bash cluster/sel_pull.sh` does steps 2-5 and the finished part of 6 (r8_corr_s2/s3 are not in it).
1. `ssh -O check fir` (user must `ssh fir` + Duo if not).
2. `ssh fir 'sacct -u davidg25 -S 2026-12-16T11:00 -n -X -o JobID%20,JobName%16,State%12 | grep -vE "COMPLETED|RUNNING|PENDING"'` → resubmit any failures (bad-node list in arm_submit.sh; StarDist race fixed in gpu_check).
3. `rsync -a fir:/scratch/davidg25/hitl/floorcal_sel/ outputs/hitl/floorcal_sel_fir/`
4. Sanity check of the selection set: `arms --set work` for v4, r9lab, r9neg, r10rev, r10auto vs r8 — does the order match the held-back order (r8 > r9neg ≈ r9lab > r10auto ≈ r10rev)?
5. Inference candidates: `python -m mashpath.hitl.opgrid --cand r8=S/r8.pkl,S/r8_s1.pkl --cand r8ens=S/r8ens.pkl` (+ r8ens_tta4 when 11169879 lands).
6. As wave-1 arms land (r11ves, r12micro, r12add, r12addM, r12addE, r8bf48, r8c384, r8_corr_s2/s3) → `arms --set work`; pick wave 2 (combine winners; ensemble of best arm; 3–4 seed r8 ensemble).
7. Final: best candidate vs r8 ONCE on the held-back 36 (`arms` default set), record in docs/VESSEL_ROUND_PROTOCOL.md, report to user in plain words.

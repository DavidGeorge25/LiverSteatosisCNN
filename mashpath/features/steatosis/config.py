"""Steatosis detection parameters.

Kept in the feature that uses them; the shared sections (tissue, tiling, qc)
live in `mashpath.core.config`. In YAML this is the `fat:` block, unchanged
from before the restructure so every tuned config and every `config_used.yaml`
already on disk still loads.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FatConfig:
    """Fat droplet pseudo-labeling."""

    method: str = "fixed"  # "fixed" | "otsu"
    white_threshold: int = 200

    fill_holes: bool = True
    open_radius_px: int = 2
    close_radius_px: int = 2

    # Macrovesicular droplets ~5-50 um diameter -> area in um^2.
    min_area_um2: float = 20.0
    max_area_um2: float = 2000.0

    circularity_min: float = 0.65
    solidity_min: float = 0.85

    # Best-fit-ellipse eccentricity ceiling (0 = circle, 1 = line). Rejects
    # elongated vessel/sinusoidal lumens, which circularity does not catch:
    # circularity responds to boundary raggedness, not to elongation, so a
    # smooth 2.5:1 lumen scores ~0.87 and sails through. Macro class only --
    # the micro band is too small for a stable ellipse fit. 1.0 disables it.
    max_eccentricity: float = 0.80

    # Microvesicular steatosis: fine speckling below the macro min-area cutoff.
    include_microvesicular: bool = False
    micro_min_area_um2: float = 3.0
    micro_max_area_um2: float = 20.0
    micro_circularity_min: float = 0.5
    micro_solidity_min: float = 0.8

    # ---- splitting touching droplets ----------------------------------
    #
    # In dense regions adjacent droplets threshold into ONE white component.
    # That used only to inflate droplet size; since `max_eccentricity` arrived
    # it is worse than that -- a merged pair is elongated, so the pair is
    # rejected outright and its area is lost. It is most of the 6-7% signal
    # cost the eccentricity filter carries on severe slides, which is exactly
    # backwards: the filter exists to remove vessel lumens, not fat.
    #
    # OFF BY DEFAULT, and that is the deliberate half. Splitting is an
    # intervention on the boundaries that ARE the exported pseudo-label, and
    # the failure mode is silent: over-splitting one ragged droplet into three
    # raises the count, lowers the mean size, and leaves the fat FRACTION
    # almost unchanged, so the headline number cannot detect it. The first
    # numbers must be the unsplit baseline any later claim has to beat --
    # measured on the CCl4 floor and on the R22-354 diet contrast, not on
    # whether the fat fraction went up.
    watershed: bool = False
    # Minimum depth, in microns of distance-transform, by which a peak must
    # exceed the saddle joining it to a taller one before it counts as a
    # separate droplet. This is the over-splitting guard: a single droplet with
    # a scalloped border carries many shallow maxima and must yield exactly one
    # seed. Depth rather than distance because it does not care how far apart
    # two bumps are, only how deep the notch between them is.
    watershed_min_depth_um: float = 1.5
    # Only attempt a split on components at least this large. A component the
    # size of one droplet cannot be two droplets, and trying costs accuracy on
    # the class that is already correct. Default 0 means 2x min_area_um2,
    # resolved against the config at call time so it tracks a retune.
    watershed_min_area_um2: float = 0.0
    # Keep a split only if EVERY piece it produces is itself droplet-shaped
    # (circularity, solidity and eccentricity within the macro limits). A
    # fused pair splits into two round pieces; a vessel, a duct-side gap or a
    # tear splits into one round piece and a ragged remainder -- and without
    # this the round piece then passes as a droplet. Rendered on CCl4
    # 2026-10-06, that was the whole of what the watershed added to the
    # fat-free floor (docs/STEATOSIS_PSEUDOLABEL_AUDIT.md, iteration 2). A
    # size cap was tried first and did nothing: those parents were small.
    watershed_require_all_round: bool = False
    # ...and only if the cut runs through a real WAIST: the length of the cut
    # between two pieces, over the smaller piece's equivalent diameter, must
    # be at most this. Two fused droplets meet at a neck much narrower than
    # either; a smooth elongated lumen cut in half is cut at its full width,
    # ratio ~1, and both halves are round enough to pass the test above --
    # seen on R26-122-33 (CCl4). 0 = off.
    watershed_max_neck_ratio: float = 0.0

    # ---- vessel and lumen rejection ------------------------------------
    #
    # Shape asks "could this be a droplet". These ask the opposite question:
    # "is there positive evidence that it is a space". They exist because
    # shape cannot reach the cases that matter -- a vein cut at its narrowest
    # is round, a bay on a vessel wall is round, and both walk through
    # circularity, solidity and eccentricity untouched. Visual audit found
    # exactly those two on the fat-free cohort, sitting at the top of the
    # false-positive list.
    #
    # ALL OFF BY DEFAULT, same reason as `watershed`: each one is an
    # intervention on the exported pseudo-label, and the first numbers have to
    # be the ones any later claim has to beat. Measured trades, area-weighted,
    # on 37 CCl4 slides (fat-free, so everything found is a false positive)
    # against 14 MASH slides:
    #
    #   erythrocyte_fraction > 0.005   removes 10.5% of false-positive area
    #                                  for 0.1% of signal          (77:1)
    #   erythrocyte_fraction > 0       removes 18.6% for 1.1%      (17:1)
    #   fused_to_lumen                 removes  0.5% for 0.0%
    #   floods_to_lumen                removes  0.7% for 0.0%     (355:1)
    #
    # Reject a component when at least this fraction of its pixels are red
    # blood cells. A droplet is inside a hepatocyte and cannot contain them;
    # a vein, a portal vessel or a dilated sinusoid routinely does. 0 = off.
    # Not a plain "any red pixel" test: at exactly 0 the rule also fires on
    # single misclassified pixels at a droplet's rim, which is where the 1.1%
    # signal cost comes from and why the default sits above it.
    reject_erythrocyte_fraction: float = 0.0

    # A white object at least this large cannot be a macrovesicular droplet --
    # `max_area_um2` is 2000, so this is well clear of it. Naming them
    # separately is about what sits NEXT to them, not about rejecting them:
    # they are already `too_large` on their own account. 0 disables both rules
    # below.
    lumen_min_area_um2: float = 3000.0

    # Reject a component 8-connected to such an object. The opening pinches a
    # bay off a vein wall into something round; this notices it is still
    # touching the vein.
    reject_fused_to_lumen: bool = False

    # Reject a component that merges into such an object when the white
    # threshold is relaxed by `flood_drop_gray`. A droplet is walled in by
    # stained cytoplasm and barely moves; a lumen is continuous with the
    # sinusoidal space through pixels only just below the cutoff, so it floods
    # the moment the cutoff does. This is the strongest of the three per unit
    # of signal spent, and the cheapest to justify: it is a statement about
    # connectivity, not about a colour.
    reject_flooding_to_lumen: bool = False
    flood_drop_gray: int = 30

    # ---- lumen guard ----------------------------------------------------
    #
    # `fused_to_lumen` and `floods_to_lumen` are both statements about a
    # component's NEIGHBOURHOOD, not about the component. That is their whole
    # point -- it is how they reach a round vein that shape cannot. It is also
    # their failure mode: in dense steatotic tissue a real droplet sits beside
    # confluent fat, and at a relaxed threshold it floods into its neighbour
    # exactly as a lumen would. A visual audit found a component of 107 um2 --
    # circularity 0.90, solidity 0.95, 11.7 um across, no red cells in it --
    # rejected as `lumen_flood`. Nothing about that object is a space; it was
    # disqualified for what was next to it.
    #
    # So: positive droplet evidence overrides neighbourhood evidence, but only
    # where the evidence is unambiguous. The area ceiling is the principled
    # part -- a macrovesicular droplet is inside ONE hepatocyte, and hepatocytes
    # are 20-30 um across, so ~700 um2 is the largest a single droplet can be.
    # Above that, confluent fat and a small vein are genuinely hard to tell
    # apart and this guard deliberately does not try: those stay rejected.
    #
    # Does NOT override `reject_erythrocyte_fraction`. Red cells inside an
    # object are evidence about the object itself, and remain decisive.
    #
    # 0 = off, which is the default: this is an intervention on the exported
    # label and has to earn its place against the CCl4 floor like every other.
    # Enable with configs/lumen_guard.yaml.
    lumen_guard_circularity: float = 0.0
    lumen_guard_solidity: float = 0.0
    lumen_guard_max_area_um2: float = 0.0

    # ---- interior evidence -------------------------------------------
    #
    # A lipid droplet is an EMPTY space: lipid dissolves out in processing and
    # leaves a hole that is optically uniform white from rim to rim. A vessel
    # lumen holds plasma, fibrin, red cells or a tint of protein; glycogen and
    # hydropic clearing are lacy, with strands of cytoplasm crossing them.
    # INHAND's rodent criteria say the same in words: lipid vacuoles are
    # "sharp, round", glycogen "irregular and poorly defined lacy clear
    # spaces". These two rules measure it.
    #
    # Measured 2026-10-06 on 239 white objects labelled by eye across 51
    # slides (docs/STEATOSIS_PSEUDOLABEL_AUDIT.md): within MASH slides alone --
    # same stain, so not a batch effect -- interior grey std separates fat
    # from vessels at AUC 0.96 and from cytoplasmic clearing at 0.83.
    #
    # OFF by default, as every rule that changes the exported label is.
    #
    # Reject when the grey-level std over the component's interior (eroded
    # 2 px, so the anti-aliased rim does not count) exceeds this. 0 = off.
    reject_interior_std: float = 0.0
    # Reject when more than this fraction of the component is NOT white --
    # material enclosed inside it that `fill_holes` folded in. 0 = off. A
    # droplet with a compressed nucleus inside it is the case this costs.
    reject_interior_content: float = 0.0

    # ---- endothelial lining ------------------------------------------
    #
    # A vessel lumen is lined by endothelial cells, so several nuclei sit
    # against its wall; a droplet is inside ONE hepatocyte and has at most the
    # crescent nucleus it pushed aside. Reject a macro-sized component with at
    # least this many nuclei whose centres lie within `wall_nucleus_um` outside
    # its edge. 0 = off. Measured on 239 objects labelled by eye
    # (docs/STEATOSIS_PSEUDOLABEL_AUDIT.md, iteration 3): within MASH, wall
    # nucleus count separates fat (median 0) from vessels (median 8) at AUC
    # 0.94; at 3, it removes 9/19 accepted vessels for 1/43 accepted droplets.
    reject_wall_nuclei: int = 0
    wall_nucleus_um: float = 4.0

    # Drop components touching the tile border -- usually tears or the
    # tissue-edge gap rather than whole droplets.
    exclude_border: bool = False

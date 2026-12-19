"""One row per slide: what its label says, what we measured, and room for its group.

Writes reports/cohort_key_request/slides_to_label.csv, the sheet the labs fill in, and
accessions.csv, one row per accession. The `study`, `group` and `order` columns that
come back feed figures/nature/group_key.csv and make_fig4_treatment.py.

Inputs, all already in the repo under reports/cohort_key_request/raw:
  slide_properties.json  scanner metadata for every slide, from dump_labels.py run on
                         the cluster, where the .svs files are
  labels_ocr.tsv         the text printed on each slide label, read from the label
                         image in the .svs with read_labels.swift (macOS Vision)
The label images themselves stay on the cluster, in /scratch/davidg25/slidelabels.

Steatosis comes from outputs/viewer_final, the final U-Net's whole-slide measurement,
with the fields flagged as non-liver removed.

    .venv/bin/python figures/nature/prep_slide_key.py
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "reports/cohort_key_request/raw"
OUT = ROOT / "reports/cohort_key_request"
CENSUS, NONLIVER = ROOT / "outputs/viewer_final", ROOT / "outputs/hitl/nonliver/wholeslide"

# How each accession's label names the mouse. The first group is the mouse, the second,
# where there is one, is the section cut from it. Left out: an accession whose labels do
# not name a mouse, which is then filled in by hand.
MOUSE = {
    "R22-063": r"GDF15\s*KO[-\s]*(\d+)",            # GDF15 KO-10
    "R22-354": r"((?:WT|ACLY\s*\d+)\s*[-/]?\s*(?:CHOW|NASH)\s*\d+)",   # WT-NASH1, ACLY656 / CHOW1
    "R25-079": r"LIV\s*(\d+)\s*([AB])?\b",          # LIV 9B
    "R25-151": r"LIV\s*S(\d+)-(\d+)",               # LIV S9-4
    "R25-223": r"S10-6m-(\d+)",                     # S10-6m-9
    "R25-264": r"/\s*(\d+)-(\d+)\b",                # R25-264 / 12 / 7-2
    "R25-345": r"/\s*(?:LIV)?\s*(\d+)-(\d+)\b",     # R25-345 / 13 / LIV3-1
    "R26-041": r"\bM\s*(\d+)\b",                    # M14
    "R26-122": r"/[^/]*?(\d+)\s*/\s*H",             # R26-122 / -10 / 79 / H&E
}

# Where the label is cut off or misread, the file name carries the same mouse number.
FROM_NAME = {"R26-122": r"_HE_(\d+)$"}


def labels():
    """slide name -> the text printed on its label, as one line."""
    out, cur = {}, None
    for line in (RAW / "labels_ocr.tsv").read_text().split("\n"):
        if line.startswith("labels/"):
            path, _, text = line.partition("\t")
            cur = Path(path).name.replace("__label.jpg", "")
            out[cur] = text
        elif cur and line.strip():
            out[cur] += " " + line.strip()
    return {k: re.sub(r"\s*\|\s*", " / ", v).strip() for k, v in out.items()}


def measured():
    """slide -> (steatosis area %, tissue mm2, fields), non-liver fields removed."""
    out = {}
    for p in sorted(CENSUS.glob("*/meta.json")):
        s = p.parent.name
        t = pd.read_csv(p.parent / "tiles.csv")
        f = NONLIVER / s / "nonliver_tiles.csv"
        if f.exists():
            t = t.merge(pd.read_csv(f, usecols=["tile_x", "tile_y", "flagged"]), on=["tile_x", "tile_y"], how="left")
            t = t[~t.flagged.eq(True)]
        out[s] = (100 * t.fat_px.sum() / t.tissue_px.sum(), t.tissue_px.sum() * 0.4953**2 / 1e6, len(t))
    return out


def mouse_of(accession, label, slide):
    """(mouse, section) read off the label, or off the file name, or ('', '')."""
    m = re.search(MOUSE[accession], label) if accession in MOUSE else None
    if not m and accession in FROM_NAME:
        m = re.search(FROM_NAME[accession], slide)
    if not m:
        return "", ""
    g = m.groups()
    return g[0], (g[1] or "" if len(g) > 1 else "")


def main():
    lab, fat = labels(), measured()
    rows = []
    for r in json.loads((RAW / "slide_properties.json").read_text()):
        b, s = r.get("batch"), r.get("slide")
        if not s or b in ("slides", "slides_regression"):
            continue                                   # working copies, not cohort slides
        text = lab.get(f"{b}__{s}", "")
        acc = re.match(r"(R\d\d-+\d+)", s)
        acc = acc.group(1).replace("--", "-") if acc else ""
        mouse, section = mouse_of(acc, text, s)
        f = fat.get(s)
        rows.append(dict(accession=acc, slide=s, staining_batch=b, scanned=r.get("aperio.Date"),
                         label_text=text, mouse_on_label=mouse, section_on_label=section,
                         steatosis_area_pct=round(f[0], 2) if f else "",
                         tissue_mm2=round(f[1], 1) if f else "", fields=f[2] if f else "",
                         study="", group="", animal_id="", notes=""))
    D = pd.DataFrame(rows).sort_values(["accession", "staining_batch", "slide"])
    OUT.mkdir(parents=True, exist_ok=True)
    D.to_csv(OUT / "slides_to_label.csv", index=False)

    A = D.groupby("accession").agg(staining_batch=("staining_batch", "first"), scanned=("scanned", "first"),
                                   slides=("slide", "size"), mice_on_labels=("mouse_on_label", lambda c: c[c != ""].nunique()),
                                   median_steatosis_pct=("steatosis_area_pct", "median"),
                                   min_pct=("steatosis_area_pct", "min"), max_pct=("steatosis_area_pct", "max")).round(2).reset_index()
    for c in ("study", "who_ran_it", "paper"):
        A[c] = ""
    A.to_csv(OUT / "accessions.csv", index=False)
    named = (D.mouse_on_label != "").sum()
    print(f"{len(D)} slides, {named} with a mouse read off the label, {len(D) - named} without")
    print(A.to_string(index=False))


if __name__ == "__main__":
    main()

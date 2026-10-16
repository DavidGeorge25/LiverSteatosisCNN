"""Re-label an exported flat dataset under a different teacher, without the slides.

`build_flat_dataset` reads every slide off disk, and 200 of the 259 slides live
only on Fir. But an export already holds everything the teacher consumes: the
level-0 RGB tile (lossless PNG) and the tissue mask it was measured against. So
a new teacher -- the vessel rules, the hepatocyte cap, the watershed -- can be
run over the whole nine-batch collection on a laptop, tile for tile, and the
result is directly comparable to the old labels because the pixels are the same.

Images and tissue masks are symlinked, not copied; only `labels/` and
`confidence/` are written. Run with the export's own `config_used.yaml` first:
it must reproduce the existing labels exactly, or nothing downstream means
anything (`--check`).

    python -m mashpath.features.steatosis.relabel \
        --src outputs/dataset_v2 --out outputs/dataset_v4 \
        --config outputs/dataset_v2/config_used.yaml \
        --config configs/vessel.yaml --config configs/hepatocyte_cap.yaml \
        --config configs/watershed.yaml --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ...config import MashConfig as Config
from .ensemble import consensus, default_ensemble

cv2.setNumThreads(1)

_STATE: dict = {}


def _init(config_paths: list[str], src: str, out: str) -> None:
    cfg = Config.from_yaml(config_paths)
    _STATE["members"] = default_ensemble(cfg.fat)
    _STATE["src"] = Path(src)
    _STATE["out"] = Path(out)


def _read(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def relabel_tile(row: dict, write: bool = True) -> dict:
    src, out = _STATE["src"], _STATE["out"]
    stem = row["id"]
    rgb = _read(src / "images" / f"{stem}.png")
    tissue = _read(src / "tissue" / f"{stem}.png")[..., 0] > 127
    um2 = float(row["mpp"]) ** 2
    r = consensus(rgb, tissue, _STATE["members"], um2)
    mask = r.mask_at(0.5)
    conf = (r.confidence * 255).astype(np.uint8)
    if write:
        m8 = mask.astype(np.uint8) * 255
        cv2.imwrite(str(out / "labels" / f"{stem}.png"), np.dstack([m8] * 3))
        cv2.imwrite(str(out / "confidence" / f"{stem}.png"), np.dstack([conf] * 3))
    st = r.agreement_stats(0.5)
    return {
        "id": stem,
        "fat_fraction": round(r.fat_fraction(0.5), 6),
        "label_px": int(mask.sum()),
        "unanimous_px": int(st["unanimous_px"]),
        "any_px": int(st["any_px"]),
        "unanimous_of_any": round(st["unanimous_of_any"], 4),
        "contested_of_label": round(st["contested_of_consensus"], 4),
    }


def _job(row: dict) -> dict:
    return relabel_tile(row, write=_STATE.get("write", True))


def _init_job(config_paths, src, out, write):
    _init(config_paths, src, out)
    _STATE["write"] = write


def check(src: Path, out: Path, ids: list[str]) -> int:
    """Count tiles whose re-derived label differs from the source label."""
    bad = 0
    for stem in ids:
        a = _read(src / "labels" / f"{stem}.png")[..., 0]
        b = _read(out / "labels" / f"{stem}.png")[..., 0]
        bad += int(not np.array_equal(a, b))
    return bad


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", action="append", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0,
                   help="first N manifest rows only (a smoke test)")
    p.add_argument("--check", action="store_true",
                   help="compare written labels to --src; must be 0 for the "
                        "export's own config")
    a = p.parse_args(argv)

    src, out = Path(a.src), Path(a.out)
    man = pd.read_csv(src / "manifest.csv")
    if a.limit:
        man = man.head(a.limit)
    for sub in ("labels", "confidence"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("images", "tissue"):
        link = out / sub
        if not link.exists():
            os.symlink((src / sub).resolve(), link)

    rows = man[["id", "mpp"]].to_dict("records")
    with ProcessPoolExecutor(a.workers, initializer=_init_job,
                             initargs=(a.config, str(src), str(out), True)) as ex:
        res = list(ex.map(_job, rows, chunksize=32))
    new = pd.DataFrame(res).set_index("id")

    keep = man.drop(columns=[c for c in new.columns if c in man.columns])
    merged = keep.join(new, on="id")
    merged["fat_fraction_src"] = man["fat_fraction"].values
    merged = merged[list(man.columns) + ["fat_fraction_src"]]
    if not a.limit:
        merged.to_csv(out / "manifest.csv", index=False)
    else:
        merged.to_csv(out / f"manifest_limit{a.limit}.csv", index=False)

    cfg = Config.from_yaml(a.config)
    cfg.save(out / "config_used.yaml")
    (out / "relabel.json").write_text(json.dumps(
        {"src": str(src), "configs": a.config, "tiles": len(merged)}, indent=2))

    print(f"{len(merged)} tiles  mean fat {merged.fat_fraction.mean()*100:.3f}% "
          f"(src {merged.fat_fraction_src.mean()*100:.3f}%)")
    if a.check:
        bad = check(src, out, list(merged["id"]))
        print(f"labels differing from source: {bad} / {len(merged)}")
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

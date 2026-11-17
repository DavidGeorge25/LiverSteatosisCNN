"""Build a round's review package, and serve it with a corrections endpoint.

    # 1. package the round select.py wrote (images, candidate bundles, app)
    python -m mashpath.hitl.serve build --round r1_path \\
        --root outputs/dataset_v4_local --pairs 40 \\
        --pair-second run:outputs/unet/fir_lobo_v4_certainty

    # 2. serve it on this machine; pathologists open the printed URL
    python -m mashpath.hitl.serve serve --round r1_path

THE PACKAGE IS STATIC. `outputs/hitl/rounds/<round>/package/` holds
`index.html`, the app's JS/CSS, `data.js` (round, tile list, per-slot order,
A/B pairs), `tiles/tNNNN.png` (the exported tile, lossless, native
resolution), `bundles/tNNNN.js` (candidate contours) and `pairs/*.png`. Data
reaches the page through <script> tags, never `fetch()`, so the same folder
works three ways:

  served      `serve` below. Corrections are POSTed and appended to
              `outputs/hitl/rounds/<round>/<reviewer>.jsonl`; a returning
              reviewer resumes from the server's copy.
  opened      double-click index.html. Corrections stay in the browser
              (localStorage) and leave as a downloaded .jsonl, which
              `ingest.py --inbox` picks up.
  hosted      `build --web --inline-bundles` folds every bundle into data.js
              (fewer files to upload) and marks the page noindex. Same storage
              as "opened". The images are patient-adjacent material; hosting
              is the coordinator's decision, never this script's.

Tile files are numbered, not named: the tile id carries the slide name, and
the slide is a cue a reviewer should not have (see review/tiles_app.py).

The server binds 127.0.0.1 unless told otherwise and has no authentication,
the same posture as the existing review apps.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pandas as pd

from . import schema

REPO = Path(__file__).resolve().parents[2]
APP = Path(__file__).parent / "app"
HITL_OUT = REPO / "outputs" / "hitl"
ROUNDS = HITL_OUT / "rounds"
PREFS = HITL_OUT / "prefs"
BUNDLE_CACHE = HITL_OUT / "bundles"
_CTYPE = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".png": "image/png",
          ".jpg": "image/jpeg", ".json": "application/json", ".txt": "text/plain"}


def safe_name(reviewer_id: str) -> str:
    """File name for a reviewer id: 'path:JS' -> 'path_JS'. Colons are not
    legal in Windows file names, and the record carries the real id."""
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in reviewer_id)


# ---- building a package ------------------------------------------------------

def _overlay_rgba(mask: np.ndarray) -> np.ndarray:
    """Yellow fill + opaque outline. The same colour for every source, so the
    colour cannot tell a reviewer which mask is the teacher's."""
    import cv2
    m = mask.astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[mask.astype(bool)] = (255, 212, 0, 70)
    out[edge] = (255, 212, 0, 255)
    return out


def _write_png(path: Path, arr: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    elif arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), arr)


def mask_from_source(spec: str, tile_id: str, root: Path, batch: str,
                     models: dict) -> np.ndarray:
    """A candidate label for the A/B comparison.

    teacher      the exported label (>= 5 of 9 members)
    strict       unanimous pixels only (vote fraction 1)
    lenient      any member (vote fraction > 0)
    run:<dir>    the student: <dir>/<batch>/best.keras, i.e. the fold that
                 HELD OUT this tile's batch, thresholded at 0.5, in tissue
    """
    import cv2
    rd = lambda sub: cv2.imread(str(root / sub / f"{tile_id}.png"), cv2.IMREAD_GRAYSCALE)
    if spec == "teacher":
        return rd("labels") > 127
    if spec == "strict":
        return rd("confidence") >= 250
    if spec == "lenient":
        return rd("confidence") > 0
    if spec.startswith("run:"):
        import keras
        ck = Path(spec[4:]) / batch / "best.keras"
        if not ck.exists():
            raise FileNotFoundError(f"{ck} (needed for the A/B student mask)")
        if str(ck) not in models:
            models[str(ck)] = keras.models.load_model(str(ck), compile=False)
        rgb = cv2.cvtColor(cv2.imread(str(root / "images" / f"{tile_id}.png")),
                           cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        p = np.asarray(models[str(ck)].predict_on_batch(rgb[None]))[0, ..., 0]
        t = rd("tissue")
        return (p >= 0.5) & (t > 127 if t is not None else True)
    raise ValueError(f"unknown mask source {spec!r}")


def build_package(round_name: str, root: str | Path, rounds_dir: str | Path = ROUNDS,
                  out: str | Path | None = None, pairs: int = 0,
                  pair_first: str = "teacher", pair_second: str = "ensemble",
                  web: bool = False, inline_bundles: bool = False,
                  bundle_cache: str | Path | None = None, teacher: str | None = None,
                  seed: int = 0, verbose: bool = True,
                  practice: str | Path | None = None) -> Path:
    """`practice`: a JSON list of guided practice fields, each
    `{"tile_id": ..., "steps": [...]}` (step shapes in app.js, `stepDone`).
    They are packaged like round tiles under keys p0001.., shown by the app
    before the real round, and never saved: the server rejects records for
    tiles outside the round, and the app never sends them. A practice tile
    must not be in the round."""
    from .candidates import write_bundle
    from .select import teacher_of

    root = Path(root)
    rdir = Path(rounds_dir) / round_name
    man = pd.read_csv(rdir / "manifest.csv")
    out = Path(out) if out else rdir / "package"
    teacher = teacher or teacher_of(root)
    cache = Path(bundle_cache) if bundle_cache else BUNDLE_CACHE / teacher
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("tiles", "bundles", "pairs"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        (out / sub).mkdir()

    uniq = man.drop_duplicates("tile_id").reset_index(drop=True)
    key_of = {t: f"t{i + 1:04d}" for i, t in enumerate(uniq["tile_id"])}
    tiles, bundles = [], {}
    t0 = time.time()
    for i, r in uniq.iterrows():
        tid, key = r["tile_id"], key_of[r["tile_id"]]
        shutil.copy2(root / "images" / f"{tid}.png", out / "tiles" / f"{key}.png")
        bpath = write_bundle(tid, cache, root, teacher=teacher)
        b = json.loads(Path(bpath).read_text())
        # The slide and batch stay out of what the page holds: the tile id is
        # needed for the record, the slide name is a cue.
        b.pop("slide", None); b.pop("batch", None)
        if inline_bundles:
            bundles[key] = b
        else:
            (out / "bundles" / f"{key}.js").write_text(
                f"HITL_BUNDLE({json.dumps(key)},"
                f"{json.dumps(b, separators=(',', ':'))});\n")
        h, w = b.get("shape", [512, 512])
        tiles.append({"key": key, "tile_id": tid, "image": f"tiles/{key}.png",
                      "bundle": f"bundles/{key}.js", "w": w, "h": h,
                      "mpp": b.get("mpp"), "n_cand": len(b.get("candidates", []))})
        if verbose and (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(uniq)} tiles  {time.time() - t0:.0f} s", flush=True)

    order = {str(int(s)): [key_of[t] for t in g.sort_values("order")["tile_id"]]
             for s, g in man.groupby("slot")}

    practice_list = []
    if practice:
        for j, p in enumerate(json.loads(Path(practice).read_text())):
            tid = p["tile_id"]
            if tid in key_of:
                raise ValueError(f"practice tile {tid} is also in the round")
            key = f"p{j + 1:04d}"
            shutil.copy2(root / "images" / f"{tid}.png", out / "tiles" / f"{key}.png")
            b = json.loads(Path(write_bundle(tid, cache, root, teacher=teacher)).read_text())
            b.pop("slide", None); b.pop("batch", None)
            if inline_bundles:
                bundles[key] = b
            else:
                (out / "bundles" / f"{key}.js").write_text(
                    f"HITL_BUNDLE({json.dumps(key)},{json.dumps(b, separators=(',', ':'))});\n")
            h, w = b.get("shape", [512, 512])
            practice_list.append({"key": key, "tile_id": tid, "image": f"tiles/{key}.png",
                                  "bundle": f"bundles/{key}.js", "w": w, "h": h,
                                  "mpp": b.get("mpp"), "n_cand": len(b.get("candidates", [])),
                                  "steps": p["steps"]})

    pair_list = []
    if pairs:
        rng = np.random.default_rng(seed)
        # A/B pairs come from the non-reference tiles: the reference set's
        # consensus must not be shaped by having seen a model's answer first.
        cand = uniq[~uniq["role"].astype(str).str.startswith("reference")]
        pick = cand.sample(min(pairs, len(cand)), random_state=seed)
        models: dict = {}
        for j, (_, r) in enumerate(pick.iterrows()):
            tid = r["tile_id"]
            second = pair_second
            if second == "ensemble":
                second = "strict" if rng.random() < 0.5 else "lenient"
            m1 = mask_from_source(pair_first, tid, root, r["batch"], models)
            m2 = mask_from_source(second, tid, root, r["batch"], models)
            if np.array_equal(m1, m2):
                continue            # nothing to choose between
            pid = f"p{j + 1:04d}"
            _write_png(out / "pairs" / f"{pid}_1.png", _overlay_rgba(m1))
            _write_png(out / "pairs" / f"{pid}_2.png", _overlay_rgba(m2))
            pair_list.append({
                "pair_id": f"{round_name}:{pid}", "tile_id": tid,
                "image": f"tiles/{key_of[tid]}.png",
                "first": {"source": f"{pair_first}@{teacher}" if pair_first in ("teacher", "strict", "lenient") else pair_first,
                          "overlay": f"pairs/{pid}_1.png"},
                "second": {"source": f"{second}@{teacher}" if second in ("teacher", "strict", "lenient") else second,
                           "overlay": f"pairs/{pid}_2.png"}})

    data = {"app_version": 1, "round": round_name, "teacher": teacher,
            "created": time.strftime("%Y-%m-%d %H:%M"),
            "slots": sorted(int(s) for s in order),
            "object_classes": list(schema.OBJECT_CLASSES),
            "tile_calls": {k: list(v) for k, v in schema.TILE_CALLS.items()},
            "tiles": tiles, "order": order, "pairs": pair_list, "practice": practice_list}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    js = f"window.HITL = {blob};\n"
    if inline_bundles:
        js += ("window.HITL.bundles = "
               + json.dumps(bundles, separators=(",", ":")).replace("</", "<\\/") + ";\n")
    (out / "data.js").write_text(js)

    html = (APP / "index.html").read_text()
    html = html.replace("<!--ROBOTS-->", '<meta name="robots" content="noindex,nofollow">'
                        if web else "")
    (out / "index.html").write_text(html)
    for f in ("app.js", "app.css"):
        shutil.copy2(APP / f, out / f)
    if inline_bundles:
        shutil.rmtree(out / "bundles")
    if web:
        (out / "robots.txt").write_text("User-agent: *\nDisallow: /\n")
    qs = REPO / "docs" / "PATHOLOGIST_QUICKSTART.md"
    if qs.exists():
        shutil.copy2(qs, out / "QUICKSTART.md")
    (out / "package.json").write_text(json.dumps({
        "round": round_name, "dataset": str(root), "teacher": teacher,
        "tiles": len(tiles), "pairs": len(pair_list), "practice": len(practice_list),
        "pair_first": pair_first, "pair_second": pair_second,
        "slots": data["slots"], "web": web, "inline_bundles": inline_bundles,
        "created": data["created"]}, indent=2))
    if verbose:
        mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
        print(f"package -> {out}  ({len(tiles)} tiles, {len(pair_list)} A/B pairs, "
              f"{mb:.0f} MB, slots {data['slots']})")
    return out


# ---- the server ------------------------------------------------------------

class Store:
    """Where a round's records go. One JSONL per reviewer, append-only."""

    def __init__(self, rounds_dir: Path, prefs_dir: Path, round_name: str,
                 package: Path):
        self.rounds_dir, self.prefs_dir = Path(rounds_dir), Path(prefs_dir)
        self.round = round_name
        self.package = Path(package).resolve()
        data = (self.package / "data.js").read_text()
        d = json.loads(data[data.index("{"):data.index(";\n")])
        self.tile_ids = {t["tile_id"] for t in d["tiles"]}
        self.pair_ids = {p["pair_id"] for p in d.get("pairs", [])}

    def corrections_path(self, reviewer: str) -> Path:
        return self.rounds_dir / self.round / f"{safe_name(reviewer)}.jsonl"

    def prefs_path(self, reviewer: str) -> Path:
        return self.prefs_dir / self.round / f"{safe_name(reviewer)}.jsonl"

    def add_corrections(self, items: list[dict]) -> int:
        recs = []
        for d in items:
            c = schema.Correction.from_dict(d).validate()
            if c.round != self.round:
                raise ValueError(f"record for round {c.round!r} sent to {self.round!r}")
            if c.tile_id not in self.tile_ids:
                raise ValueError(f"tile {c.tile_id!r} is not in this round's package")
            recs.append(c)
        n = 0
        for reviewer in {c.reviewer_id for c in recs}:
            n += schema.append(self.corrections_path(reviewer),
                               [c for c in recs if c.reviewer_id == reviewer])
        return n

    def add_preferences(self, items: list[dict]) -> int:
        from .reward import Preference, append_prefs
        recs = [Preference.from_dict(d).validate() for d in items]
        for p in recs:
            if p.pair_id not in self.pair_ids:
                raise ValueError(f"pair {p.pair_id!r} is not in this round's package")
        n = 0
        for reviewer in {p.reviewer_id for p in recs}:
            n += append_prefs(self.prefs_path(reviewer),
                              [p for p in recs if p.reviewer_id == reviewer])
        return n

    def records(self, reviewer: str) -> dict:
        from dataclasses import asdict
        from .reward import read_prefs
        out: dict[str, Any] = {"corrections": [], "preferences": []}
        p = self.corrections_path(reviewer)
        if p.exists():
            latest = schema.latest(schema.read(p))
            out["corrections"] = [asdict(c) for c in latest.values()]
        q = self.prefs_path(reviewer)
        if q.exists():
            last: dict[str, Any] = {}
            for r in read_prefs(q):
                if r.pair_id not in last or r.created >= last[r.pair_id].created:
                    last[r.pair_id] = r
            out["preferences"] = [asdict(r) for r in last.values()]
        return out


def make_handler(store: Store):
    class H(BaseHTTPRequestHandler):
        server_version = "mashpath-hitl/1"

        def log_message(self, fmt, *args):  # noqa: A003
            if "/api/" in (self.path or ""):
                sys.stderr.write("  %s\n" % (fmt % args))

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path.endswith("/api/ping"):
                return self._json({"ok": True, "rounds": [store.round]})
            if u.path.endswith("/api/records"):
                who = (q.get("reviewer") or [""])[0]
                if not who:
                    return self._json({"error": "reviewer required"}, 400)
                return self._json(store.records(who))
            rel = unquote(u.path).lstrip("/") or "index.html"
            p = (store.package / rel).resolve()
            if not str(p).startswith(str(store.package)) or not p.is_file():
                return self._send(404, b"not found", "text/plain")
            self._send(200, p.read_bytes(),
                       _CTYPE.get(p.suffix.lower(), "application/octet-stream"))

        def do_POST(self) -> None:  # noqa: N802
            u = urlparse(self.path)
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"[]")
                items = body if isinstance(body, list) else [body]
                if u.path.endswith("/api/corrections"):
                    k = store.add_corrections(items)
                elif u.path.endswith("/api/preferences"):
                    k = store.add_preferences(items)
                else:
                    return self._json({"error": "unknown endpoint"}, 404)
            except (ValueError, KeyError, TypeError) as exc:
                return self._json({"error": str(exc)}, 400)
            self._json({"ok": True, "written": k})

    return H


def make_server(round_name: str, rounds_dir: str | Path = ROUNDS,
                prefs_dir: str | Path = PREFS, package: str | Path | None = None,
                host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    rounds_dir = Path(rounds_dir)
    package = Path(package) if package else rounds_dir / round_name / "package"
    if not (package / "data.js").exists():
        raise FileNotFoundError(f"no package at {package}; run "
                                f"`python -m mashpath.hitl.serve build --round {round_name}` first")
    store = Store(rounds_dir, prefs_dir, round_name, package)
    return ThreadingHTTPServer((host, port), make_handler(store))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the round's review package")
    b.add_argument("--round", required=True)
    b.add_argument("--root", required=True, help="the flat dataset the round was selected from")
    b.add_argument("--rounds-dir", default=str(ROUNDS))
    b.add_argument("--out", default=None)
    b.add_argument("--pairs", type=int, default=0, help="A/B mask comparisons to include")
    b.add_argument("--pair-first", default="teacher")
    b.add_argument("--pair-second", default="ensemble",
                   help="teacher | strict | lenient | ensemble (strict or lenient "
                        "at random) | run:<LOBO run dir>")
    b.add_argument("--web", action="store_true", help="noindex + robots.txt for hosting")
    b.add_argument("--inline-bundles", action="store_true",
                   help="fold every bundle into data.js (fewer files to host)")
    b.add_argument("--teacher", default=None)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--practice", default=None,
                   help="JSON list of guided practice fields shown before the round "
                        "(see build_package); never saved")

    s = sub.add_parser("serve", help="serve a package and collect corrections")
    s.add_argument("--round", required=True)
    s.add_argument("--rounds-dir", default=str(ROUNDS))
    s.add_argument("--prefs-dir", default=str(PREFS))
    s.add_argument("--package", default=None)
    s.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 to serve a lab network -- there is no login")
    s.add_argument("--port", type=int, default=8765)
    a = p.parse_args(argv)

    if a.cmd == "build":
        build_package(a.round, a.root, a.rounds_dir, a.out, a.pairs, a.pair_first,
                      a.pair_second, a.web, a.inline_bundles, teacher=a.teacher,
                      seed=a.seed, practice=a.practice)
        return 0
    srv = make_server(a.round, a.rounds_dir, a.prefs_dir, a.package, a.host, a.port)
    url = f"http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}/"
    print(f"round {a.round}: {url}\n  corrections -> {Path(a.rounds_dir) / a.round}/<reviewer>.jsonl"
          f"\n  A/B choices -> {Path(a.prefs_dir) / a.round}/<reviewer>.jsonl\n  Ctrl-C to stop")
    if a.host == "0.0.0.0":
        print("  WARNING: listening on every interface with no authentication.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""The steatosis web app's server.

    python -m mashpath.webapp.server                       # http://127.0.0.1:8080
    python -m mashpath.webapp.server --slides /path/to/slides --data /path/to/app-data

Standard library only, like the other servers here. On a laptop it answers only
on 127.0.0.1 and needs no sign-in, because whoever is at the keyboard is the
owner. To put it on a server, give it --auth and the host name it will answer
to, and it then asks everyone to sign in:

    python -m mashpath.webapp.server --auth /srv/mashai/auth.json \
        --allow-host steatosis.mashai.org --behind-proxy

Keep it bound to 127.0.0.1 even there and let a reverse proxy hold the
certificate; see docs/DEPLOY.md. Every change still has to carry a header a
page from another site cannot send.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import threading
import time
import traceback
from collections import OrderedDict
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

import cv2
import numpy as np

from .. import __version__
from ..viewer.dzi import MaskTileSource, SlideTileSource
from . import analysis as an
from . import auth
from .store import Store, new_id, now

HERE, REPO = Path(__file__).parent, Path(__file__).resolve().parents[2]
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
         ".svg": "image/svg+xml", ".png": "image/png", ".txt": "text/plain; charset=utf-8"}
CSP = ("default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'")
DRAIN_LIMIT = 128 << 20     # refuse-and-explain up to here; bigger and we just close
KEEP_FREE = 2 << 30
COOKIE = "mashai_session"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
TRIES, LOCKOUT = 5, 300          # wrong passwords allowed from one address, then seconds shut out
BLUE = (0, 96, 255)      # reads on white droplets and on pink tissue


class Refused(Exception):
    def __init__(self, code: int, text: str):
        super().__init__(text)
        self.code = code


def number(body: dict, key: str, say: str) -> float:
    """A number the request should hold. An empty or malformed one is the caller's
    mistake, not ours: say what is wrong instead of failing with a 500."""
    try:
        v = float(body[key])
    except (KeyError, TypeError, ValueError):
        raise Refused(400, say) from None
    if not np.isfinite(v):
        raise Refused(400, say)
    return v


class Lockout:
    """Counts wrong passwords per address, so the sign-in page cannot be guessed at."""

    def __init__(self):
        self.lock, self.fails = threading.Lock(), {}

    def locked(self, who: str) -> int:
        with self.lock:
            n, until = self.fails.get(who, (0, 0))
            return max(0, int(until - time.time()))

    def wrong(self, who: str) -> None:
        with self.lock:
            n, _ = self.fails.get(who, (0, 0))
            n += 1
            self.fails[who] = (n, time.time() + LOCKOUT if n >= TRIES else 0)
            if len(self.fails) > 10000:                  # do not grow without end
                self.fails = {k: v for k, v in self.fails.items() if v[1] > time.time()}

    def right(self, who: str) -> None:
        with self.lock:
            self.fails.pop(who, None)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def pick_model(weights: str | None) -> dict:
    """The first model in models.json that is on this computer, or the one given."""
    if weights:
        found = [{"name": Path(weights).stem, "detail": "Model given on the command line.", "weights": weights}]
    else:
        found = json.loads((HERE / "models.json").read_text())
    for m in found:
        p = Path(m["weights"]) if Path(m["weights"]).is_absolute() else REPO / m["weights"]
        if p.exists():
            digest = sha256(p)
            if m.get("sha256", digest) != digest:
                raise SystemExit(f"{p} is not the file models.json describes (checksum differs)")
            return {"name": m["name"], "detail": m["detail"], "path": str(p), "sha256": digest,
                    "threshold": an.THRESHOLD, "min_area_px": an.MIN_AREA, "software": __version__}
    raise SystemExit("no model weights found; see docs/WEBAPP.md")


class App:
    def __init__(self, data: Path, slides: Path | None, weights: str | None):
        self.data, self.slides = Path(data).resolve(), Path(slides).resolve() if slides else None
        (self.data / "cases").mkdir(parents=True, exist_ok=True)
        os.chmod(self.data, 0o700)
        self.store, self.model = Store(self.data / "app.db"), pick_model(weights)
        self.model_state, self._net = "loading", None
        self._open: OrderedDict[str, tuple] = OrderedDict()
        self._lock, self._wake = threading.RLock(), threading.Event()
        self.stop = threading.Event()
        for c in self.store.cases():       # a run cut off by a restart starts again
            if c["status"] == "running":
                self.store.set(c["id"], status="queued", done=0)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ---- files ----

    def dir(self, cid: str) -> Path:
        return self.data / "cases" / cid

    def result(self, cid: str) -> Path:
        return self.dir(cid) / "result"

    def handles(self, case: dict):
        """Open slide, its tiles and its mask tiles; the last few stay open."""
        cid = case["id"]
        with self._lock:
            if cid not in self._open:
                sl = an.open_image(Path(case["path"]), case["kind"], case["mpp"])
                mask = None
                if case["status"] == "done":
                    meta = json.loads((self.result(cid) / "meta.json").read_text())
                    mask = MaskTileSource(self.result(cid), meta["width"], meta["height"], mask_tile=meta["mask_tile"])
                self._open[cid] = (sl, SlideTileSource(sl), mask)
                while len(self._open) > 6:
                    self._open.popitem(last=False)
            self._open.move_to_end(cid)
            return self._open[cid]

    def forget(self, cid: str) -> None:
        with self._lock:
            self._open.pop(cid, None)

    # ---- the one job at a time ----

    def wake(self):
        self._wake.set()

    def _work(self):
        from ..viewer.precompute import _load_model
        try:
            self._net = _load_model(self.model["path"])
            self._net.predict_on_batch(np.zeros((1, 512, 512, 3), np.float32))
            self.model_state = "ready"
        except Exception:
            traceback.print_exc()
            self.model_state = "failed"
            return
        while not self.stop.is_set():
            todo = [c for c in self.store.cases() if c["status"] == "queued"]
            if not todo:
                self._wake.wait(5)
                self._wake.clear()
                continue
            self._analyse(todo[-1])

    def _analyse(self, c: dict):
        cid, out = c["id"], self.dir(c["id"]) / "working"
        if not self.store.set(cid, "status='queued'", status="running", done=0, total=0, error=None):
            return

        def progress(done, total):
            if self.stop.is_set() or not self.store.set(cid, "status='running'", done=done, total=total):
                raise an.Cancelled

        try:
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            digest = c["sha256"] or sha256(Path(c["path"]))
            an.analyse(Path(c["path"]), c["kind"], c["mpp"], out, self.model["path"], self._net, progress)
            summary = an.summarise(out, self.store.regions(cid))
            check = an.checks(out, c["kind"], summary)
            shutil.rmtree(self.result(cid), ignore_errors=True)
            out.rename(self.result(cid))
            self.forget(cid)
            model = {k: v for k, v in self.model.items() if k != "path"}
            if self.store.set(cid, "status='running'", status="done", sha256=digest, finished=now(), model=model, summary=summary, checks=check):
                self.store.log(c, "", "Analysis finished", f"{summary['steatosis_pct']:.2f}% steatosis, {self.model['name']}")
            self.forget(cid)
        except an.Cancelled:
            pass
        except an.InputError as e:
            self.store.set(cid, "status='running'", status="failed", error=str(e))
        except Exception as e:
            traceback.print_exc()
            self.store.set(cid, "status='running'", status="failed", error=f"The analysis stopped unexpectedly ({type(e).__name__}).")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    # ---- changes ----

    def admit(self, cid: str, name: str, path: Path, digest: str | None, who: str, info: dict) -> dict:
        self.store.add(id=cid, name=name, path=str(path), kind=info["kind"], width=info["width"], height=info["height"],
                       mpp=info["mpp"], mpp_source="file" if info["mpp"] else None, sha256=digest,
                       bytes=path.stat().st_size, status="queued" if info["mpp"] else "needs_scale")
        c = self.store.case(cid)
        self.store.log(c, who, "Added", path.name)
        self.wake()
        return c

    def recount(self, cid: str) -> None:
        c, out = self.store.case(cid), self.result(cid)
        s = an.summarise(out, self.store.regions(cid))
        self.store.set(cid, summary=s, checks=an.checks(out, c["kind"], s))

    def library(self) -> list[dict]:
        if not self.slides:
            return []
        have = {c["path"] for c in self.store.cases()}
        ok = an.SLIDE_TYPES + an.LOCAL_ONLY_TYPES + an.FIELD_TYPES
        return [{"path": str(p.relative_to(self.slides)), "bytes": p.stat().st_size, "added": str(p) in have}
                for p in sorted(self.slides.rglob("*")) if p.suffix.lower() in ok and p.is_file()]


def public(c: dict, full: bool = False) -> dict:
    c = {k: v for k, v in c.items() if k != "path"} | {"file": Path(c["path"]).name}
    if not full and c["summary"]:
        c["summary"] = {k: c["summary"][k] for k in ("steatosis_pct", "tissue_mm2", "droplets_per_mm2", "median_diam_um")}
    return c


def outline(gray: np.ndarray, width: int) -> np.ndarray:
    on = (gray > 127).astype(np.uint8)
    return (on & ~cv2.erode(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1,) * 2)) & 1) * 255


def FREE(p: list[str]) -> bool:
    """Paths that work before signing in: the sign-in page itself and what it needs."""
    return p[0] in ("login", "static") or p[:2] == ["api", "login"] or p[:2] == ["api", "session"]


class Handler(BaseHTTPRequestHandler):
    app: App = None  # type: ignore[assignment]
    creds: dict | None = None          # None on a laptop: no sign-in at all
    hosts: tuple = LOCAL_HOSTS         # Host headers this server answers to
    proxied: bool = False              # a reverse proxy in front holds the certificate
    lockout = Lockout()
    protocol_version, server_version, sys_version = "HTTP/1.1", "mashpath", ""

    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json", code=200, cache=False, name=None, cookie=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, default=float).encode()
        self.send_response(code)
        if cookie:
            self.send_header("Set-Cookie", cookie)
        for k, v in {"Content-Type": ctype, "Content-Length": len(body), "Content-Security-Policy": CSP,
                     "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                     "Cache-Control": "private, max-age=3600" if cache else "no-store"}.items():
            self.send_header(k, str(v))
        if name:
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def caller(self) -> str:
        """The address this request came from, as well as it can be known."""
        if self.proxied:
            fwd = self.headers.get("X-Forwarded-For", "")
            if fwd.strip():
                return fwd.split(",")[0].strip()
        return self.client_address[0]

    def over_https(self) -> bool:
        return self.proxied and self.headers.get("X-Forwarded-Proto", "").lower() == "https"

    def who(self) -> str | None:
        """The signed-in user, or None. Always None when there is no sign-in file."""
        if self.creds is None:
            return None
        jar = SimpleCookie(self.headers.get("Cookie", ""))
        return auth.verify(self.creds, jar[COOKIE].value if COOKIE in jar else None)

    def cookie(self, token: str | None) -> str:
        """A Set-Cookie line that starts a session, or ends one when token is None."""
        bits = [f"{COOKIE}={token or ''}", "Path=/", "HttpOnly", "SameSite=Lax",
                f"Max-Age={auth.SESSION_DAYS * 86400 if token else 0}"]
        if self.over_https():
            bits.append("Secure")
        return "; ".join(bits)

    def sign_in(self) -> None:
        """Check a user name and password, and start a session if they are right."""
        here = self.caller()
        if wait := self.lockout.locked(here):
            raise Refused(429, f"Too many wrong passwords. Try again in {wait // 60 + 1} minutes.")
        b = self.body()
        user, password = str(b.get("user", "")), str(b.get("password", ""))
        if not auth.check(self.creds, user, password):
            self.lockout.wrong(here)
            raise Refused(401, "That user name and password do not match.")
        self.lockout.right(here)
        self.send({"user": user}, cookie=self.cookie(auth.issue(self.creds, user)))

    def handle_any(self):
        self.read_body = False
        try:
            host = urlparse("//" + self.headers.get("Host", "")).hostname
            if host not in self.hosts:
                raise Refused(403, "This app does not answer to that address.")
            u = urlparse(self.path)
            parts = [unquote(p) for p in u.path.strip("/").split("/")]
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if self.creds is not None and not self.who() and not FREE(parts):
                if parts[0] == "api":
                    raise Refused(401, "Please sign in.")
                return self.send((HERE / "static" / "login.html").read_bytes(), TYPES[".html"])
            if self.command in ("GET", "HEAD"):
                return self.get(parts, q)
            origin = self.headers.get("Origin")
            if self.headers.get("X-MASHPath") != "1" or (origin and urlparse(origin).netloc != self.headers.get("Host")):
                raise Refused(403, "Refused: the request did not come from the app.")
            self.change(parts, q)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:
            code, text = {Refused: (getattr(e, "code", 400), str(e)), an.InputError: (400, str(e)), KeyError: (404, "Not found."),
                          IndexError: (404, "Not found."), ValueError: (400, "The request was not understood.")}.get(type(e), (500, "Something went wrong on the server."))
            if code == 500:
                traceback.print_exc()
            if not self.read_body and int(self.headers.get("Content-Length") or 0):
                self.drain()                       # unread upload left on the socket
            try:
                self.send({"error": text}, code=code)
            except OSError:
                self.close_connection = True

    do_GET = do_HEAD = do_POST = do_PATCH = do_DELETE = handle_any

    def drain(self) -> None:
        """Throw away the body of a request we are refusing. The proxy in front
        streams uploads rather than holding them, so it is still writing when we
        answer: close on it and the reader is shown a bare 502 instead of the
        reason they were refused. Past DRAIN_LIMIT that wait is worse than the
        502, so the connection goes instead."""
        left = int(self.headers.get("Content-Length") or 0)
        if left > DRAIN_LIMIT:
            self.close_connection = True
            return
        try:
            while left:
                b = self.rfile.read(min(left, 1 << 20))
                if not b:
                    break
                left -= len(b)
        except OSError:
            self.close_connection = True

    def body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 4 << 20:
            raise Refused(413, "The request is too large.")
        self.read_body = True
        v = json.loads(self.rfile.read(n) or b"{}")
        if not isinstance(v, dict):
            raise ValueError
        return v

    # ---- reading ----

    def get(self, p, q):
        app = self.app
        if p[0] == "login":
            return self.send((HERE / "static" / "login.html").read_bytes(), TYPES[".html"])
        if p[:2] == ["api", "session"]:
            return self.send({"signin": self.creds is not None, "user": self.who()})
        if p[0] in ("", "case", "report", "about"):
            return self.send((HERE / "static" / "index.html").read_bytes(), TYPES[".html"])
        if p[0] == "static":
            for root in (HERE / "static", HERE.parent / "viewer" / "static"):
                f = (root / "/".join(p[1:])).resolve()
                if f.is_relative_to(root) and f.is_file() and f.suffix in TYPES:
                    return self.send(f.read_bytes(), TYPES[f.suffix])
            raise KeyError
        if p[0] == "t":
            return self.image(app.store.case(p[1]), p[2:], q)
        if p[0] != "api":
            raise KeyError
        if p[1:] == ["status"]:
            cs = app.store.cases()
            return self.send({"model": {k: v for k, v in app.model.items() if k != "path"}, "state": app.model_state,
                              "waiting": sum(c["status"] == "queued" for c in cs), "groups": an.REFERENCE.get("groups", []),
                              "library": bool(app.slides), "types": an.SLIDE_TYPES + an.FIELD_TYPES, "machine": platform.node(),
                              "signin": self.creds is not None, "user": self.who()})
        if p[1:] == ["library"]:
            return self.send(app.library())
        if p[1:] == ["cases"]:
            return self.send([public(c) for c in app.store.cases()])
        if p[1:] == ["cases.csv"]:
            return self.send(self.table(app.store.cases()), "text/csv; charset=utf-8", name="steatosis_results.csv")
        if p[1] == "cases" and len(p) >= 3:
            c = app.store.case(p[2])
            if len(p) == 3:
                return self.send({**public(c, True), "regions": app.store.regions(c["id"]), "history": app.store.history(c["id"])})
            if c["status"] != "done":
                raise Refused(409, "This case has no result yet.")
            stem = Path(c["name"]).stem
            if p[3] == "fields.csv":
                return self.send(self.fields(c), "text/csv; charset=utf-8", name=f"{stem}_fields.csv")
            if p[3] == "result.json":
                out = {**public(c, True), "regions": app.store.regions(c["id"]), "history": app.store.history(c["id"])}
                return self.send(json.dumps(out, indent=2).encode(), name=f"{stem}_steatosis.json")
        raise KeyError

    @staticmethod
    def csv(rows: list[list]) -> bytes:
        safe = lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" and v[:1] else v   # no formulas from file names
        f = io.StringIO()
        csv.writer(f).writerows([[safe(v) for v in r] for r in rows])
        return b"\xef\xbb\xbf" + f.getvalue().encode()

    def table(self, cases) -> bytes:
        keys = ["steatosis_pct", "tissue_mm2", "excluded_mm2", "fields", "droplets", "droplets_per_mm2", "median_diam_um", "p90_diam_um", "tissue_ge5_pct"]
        rows = [["slide", "group", *keys, "flags", "signed_by", "signed_at", "um_per_px", "model", "model_sha256", "file_sha256", "notes"]]
        for c in cases:
            if c["status"] == "done":
                s = c["signed"] or {}
                rows.append([c["name"], c["grp"], *[c["summary"][k] for k in keys], "; ".join(k["name"] for k in c["checks"] if not k["ok"]),
                             s.get("who", ""), s.get("at", ""), c["mpp"], c["model"]["name"], c["model"]["sha256"], c["sha256"], c["notes"]])
        return self.csv(rows)

    def fields(self, c) -> bytes:
        g = c["summary"]["grid"]
        return self.csv([["x_px", "y_px", "size_px", "steatosis_pct"], *[[x, y, g["n"], v] for x, y, v in zip(g["x"], g["y"], g["v"])]])

    def image(self, c, p, q):
        """slide.dzi, fill.dzi, outline.dzi and their tiles; thumb.jpg; field/<x>_<y>.jpg"""
        sl, src, mask = self.app.handles(c)
        jpg = lambda a: cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 86])[1].tobytes()
        if p[0] == "thumb.jpg":
            lv = max(0, src.dz.max_level - max(0, int(np.ceil(np.log2(max(src.dz.width, src.dz.height) / 512)))))
            a = src.tile(lv, 0, 0)
            return self.send(jpg(a), "image/jpeg", cache=True)
        if p[0] == "field" and mask:
            x, y = (int(v) for v in p[1].split(".")[0].split("_"))
            n = mask.mask_tile
            a = sl.read_region((x, y), 0, (n, n)).copy()
            if q.get("outline") == "1":
                g = mask._read_full(x, y, n, n)
                g[an.excluded(self.app.store.regions(c["id"]), x, y, n)] = 0
                a[outline(g, max(2, n // 256)) > 0] = BLUE
            return self.send(jpg(cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA) if n != 512 else a), "image/jpeg", cache=True)
        m = re.fullmatch(r"(slide|fill|outline)(\.dzi|_files)", p[0])
        if not m or (m[1] != "slide" and not mask):
            raise KeyError
        if m[2] == ".dzi":
            return self.send(src.dz.dzi_xml("jpg" if m[1] == "slide" else "png").encode(), "application/xml")
        level, (col, row) = int(p[1]), (int(v) for v in p[2].split(".")[0].split("_"))
        if not 0 <= level <= src.dz.max_level:
            raise KeyError
        if m[1] == "slide":
            return self.send(jpg(src.tile(level, col, row)), "image/jpeg", cache=True)
        g = mask.tile_gray(level, col, row)
        if m[1] == "outline" and src.dz.scale(level) <= 4:     # further out an outline is thinner than a pixel
            g = outline(g, 2 if src.dz.scale(level) == 1 else 1)
        png = np.dstack([np.full(g.shape, v, np.uint8) for v in BLUE[::-1]] + [g])
        return self.send(cv2.imencode(".png", png)[1].tobytes(), "image/png", cache=True)

    # ---- changing ----

    def change(self, p, q):
        app, st = self.app, self.app.store
        if p == ["api", "login"] and self.command == "POST":
            if self.creds is None:
                raise Refused(404, "This app has no sign-in.")
            return self.sign_in()
        if p == ["api", "logout"] and self.command == "POST":
            self.body()                        # read it, or it is left on a kept-alive socket
            return self.send({"ok": True}, cookie=self.cookie(None))
        who = unquote(self.headers.get("X-Reviewer", ""))[:80]
        if p == ["api", "upload"] and self.command == "POST":
            return self.upload(q.get("name", ""), who)
        if p == ["api", "library"] and self.command == "POST":
            f = (app.slides / str(self.body()["path"])).resolve() if app.slides else None
            if not f or not f.is_relative_to(app.slides) or not f.is_file():
                raise KeyError
            return self.send(public(app.admit(new_id(), f.name, f, None, who, an.probe(f))), code=201)
        if p[:2] != ["api", "cases"] or len(p) < 3:
            raise KeyError
        c, act = st.case(p[2]), p[3] if len(p) > 3 else None
        cid, signed = c["id"], c["signed"]
        b = self.body()
        if signed and act != "reopen":
            raise Refused(409, "This result is signed. Reopen it to make changes.")

        if self.command == "DELETE" and act is None:
            st.set(cid, status="deleted")          # stops a run in progress
            app.forget(cid)
            st.log(c, who, "Deleted", c["sha256"] or "")
            st.delete(cid)
            shutil.rmtree(app.dir(cid), ignore_errors=True)
        elif self.command == "PATCH" and act is None:
            f = {k: str(b[k]).strip()[:n] for k, n in (("name", 200), ("grp", 80), ("notes", 4000)) if k in b}
            if not f or f.get("name") == "":
                raise ValueError
            f = {k: v for k, v in f.items() if v != c[k]}
            if f:
                st.set(cid, **f)
                names = {"name": "Name", "grp": "Group", "notes": "Notes"}
                st.log(c, who, "Edited", "; ".join(f"{names[k]}: {c[k] or '(empty)'} → {v or '(empty)'}" for k, v in f.items()))
        elif act == "scale":
            mpp = number(b, "mpp", "Enter the scale in µm per pixel.")
            if c["mpp_source"] == "file":
                raise Refused(409, "The file states its own scale.")
            if not 0.05 <= mpp <= 4:
                raise Refused(400, "The scale should be between 0.05 and 4 µm per pixel.")
            app.forget(cid)
            if not st.set(cid, "status IN ('needs_scale','done','failed','cancelled')", mpp=mpp, mpp_source="entered", status="queued", done=0, error=None):
                raise Refused(409, "Stop the analysis before changing the scale.")
            st.log(c, who, "Scale entered", f"{mpp} µm per pixel")
            app.wake()
        elif act == "cancel":
            if st.set(cid, "status IN ('queued','running')", status="cancelled"):
                st.log(c, who, "Analysis stopped")
        elif act == "run":
            if st.set(cid, "status IN ('done','failed','cancelled') AND mpp IS NOT NULL", status="queued", done=0, error=None):
                app.forget(cid)
                st.log(c, who, "Analysis requested")
                app.wake()
        elif act == "regions" and c["status"] == "done":
            with app._lock:
                if self.command == "DELETE":
                    r = next((r for r in st.regions(cid) if r["id"] == p[4]), None)
                    if not r:
                        raise KeyError
                    st.delete_region(cid, r["id"])
                    what = "Region removed"
                else:
                    try:
                        pts = [[float(x), float(y)] for x, y in b["points"]]
                    except (KeyError, TypeError, ValueError):
                        raise Refused(400, "That outline could not be read.") from None
                    pts = [[min(max(x, 0), c["width"]), min(max(y, 0), c["height"])] for x, y in pts]
                    if b["kind"] not in ("measure", "exclude") or not 3 <= len(pts) <= 5000 or not np.isfinite(pts).all():
                        raise ValueError
                    r = {"kind": b["kind"], "label": str(b.get("label", "")).strip()[:80] or "Region"}
                    st.add_region(cid, r["kind"], r["label"], pts)
                    what = "Region excluded" if r["kind"] == "exclude" else "Region measured"
                app.recount(cid)
            st.log(c, who, what, r["label"])
        elif act == "sign" and c["status"] == "done":
            name = str(b.get("who", "")).strip()[:80]
            if not name:
                raise Refused(400, "Enter your name to sign.")
            rec = {"who": name, "at": now(), "comment": str(b.get("comment", "")).strip()[:2000]}
            if not st.set(cid, "signed IS NULL AND status='done'", signed=rec):
                raise Refused(409, "This result was changed. Reload and try again.")
            st.log(c, name, "Signed", f"{c['summary']['steatosis_pct']:.2f}% steatosis" + (f". {rec['comment']}" if rec["comment"] else ""))
        elif act == "reopen" and signed:
            st.set(cid, signed=None)
            st.log(c, who, "Reopened", str(b.get("reason", "")).strip()[:2000])
        else:
            raise Refused(409, "That is not possible in the case's current state.")
        self.send({"ok": True})

    def upload(self, name: str, who: str):
        app, n = self.app, int(self.headers.get("Content-Length") or 0)
        name = re.sub(r"[\x00-\x1f/\\:]", "_", Path(name).name).strip(". ")[-180:]
        ext = Path(name).suffix.lower()
        if ext not in an.SLIDE_TYPES + an.FIELD_TYPES:
            raise Refused(415, "This file type is not supported. Use " + ", ".join(t[1:].upper() for t in (".svs", ".ndpi", ".scn", ".tif", ".png", ".jpg")) + ".")
        if not n:
            raise Refused(400, "The file is empty.")
        if shutil.disk_usage(app.data).free - n < KEEP_FREE:
            raise Refused(507, "There is not enough free disk space for this file.")
        cid = new_id()
        d = app.dir(cid)
        d.mkdir()
        try:
            h, left = hashlib.sha256(), n
            with open(d / name, "wb") as f:
                while left:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b:
                        raise ConnectionResetError
                    f.write(b)
                    h.update(b)
                    left -= len(b)
            self.read_body = True
            c = app.admit(cid, name, d / name, h.hexdigest(), who, an.probe(d / name))
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        self.send(public(c), code=201)


def make_server(app: App, port: int, host: str = "127.0.0.1", creds: dict | None = None,
                hosts: tuple = LOCAL_HOSTS, proxied: bool = False) -> ThreadingHTTPServer:
    H = type("BoundHandler", (Handler,), {"app": app, "creds": creds, "hosts": hosts, "proxied": proxied})
    s = ThreadingHTTPServer((host, port), H)
    s.daemon_threads = True
    return s


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="The steatosis web app.")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)))
    p.add_argument("--data", default=str(REPO / "outputs" / "webapp"), help="where uploads and results are kept")
    p.add_argument("--slides", help="a folder of slides that can be analysed without uploading them")
    p.add_argument("--model", help="weights file, instead of the one models.json picks")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on; leave it as it is and put a proxy in front")
    p.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="a host name the app answers to, as well as localhost; repeat for more")
    p.add_argument("--auth", metavar="FILE", help="sign-in file; everyone has to sign in when this is given")
    p.add_argument("--behind-proxy", action="store_true",
                   help="trust X-Forwarded-For and X-Forwarded-Proto from the proxy in front")
    a = p.parse_args(argv)

    creds = auth.load(a.auth) if a.auth else None
    if creds is not None and not creds["users"]:
        print(f"{a.auth} has no users yet. Set one with:\n"
              f"  python -m mashpath.webapp.auth {a.auth} mashai", flush=True)
        return 2
    hosts = tuple(LOCAL_HOSTS) + tuple(a.allow_host)
    reachable = a.host not in LOCAL_HOSTS or len(hosts) > len(LOCAL_HOSTS)
    if reachable and creds is None:
        print("Refusing to start: this app holds slides and signed reports, and anyone who can\n"
              "reach it could read them. Give --auth FILE to ask people to sign in first.", flush=True)
        return 2

    app = App(a.data, a.slides, a.model)
    s = make_server(app, a.port, a.host, creds, hosts, a.behind_proxy)
    where = f"http://{a.host}:{a.port}" + (f"  (also answers to {', '.join(a.allow_host)})" if a.allow_host else "")
    print(f"Steatosis app: {where}\n  sign-in: {'on, ' + str(len(creds['users'])) + ' user(s)' if creds else 'off (this computer only)'}"
          f"\n  model: {app.model['name']}\n  data:  {app.data}", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        app.stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

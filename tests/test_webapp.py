"""The steatosis web app, end to end with a stand-in model (no weights, no slide).

    .venv/bin/python -m pytest tests/test_webapp.py -q

The stand-in calls near-white pixels steatosis, so every expected number here
can be counted by hand.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from threading import Thread

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mashpath.config import Config  # noqa: E402
from mashpath.viewer import precompute  # noqa: E402
from mashpath.webapp import analysis as an  # noqa: E402
from mashpath.webapp import auth  # noqa: E402
from mashpath.webapp import server as srv  # noqa: E402
from mashpath.webapp.store import Store  # noqa: E402


class WhiteIsFat:
    def predict_on_batch(self, x):
        return (x.min(axis=-1, keepdims=True) > 0.9).astype(np.float32)


def picture(h=700, w=900):
    """Pink tissue with one 40 px square in the first field, one 30 px square
    in the partial field on the right, and a 6 px speck under the size limit."""
    a = np.full((h, w, 3), (200, 120, 170), np.uint8)
    a[100:140, 100:140] = a[300:330, 700:730] = a[400:406, 100:106] = 255
    return a


@pytest.fixture
def app(tmp_path, monkeypatch):
    weights = tmp_path / "w.keras"
    weights.write_bytes(b"x")
    monkeypatch.setattr(precompute, "_load_model", lambda p: WhiteIsFat())
    a = srv.App(tmp_path / "data", None, str(weights))
    s = srv.make_server(a, 0)
    Thread(target=s.serve_forever, daemon=True).start()
    a.url = f"http://127.0.0.1:{s.server_port}"
    yield a
    a.stop.set()
    a.wake()
    s.shutdown()
    s.server_close()


def call(app, path, method="GET", body=None, raw=None, **headers):
    data = raw if raw is not None else json.dumps(body or {}).encode() if method != "GET" else None
    r = urllib.request.Request(app.url + path, data, {"X-MASHPath": "1", "X-Reviewer": "Test", **headers}, method=method)
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            code, b, t = f.status, f.read(), f.headers["Content-Type"]
    except urllib.error.HTTPError as e:
        code, b, t = e.code, e.read(), e.headers["Content-Type"]
    return code, json.loads(b) if t.startswith("application/json") else b


def add(app, mpp=0.4953, img=None, name="a.png"):
    code, c = call(app, f"/api/upload?name={name}", "POST", raw=cv2.imencode(".png", (picture() if img is None else img)[..., ::-1])[1].tobytes())
    assert code == 201 and c["status"] == "needs_scale"        # a PNG never states its scale
    assert call(app, f"/api/cases/{c['id']}/scale", "POST", {"mpp": mpp})[0] == 200
    return finished(app, c["id"])


def finished(app, cid):
    end = time.time() + 30
    while time.time() < end:
        c = call(app, f"/api/cases/{cid}")[1]
        if c["status"] not in ("queued", "running"):
            return c
        time.sleep(0.05)
    raise AssertionError("the analysis did not finish")


def test_counts_whole_image_and_partial_fields(app):
    c = add(app)
    v = c["summary"]
    assert c["status"] == "done"
    assert v["fields"] == 4 and v["droplets"] == 2              # the speck is under the size floor
    assert v["steatosis_pct"] == pytest.approx(100 * (1600 + 900) / (700 * 900), abs=1e-6)
    assert v["tissue_mm2"] == pytest.approx(700 * 900 * 0.4953 ** 2 / 1e6, abs=1e-9)


def test_exclude_measure_and_undo(app):
    cid = add(app)["id"]
    box = lambda x0, y0, x1, y1: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    call(app, f"/api/cases/{cid}/regions", "POST", {"kind": "measure", "label": "m", "points": box(80, 80, 279, 179)})
    call(app, f"/api/cases/{cid}/regions", "POST", {"kind": "exclude", "label": "x", "points": box(650, 250, 849, 349)})
    c = call(app, f"/api/cases/{cid}")[1]
    v, m = c["summary"], next(r for r in c["regions"] if r["kind"] == "measure")
    assert v["regions"][m["id"]]["steatosis_pct"] == pytest.approx(100 * 1600 / (200 * 100), abs=0.01)
    assert v["droplets"] == 1
    assert v["steatosis_pct"] == pytest.approx(100 * 1600 / (700 * 900 - 200 * 100), abs=1e-6)
    x = next(r for r in c["regions"] if r["kind"] == "exclude")
    assert call(app, f"/api/cases/{cid}/regions/{x['id']}", "DELETE")[0] == 200
    assert call(app, f"/api/cases/{cid}")[1]["summary"]["droplets"] == 2


def test_everything_excluded_is_not_zero_percent(app):
    cid = add(app)["id"]
    call(app, f"/api/cases/{cid}/regions", "POST", {"kind": "exclude", "label": "all", "points": [[0, 0], [900, 0], [900, 700], [0, 700]]})
    v = call(app, f"/api/cases/{cid}")[1]["summary"]
    assert v["steatosis_pct"] is None and v["tissue_mm2"] == 0


def test_signed_result_is_locked_until_reopened(app):
    cid = add(app)["id"]
    assert call(app, f"/api/cases/{cid}/sign", "POST", {"who": " "})[0] == 400
    assert call(app, f"/api/cases/{cid}/sign", "POST", {"who": "A. Reader"})[0] == 200
    for path, method, body in (("/regions", "POST", {"kind": "exclude", "points": [[0, 0], [9, 0], [9, 9]]}), ("/run", "POST", {}),
                               ("/scale", "POST", {"mpp": 1}), ("", "PATCH", {"name": "b"}), ("", "DELETE", {})):
        assert call(app, f"/api/cases/{cid}{path}", method, body)[0] == 409, path
    assert call(app, f"/api/cases/{cid}/reopen", "POST", {"reason": "typo"})[0] == 200
    assert call(app, f"/api/cases/{cid}", "PATCH", {"name": "b"})[0] == 200
    assert [e["what"] for e in call(app, f"/api/cases/{cid}")[1]["history"]][:3] == ["Edited", "Reopened", "Signed"]


def test_log_cannot_be_rewritten(tmp_path):
    s = Store(tmp_path / "a.db")
    s.log(None, "x", "y")
    for sql in ("UPDATE log SET who='z'", "DELETE FROM log"):
        with pytest.raises(Exception, match="append-only"):
            s._run(sql)


def test_requests_from_elsewhere_are_refused(app):
    assert call(app, "/api/cases", Host="evil.example")[0] == 403
    assert call(app, "/api/upload?name=a.png", "POST", raw=b"x", **{"X-MASHPath": ""})[0] == 403
    assert call(app, "/api/upload?name=a.png", "POST", raw=b"x", Origin="http://evil.example")[0] == 403
    assert call(app, "/static/../server.py")[0] == 404
    assert call(app, "/static/%2e%2e/server.py")[0] == 404


def test_bad_files_leave_nothing_behind(app):
    for name, raw in (("a.exe", b"x"), ("a.png", b"not an image"), ("a.svs", b"not a slide"), ("a.png", b"")):
        assert call(app, f"/api/upload?name={name}", "POST", raw=raw)[0] in (400, 415), name
    assert call(app, "/api/cases")[1] == [] and not list((app.data / "cases").iterdir())


def test_csv_cannot_carry_a_formula():
    out = srv.Handler.csv([["=HYPERLINK(1)", 2]]).decode("utf-8-sig")
    assert out.startswith("'=")


def test_coarse_and_low_results_are_flagged(app):
    c = add(app, mpp=1.2)
    flags = {k["name"] for k in c["checks"] if not k["ok"]}
    assert {"Scale", "Coverage", "Steatosis level"} <= flags


def test_tiff_scale_is_read_and_a_screen_dpi_is_not(tmp_path):
    import tifffile
    for mpp, ok in ((0.4953, True), (352.8, False)):
        p = tmp_path / "a.tif"
        tifffile.imwrite(p, picture(), photometric="rgb", resolution=(1e4 / mpp, 1e4 / mpp), resolutionunit="CENTIMETER")
        got = an.probe(p)
        assert got["kind"] == "field" and (got["mpp"] == pytest.approx(mpp, rel=1e-3) if ok else got["mpp"] is None)


def test_every_scale_hands_the_model_the_tile_size_it_takes(tmp_path):
    """The U-Net halves its tile four times and concatenates the halves back
    against the way down, so it only accepts a multiple of 16. A scale just off
    the training one -- 0.5 against 0.4953 -- is inside the band where the tile
    is passed on unresampled, and reading 517 px there sent 129 rows up against
    a skip of 128. The reader was told the analysis stopped unexpectedly.

    The stub model in these tests eats any shape, so the size is asserted here
    rather than left to a crash that only the real weights would produce."""
    seen = set()

    class Recorder(WhiteIsFat):
        def predict_on_batch(self, x):
            seen.add(x.shape[1:3])
            return super().predict_on_batch(x)

    img = tmp_path / "a.png"
    cv2.imwrite(str(img), picture()[..., ::-1])
    n = Config().tiling.tile_size
    for mpp in (0.4953, 0.486, 0.49, 0.5, 0.504, 0.25, 1.2):
        seen.clear()
        an.analyse(img, "field", mpp, tmp_path / f"out{mpp}", "w.keras", Recorder(), None)
        assert seen == {(n, n)}, f"{mpp} um/px fed the model {sorted(seen)}, not {n}"


class Slow(WhiteIsFat):
    def predict_on_batch(self, x):
        time.sleep(0.1)
        return super().predict_on_batch(x)


def test_stop_then_run_again(app):
    while app.model_state != "ready":
        time.sleep(0.01)
    app._net = Slow()
    big = np.full((4096, 4096, 3), (200, 120, 170), np.uint8)
    c = call(app, "/api/upload?name=big.png", "POST", raw=cv2.imencode(".png", big)[1].tobytes())[1]
    call(app, f"/api/cases/{c['id']}/scale", "POST", {"mpp": 0.4953})
    while not call(app, f"/api/cases/{c['id']}")[1]["done"]:
        time.sleep(0.02)
    assert call(app, f"/api/cases/{c['id']}/cancel", "POST")[0] == 200
    assert call(app, f"/api/cases/{c['id']}")[1]["status"] == "cancelled"
    assert call(app, f"/api/cases/{c['id']}/fields.csv")[0] == 409
    app._net = WhiteIsFat()
    assert call(app, f"/api/cases/{c['id']}/run", "POST")[0] == 200
    c = finished(app, c["id"])
    assert c["status"] == "done" and c["summary"]["steatosis_pct"] == 0 and c["summary"]["fields"] == 64


def test_run_cut_off_by_a_restart_starts_again(tmp_path, monkeypatch):
    monkeypatch.setattr(precompute, "_load_model", lambda p: WhiteIsFat())
    (tmp_path / "w.keras").write_bytes(b"x")
    (tmp_path / "data").mkdir()
    img = tmp_path / "a.png"
    cv2.imwrite(str(img), picture()[..., ::-1])
    Store(tmp_path / "data" / "app.db").add(id="abc", name="a.png", path=str(img), kind="field", width=900, height=700,
                                            mpp=0.4953, mpp_source="entered", bytes=1, status="running", done=3)
    a = srv.App(tmp_path / "data", None, str(tmp_path / "w.keras"))
    end = time.time() + 20
    while a.store.case("abc")["status"] != "done" and time.time() < end:
        time.sleep(0.05)
    a.stop.set()
    a.wake()
    assert a.store.case("abc")["summary"]["droplets"] == 2


def test_excluded_steatosis_is_not_outlined(app):
    cid = add(app)["id"]
    get = lambda v: cv2.imdecode(np.frombuffer(call(app, f"/t/{cid}/field/0_0.jpg?outline=1&v={v}")[1], np.uint8), 1).astype(int)
    blue = lambda a: int(((a[..., 0] > 200) & (a[..., 2] < 60)).sum())
    assert blue(get(1)) > 100
    call(app, f"/api/cases/{cid}/regions", "POST", {"kind": "exclude", "label": "x", "points": [[50, 50], [200, 50], [200, 200], [50, 200]]})
    assert blue(get(2)) == 0


# ---------- the sign-in, for the server on mashai.org ----------

@pytest.fixture
def guarded(tmp_path, monkeypatch):
    """The same app, but asking everyone to sign in, as it runs on a server."""
    weights = tmp_path / "w.keras"
    weights.write_bytes(b"x")
    monkeypatch.setattr(precompute, "_load_model", lambda p: WhiteIsFat())
    creds_file = tmp_path / "auth.json"
    auth.set_password(creds_file, "mashai", "a-long-enough-password")
    creds = auth.load(creds_file)
    a = srv.App(tmp_path / "data", None, str(weights))
    s = srv.make_server(a, 0, "127.0.0.1", creds, srv.LOCAL_HOSTS + ("steatosis.mashai.org",), True)
    Thread(target=s.serve_forever, daemon=True).start()
    a.url, a.creds = f"http://127.0.0.1:{s.server_port}", creds
    yield a
    a.stop.set()
    a.wake()
    s.shutdown()
    s.server_close()


def test_signed_out_gets_the_sign_in_page_not_the_app(guarded):
    code, body = call(guarded, "/")
    assert code == 200 and b"<title>Sign in" in body            # the app itself is not served
    assert call(guarded, "/api/cases")[0] == 401
    assert call(guarded, "/api/status")[0] == 401


def test_sign_in_page_and_its_script_load_without_a_session(guarded):
    assert call(guarded, "/login")[0] == 200
    assert call(guarded, "/static/login.js")[0] == 200
    assert call(guarded, "/api/session")[1] == {"signin": True, "user": None}


def test_the_right_password_opens_the_app_and_a_wrong_one_does_not(guarded):
    assert call(guarded, "/api/login", "POST", {"user": "mashai", "password": "wrong"})[0] == 401
    assert call(guarded, "/api/login", "POST", {"user": "ghost", "password": "a-long-enough-password"})[0] == 401
    code, _ = call(guarded, "/api/login", "POST", {"user": "mashai", "password": "a-long-enough-password"})
    assert code == 200
    jar = f"{srv.COOKIE}={auth.issue(guarded.creds, 'mashai')}"
    assert call(guarded, "/api/cases", Cookie=jar)[0] == 200
    assert b"<title>Steatosis" in call(guarded, "/", Cookie=jar)[1]


def test_an_altered_or_stale_cookie_is_refused(guarded):
    good = auth.issue(guarded.creds, "mashai")
    assert call(guarded, "/api/cases", Cookie=f"{srv.COOKIE}={good[:-4]}AAAA")[0] == 401
    assert call(guarded, "/api/cases", Cookie=f"{srv.COOKIE}={auth.issue(guarded.creds, 'mashai', -1)}")[0] == 401
    assert call(guarded, "/api/cases", Cookie=f"{srv.COOKIE}=not-a-token")[0] == 401


def test_it_only_answers_to_the_names_it_was_given(guarded):
    assert call(guarded, "/api/session", Host="steatosis.mashai.org")[0] == 200
    assert call(guarded, "/api/session", Host="mashai.org.attacker.test")[0] == 403


def test_guessing_the_password_gets_shut_out(guarded):
    for _ in range(srv.TRIES):
        assert call(guarded, "/api/login", "POST", {"user": "mashai", "password": "wrong"})[0] == 401
    code, body = call(guarded, "/api/login", "POST", {"user": "mashai", "password": "a-long-enough-password"})
    assert code == 429 and "Too many wrong passwords" in body["error"]
    srv.Handler.lockout.right("127.0.0.1")                      # leave it as it was found


def test_the_laptop_still_needs_no_sign_in(app):
    assert call(app, "/api/status")[1]["signin"] is False
    assert call(app, "/api/cases")[0] == 200
    assert call(app, "/api/login", "POST", {"user": "mashai", "password": "x"})[0] == 404


def test_it_will_not_start_on_a_reachable_address_without_a_sign_in(capsys):
    assert srv.main(["--allow-host", "steatosis.mashai.org", "--port", "0"]) == 2
    assert "Refusing to start" in capsys.readouterr().out


def test_a_second_request_on_the_same_connection_is_understood(guarded):
    """Every handler has to read the body it was sent, or the next request on
    the same kept-alive connection starts part-way through the last one."""
    import http.client
    jar = f"{srv.COOKIE}={auth.issue(guarded.creds, 'mashai')}"
    host, port = guarded.url.removeprefix("http://").split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=30)
    for path, method in [("/api/logout", "POST"), ("/api/session", "GET"), ("/api/login", "POST")]:
        c.request(method, path, b"{}" if method == "POST" else None,
                  {"X-MASHPath": "1", "Cookie": jar, "Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        assert r.status != 501, f"{path} left its body on the socket"
    c.close()

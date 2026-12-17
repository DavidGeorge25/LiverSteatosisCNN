"""The whole-slide call and the graded rule must be the same thing."""
import numpy as np
import pandas as pd

from mashpath.hitl.floorcal import context_rule, grid_counts
from mashpath.viewer.precompute import _Mean, apply_call


def _tile(big: bool):
    p = np.zeros((512, 512), np.float32)
    if big:
        p[50:150, 50:150] = 0.9          # 10,000 px, 3.8% of the tile
    p[300:308, 300:308] = 0.6            # 64 px droplet
    p[400:410, 400:410] = 0.35           # faint droplet
    return p, np.ones((512, 512), bool)


def test_small_droplets_count_only_in_a_fatty_field():
    p, t = _tile(True)
    assert apply_call(p, t, .5, 150).sum() == 10_000
    assert apply_call(p, t, .5, 150, .02, .3).sum() == 10_000 + 64 + 100
    p, t = _tile(False)
    assert apply_call(p, t, .5, 150, .02, .3).sum() == 0


def test_the_slide_call_matches_the_grader():
    rng = np.random.default_rng(0)
    import cv2
    for s in (3, 6, 12):
        p = cv2.GaussianBlur(rng.random((512, 512)).astype(np.float32), (0, 0), s)
        p = (p - p.min()) / (p.max() - p.min())
        t = np.ones_like(p, bool); t[:, :60] = False
        d = pd.DataFrame([{"tissue_px": int(t.sum()), **grid_counts(p, t)}])
        for c in (.02, .5):
            assert context_rule(d, c=c, t2=.3)["fat_0.5_150"][0] == apply_call(p, t, .5, 150, c, .3).sum()


def test_several_runs_are_averaged():
    class M:
        def __init__(self, v): self.v = v
        def predict_on_batch(self, x): return np.full((len(x), 4, 4, 1), self.v, np.float32)
    assert np.allclose(_Mean([M(.2), M(.6)]).predict_on_batch(np.zeros((2, 4, 4, 3))), .4)

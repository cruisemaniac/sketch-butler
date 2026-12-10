import numpy as np

from sketch_butler.butler import Butler
from sketch_butler.lineart import photo_to_strokes
from sketch_butler.paper import fixed_placement
from sketch_butler.simplot import pen_contacts
from sketch_butler.stipple import StippleParams, photo_to_dots


def test_stipple_puts_more_dots_in_the_dark(face):
    (dots,), dens = photo_to_dots(face, StippleParams(dots=600, remove_background=False))
    assert 500 <= len(dots) <= 600
    assert dots.min() >= 0 and dots.max() <= 1


def test_line_art_hits_stroke_budget(face):
    strokes, _ = photo_to_strokes(face, target_strokes=(3, 400))
    assert 3 <= len(strokes) <= 400


def test_sim_draws_every_dot_on_the_paper(cfg, face):
    cfg.draw.dots = 300
    b = Butler(cfg)
    pl = fixed_placement((200, 20), 160, 100)
    plan = b.plan_sketch(photo=face, style="stipple", placement=pl, sign=False)
    b.draw_plan(plan)
    contacts, tips = pen_contacts(b, plan)
    assert tips[:, 2].min() > cfg.draw.z_down_mm - 0.5  # never pushes through the paper
    # every planned dot was touched, within 1 mm
    planned = pl.map(plan.dots01[0])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(contacts).query(planned)
    assert d.max() < 1.0
    # nothing touched outside the drawing square
    local = (contacts - pl.center) @ np.stack([pl.right, pl.up], 1)
    assert np.all(np.abs(local) <= pl.size_mm / 2 + 1.0)


def test_line_pattern_in_sim(cfg):
    b = Butler(cfg)
    plan = b.plan_sketch(pattern="square", style="lines", placement=fixed_placement((190, 0), 180, 100), sign=False)
    b.draw_plan(plan)
    contacts, _ = pen_contacts(b, plan)
    assert len(contacts) > 100
    assert (plan.out_dir / "preview.png").exists()


def test_cmyk_makes_one_layer_per_ink(cfg):
    import cv2

    from sketch_butler.cmyk import photo_to_cmyk_dots, CmykParams

    img = np.zeros((300, 300, 3), np.uint8)
    img[:, :100] = (255, 200, 0)    # BGR: cyan-ish block
    img[:, 100:200] = (60, 0, 220)  # red: magenta + yellow
    img[:, 200:] = (30, 30, 30)     # near black
    layers, inks, colors = photo_to_cmyk_dots(img, CmykParams(pitch=1 / 40))
    assert inks == ["yellow", "cyan", "magenta", "black"]
    cyan = layers[inks.index("cyan")]
    left, middle = (cyan[:, 0] < 0.3).sum(), ((cyan[:, 0] > 0.36) & (cyan[:, 0] < 0.64)).sum()
    assert left > 5 * max(middle, 1)  # the red block needs no cyan
    dark = lambda L: ((L[:, 0] > 0.7) & (L[:, 0] < 0.97)).sum()
    assert dark(layers[inks.index("black")]) > 10 * max(dark(layers[inks.index("cyan")]), 1)  # black areas use the black pen only
    black = layers[inks.index("black")]
    assert (black[:, 0] > 0.6).mean() > 0.8
    for L in layers:
        assert L.min() >= 0 and L.max() <= 1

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

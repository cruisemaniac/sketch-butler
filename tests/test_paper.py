import numpy as np
import pytest

from sketch_butler.calibration import compute_homography
from sketch_butler.kinematics import SO101Kinematics
from sketch_butler.paper import Placement, find_paper, fit_drawing, measure_reach
from sketch_butler.simscene import render


@pytest.fixture(scope="module")
def reach():
    return measure_reach(SO101Kinematics(tool_offset_mm=40.0), 0.0, 15.0)


@pytest.mark.parametrize("center,angle", [((200, 0), 0), ((200, 40), 25), ((185, -30), -70), ((210, 30), 120)])
def test_finds_paper_anywhere(cfg, reach, center, angle):
    img, _ = render(cfg.camera.aruco_markers_mm, paper_center_mm=center, paper_angle_deg=angle)
    H, _ = compute_homography(img, cfg.camera.aruco_markers_mm)
    paper = find_paper(img, H)
    assert paper is not None
    assert np.linalg.norm(paper.center - np.array(center)) < 4
    _, _, la, lb = paper.axes()
    assert sorted([la, lb]) == pytest.approx([148, 210], abs=5)
    pl = fit_drawing(paper, reach)
    assert pl.size_mm >= 60
    assert reach.contains_square(pl)
    # picture top points roughly at the arm
    assert pl.up @ (-pl.center / np.linalg.norm(pl.center)) > 0.5


def test_paper_out_of_reach_is_reported(cfg, reach):
    img, _ = render(cfg.camera.aruco_markers_mm, paper_center_mm=(330, 0), paper_size_mm=(80, 80))
    H, _ = compute_homography(img, cfg.camera.aruco_markers_mm)
    paper = find_paper(img, H)
    with pytest.raises(ValueError):
        fit_drawing(paper, reach, min_size_mm=50)


def test_placement_orientation():
    pl = Placement(np.array([200.0, 0.0]), np.array([-1.0, 0.0]), 100.0)
    # top-left of the picture: toward the arm, on the person's left (-y)
    assert np.allclose(pl.map(np.array([0.0, 0.0])), (150, -50))


def test_paper_touching_a_marker_is_still_found_and_safe(cfg, reach):
    img, _ = render(cfg.camera.aruco_markers_mm, paper_center_mm=(190, -60), paper_angle_deg=-70)
    H, _ = compute_homography(img, cfg.camera.aruco_markers_mm)
    paper = find_paper(img, H)
    assert paper is not None
    pl = fit_drawing(paper, reach)
    assert reach.contains_square(pl)

import numpy as np

from sketch_butler.calibration import CorrectionTable, compute_homography, grid_targets, pixels_to_table
from sketch_butler.simscene import render


def test_homography_from_markers(cfg):
    img, Ht = render(cfg.camera.aruco_markers_mm)
    H, err = compute_homography(img, cfg.camera.aruco_markers_mm)
    assert err < 1.0
    # a point not on a marker maps back correctly
    import cv2

    px = cv2.perspectiveTransform(np.array([[[200.0, 30.0]]], np.float32), Ht)[0]
    assert np.allclose(pixels_to_table(H, px)[0], (200, 30), atol=1.5)


def test_correction_table_cancels_a_constant_offset(tmp_path):
    cmd = np.array(grid_targets((190, 0), 100))
    measured = cmd + np.array([2.0, -1.5])
    t = CorrectionTable(cmd, measured)
    fixed = t.apply(190, 0)
    assert np.allclose(fixed, (188.0, 1.5))
    t.save(tmp_path / "c.json")
    assert CorrectionTable.load(tmp_path / "c.json").mean_error_mm() == t.mean_error_mm()

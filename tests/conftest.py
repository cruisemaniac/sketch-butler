import numpy as np
import pytest

from sketch_butler.config import Config


@pytest.fixture
def cfg(tmp_path):
    c = Config()
    c.arm.backend = "sim"
    c.output_dir = str(tmp_path / "runs")
    c.camera.correction_file = str(tmp_path / "correction.json")
    c.camera.homography_file = str(tmp_path / "homography.npy")
    return c


@pytest.fixture
def face(tmp_path):
    """A synthetic 'portrait': shaded ellipse face with eyes and mouth."""
    import cv2

    img = np.full((480, 480, 3), 235, np.uint8)
    cv2.ellipse(img, (240, 250), (130, 170), 0, 0, 360, (150, 160, 190), -1)
    for x in (190, 290):
        cv2.circle(img, (x, 210), 18, (40, 40, 40), -1)
    cv2.ellipse(img, (240, 320), (50, 20), 0, 0, 180, (40, 40, 90), 6)
    cv2.rectangle(img, (150, 60), (330, 110), (30, 30, 30), -1)  # hair
    p = tmp_path / "face.png"
    cv2.imwrite(str(p), img)
    return p

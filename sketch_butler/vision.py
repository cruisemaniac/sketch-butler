"""Cameras, VLM object pointing, and open-palm detection.

All three return results in overhead-camera pixels; the homography in
:mod:`sketch_butler.calibration` turns pixels into table millimetres.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


# -------------------------------------------------------------- cameras


class Camera:
    """An OpenCV camera, a phone stream, an image file, or a Cyberwave sensor.

    ``source`` is an int (webcam index, e.g. the Logitech), a stream URL
    (an Android phone running IP Webcam or DroidCam gives something like
    ``http://192.168.1.20:8080/video``), a path to an image (tests), or
    ``"cyberwave:<sensor_id>"`` together with a twin that has the camera,
    or ``"cwtwin:<camera twin name or uuid>"`` for a separate camera twin
    such as the simulated overhead camera (``twin`` is then that camera).
    """

    def __init__(self, source, twin=None):
        self.source = source
        self.twin = twin
        self._cap = None
        if isinstance(source, int) or (isinstance(source, str) and source.isdigit()):
            self._cap = cv2.VideoCapture(int(source))
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        elif isinstance(source, str) and source.split(":", 1)[0] in ("http", "https", "rtsp"):
            self._cap = cv2.VideoCapture(source)

    def read(self) -> np.ndarray:
        if self._cap is not None:
            for _ in range(3):  # drop stale buffered frames
                self._cap.grab()
            ok, frame = self._cap.read()
            if not ok:
                raise RuntimeError(f"camera {self.source} returned no frame")
            return frame
        if isinstance(self.source, str) and self.source.startswith("cwtwin:"):
            if self.twin is None:
                raise RuntimeError("a cwtwin: camera source needs the camera twin")
            from .sim_scene import grab_sim_frame

            return grab_sim_frame(self.twin)
        if isinstance(self.source, str) and self.source.startswith("cyberwave:"):
            if self.twin is None:
                raise RuntimeError("a cyberwave camera source needs the twin")
            sensor = self.source.split(":", 1)[1] or None
            return self.twin.capture_frame("numpy", sensor_id=sensor)
        img = cv2.imread(str(self.source))
        if img is None:
            raise FileNotFoundError(self.source)
        return img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


# ------------------------------------------------------- VLM pointing


@dataclass
class PointResult:
    label: str
    uv: Tuple[float, float]  # pixels


def parse_points(text: str, width: int, height: int) -> List[PointResult]:
    """Parse Gemini Robotics-ER output: [{"point": [y, x], "label": ...}] in 0..1000."""
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for it in items:
        if not isinstance(it, dict) or "point" not in it:
            continue
        y, x = it["point"][:2]
        out.append(PointResult(str(it.get("label", "")), (float(x) / 1000 * width, float(y) / 1000 * height)))
    return out


class GeminiPointer:
    """Ask Gemini Robotics-ER where a named object is in an image.

    Needs ``pip install google-genai`` and ``GEMINI_API_KEY``.
    """

    def __init__(self, model: str):
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        self.client = genai.Client()
        self.types = types
        self.model = model

    def point(self, image: np.ndarray, query: str) -> Optional[PointResult]:
        ok, jpg = cv2.imencode(".jpg", image)
        if not ok:
            raise RuntimeError("could not encode frame")
        prompt = (
            f"Point to the {query} on the table. If there is more than one, point to the one easiest "
            "to pick up from above. Answer only with JSON: "
            '[{"point": [y, x], "label": "<name>"}], points normalized to 0-1000. '
            "Answer [] if it is not in the image."
        )
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[self.types.Part.from_bytes(data=jpg.tobytes(), mime_type="image/jpeg"), prompt],
        )
        h, w = image.shape[:2]
        points = parse_points(resp.text or "", w, h)
        return points[0] if points else None


def grasp_angle(image: np.ndarray, uv: Tuple[float, float], box_px: int = 120) -> float:
    """Angle (radians, image frame) of the object's long axis around ``uv``.

    The gripper closes across the short axis, so the wrist roll is set from
    this. Uses the largest contour in a patch around the point.
    """
    u, v = int(uv[0]), int(uv[1])
    h, w = image.shape[:2]
    x0, y0 = max(0, u - box_px), max(0, v - box_px)
    patch = image[y0 : min(h, v + box_px), x0 : min(w, u + box_px)]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    pt = (u - x0, v - y0)
    near = [c for c in contours if cv2.pointPolygonTest(c, pt, False) >= 0] or contours
    c = max(near, key=cv2.contourArea)
    (_, _), (rw, rh), ang = cv2.minAreaRect(c)
    ang = np.radians(ang)
    return float(ang if rw >= rh else ang + np.pi / 2)


# ------------------------------------------------------------- hands


class PalmDetector:
    """Open palm detection with MediaPipe Hands (``pip install mediapipe``)."""

    def __init__(self):
        import mediapipe as mp  # type: ignore

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False, max_num_hands=2, min_detection_confidence=0.6
        )

    def find_open_palm(self, frame: np.ndarray) -> Optional[Tuple[float, float]]:
        """Pixel centre of an open palm, or None."""
        res = self._hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.multi_hand_landmarks:
            return None
        h, w = frame.shape[:2]
        for hand in res.multi_hand_landmarks:
            pts = np.array([(lm.x * w, lm.y * h) for lm in hand.landmark])
            if is_open_palm(pts):
                palm = pts[[0, 5, 9, 13, 17]].mean(axis=0)
                return float(palm[0]), float(palm[1])
        return None


def is_open_palm(pts: np.ndarray) -> bool:
    """Four fingers extended: each tip is farther from the wrist than its knuckle."""
    wrist = pts[0]
    extended = 0
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if np.linalg.norm(pts[tip] - wrist) > 1.15 * np.linalg.norm(pts[pip] - wrist):
            extended += 1
    return extended >= 4


def have_gemini_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

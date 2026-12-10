"""Strokes on paper: scaling, resampling, SVG preview, and pen paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .config import DrawConfig


def to_paper(strokes: Sequence[np.ndarray], cfg: DrawConfig, top_toward: str = "arm") -> List[np.ndarray]:
    """Map 0..1 image strokes (y down) to table mm on the paper square.

    ``top_toward="arm"``: the top of the picture points at the arm base,
    so the portrait reads the right way up for the person sitting across
    the table. ``"person"`` flips it for a viewer standing behind the arm.
    """
    cx, cy = cfg.paper_center_mm
    size = cfg.drawing_size_mm
    out = []
    for s in strokes:
        u = (s[:, 0] - 0.5) * size  # image right
        v = (s[:, 1] - 0.5) * size  # image down
        if top_toward == "arm":
            # image down -> +x (toward the person), image right -> +y
            x, y = cx + v, cy + u
        else:
            x, y = cx - v, cy - u
        out.append(np.stack([x, y], axis=1))
    return out


def resample(stroke: np.ndarray, step: float) -> np.ndarray:
    """Points every ``step`` along the polyline (ends kept)."""
    if len(stroke) < 2:
        return stroke
    seg = np.linalg.norm(np.diff(stroke, axis=0), axis=1)
    dist = np.concatenate([[0], np.cumsum(seg)])
    total = dist[-1]
    if total == 0:
        return stroke[:1]
    n = max(1, int(np.ceil(total / step)))
    t = np.linspace(0, total, n + 1)
    return np.stack([np.interp(t, dist, stroke[:, 0]), np.interp(t, dist, stroke[:, 1])], axis=1)


@dataclass
class PenMove:
    kind: str  # "travel" (pen up) or "draw" (pen down)
    points: np.ndarray  # (N, 3) table mm


def plan_pen_moves(paper_strokes: Sequence[np.ndarray], cfg: DrawConfig) -> List[PenMove]:
    """Turn paper strokes into alternating travel and draw moves."""
    moves: List[PenMove] = []
    for s in paper_strokes:
        pts = resample(s, cfg.waypoint_step_mm)
        if len(pts) < 2:
            continue
        start = pts[0]
        moves.append(PenMove("travel", np.array([[start[0], start[1], cfg.z_up_mm]])))
        down = np.column_stack([pts, np.full(len(pts), cfg.z_down_mm)])
        moves.append(PenMove("draw", np.vstack([[start[0], start[1], cfg.z_up_mm], down, [pts[-1][0], pts[-1][1], cfg.z_up_mm]])))
    return moves


def stats(paper_strokes: Sequence[np.ndarray], cfg: DrawConfig) -> dict:
    draw = sum(float(np.linalg.norm(np.diff(s, axis=0), axis=1).sum()) for s in paper_strokes if len(s) > 1)
    travel = 0.0
    for a, b in zip(paper_strokes, paper_strokes[1:]):
        travel += float(np.linalg.norm(b[0] - a[-1]))
    lifts = len(paper_strokes)
    seconds = draw / cfg.draw_speed_mm_s + travel / cfg.travel_speed_mm_s + lifts * 2 * cfg.z_up_mm / cfg.draw_speed_mm_s
    return {
        "strokes": lifts,
        "draw_mm": round(draw),
        "travel_mm": round(travel),
        "est_minutes": round(seconds / 60, 1),
    }


def save_svg(strokes: Iterable[np.ndarray], path: str | Path, size: float = 1.0, stroke_width: float = 0.003) -> None:
    """Write strokes (in any units, 0..size square) as an SVG preview."""
    lines = []
    for s in strokes:
        if len(s) < 2:
            continue
        pts = " ".join(f"{x:.4f},{y:.4f}" for x, y in s)
        lines.append(f'<polyline points="{pts}" />')
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="600" height="600">'
        f'<rect width="{size}" height="{size}" fill="white"/>'
        f'<g fill="none" stroke="black" stroke-width="{stroke_width * size}" stroke-linecap="round" stroke-linejoin="round">'
        + "".join(lines)
        + "</g></svg>"
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(svg)


def render_png(strokes: Iterable[np.ndarray], path: str | Path, px: int = 800, thickness: int = 2) -> np.ndarray:
    """Rasterise 0..1 strokes to a PNG (handy where SVG viewers are not)."""
    import cv2

    img = np.full((px, px), 255, np.uint8)
    for s in strokes:
        if len(s) < 2:
            continue
        pts = np.round(np.asarray(s) * px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], False, 0, thickness, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return img


def test_pattern(kind: str, n: int = 200) -> List[np.ndarray]:
    """Square, circle and spiral strokes in 0..1 units, for first drawings."""
    if kind == "square":
        return [np.array([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9], [0.1, 0.1]])]
    t = np.linspace(0, 2 * np.pi, n)
    if kind == "circle":
        return [np.stack([0.5 + 0.4 * np.cos(t), 0.5 + 0.4 * np.sin(t)], axis=1)]
    if kind == "spiral":
        t = np.linspace(0, 8 * np.pi, n * 4)
        r = 0.4 * t / t[-1]
        return [np.stack([0.5 + r * np.cos(t), 0.5 + r * np.sin(t)], axis=1)]
    if kind == "grid":
        lines = []
        for v in np.linspace(0.1, 0.9, 5):
            lines.append(np.array([[0.1, v], [0.9, v]]))
            lines.append(np.array([[v, 0.1], [v, 0.9]]))
        return lines
    raise ValueError(f"unknown pattern {kind!r}")

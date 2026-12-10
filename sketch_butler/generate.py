"""Draw anything you ask for: Claude sketches it as pen strokes.

"Butler, draw a cat." Claude returns a line drawing as polylines on a
100 x 100 canvas (structured output, so the JSON is always valid). Those
strokes go straight to the pen as lines, or are turned into dots for the
stipple/dotted look. No image model or extra API key is needed.
"""

from __future__ import annotations

import json
import logging
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)

PROMPT = """Draw "{subject}" as a single-colour pen line drawing for a small robot \
arm with a felt-tip pen. Canvas: 100 x 100 units, x to the right, y downward. \
Return strokes: each stroke is one continuous pen-down polyline of [x, y] points. \
Use {lo} to {hi} strokes and smooth curves made of many short segments (points \
1 to 3 units apart). Make it charming and instantly recognisable, with a confident \
outline and a few details; no shading, hatching or text. Keep 6 units of margin \
and fill most of the canvas."""

SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "strokes": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "array", "items": {"type": "number"}},
            },
        },
    },
    "required": ["title", "strokes"],
    "additionalProperties": False,
}


def strokes_from_json(data: dict) -> List[np.ndarray]:
    """Validate and normalise to 0..1 units; drop malformed points."""
    out = []
    for s in data.get("strokes", []):
        pts = [p[:2] for p in s if isinstance(p, list) and len(p) >= 2]
        if len(pts) < 2:
            continue
        a = np.clip(np.array(pts, float), 0, 100) / 100.0
        out.append(a)
    if not out:
        raise ValueError("the drawing came back empty")
    return out


def draw_subject(subject: str, model: str = "claude-opus-5-5", client=None, strokes_range=(8, 60)) -> List[np.ndarray]:
    import anthropic

    client = client or anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=16000,
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": PROMPT.format(subject=subject, lo=strokes_range[0], hi=strokes_range[1])}],
    )
    if response.stop_reason == "refusal":
        raise ValueError(f"I won't draw {subject!r}.")
    if response.stop_reason == "max_tokens":
        raise ValueError("the drawing was too big; try something simpler")
    text = next(b.text for b in response.content if b.type == "text")
    strokes = strokes_from_json(json.loads(text))
    log.info("drew %r: %d strokes", subject, len(strokes))
    return strokes

"""Read lead names and captions that the PDF draws as outlines, not as text.

Each letter is compared with the outlines in glyphs.json: the corner points of
every character, scaled to a 1 x 1 box, plus its width/height ratio. They come
from the first sample recording, so only this typeface is recognised. Unknown
shapes read as "?".
"""
import json
from pathlib import Path

import numpy as np

GLYPHS = json.loads((Path(__file__).parent / "glyphs.json").read_text())
MAX_HEIGHT = 14          # points; anything taller is not a letter
SHAPE_TOLERANCE = 0.06   # largest corner displacement, as a fraction of the box


def _is_black(color):
    if color is None:
        return False
    values = color if isinstance(color, (tuple, list)) else (color,)
    return len(values) in (1, 3) and all(
        isinstance(v, (int, float)) and v < 0.2 for v in values)


def _inside(a, b):
    return (a is not b and a["x0"] >= b["x0"] and a["x1"] <= b["x1"]
            and a["top"] >= b["top"] and a["bottom"] <= b["bottom"])


def normalise(points):
    points = np.array(points, float)
    low, size = points.min(axis=0), np.ptp(points, axis=0)
    return (points - low) / size, size[0] / size[1]


def _read_glyph(shape, line_height):
    width, height = shape["x1"] - shape["x0"], shape["bottom"] - shape["top"]
    if width <= 0 or height <= 0:
        return "?"
    if shape["object_type"] == "rect":
        if height > 0.8 * line_height and width < 0.25 * height:
            return "I"
        if height < 0.25 * line_height:
            return "-" if width > 1.8 * height else "."
        return "?"
    points, aspect = normalise(shape["pts"])
    best, best_error = "?", SHAPE_TOLERANCE
    for char, glyph in GLYPHS.items():
        if len(glyph["points"]) != len(points):
            continue
        if abs(aspect / glyph["aspect"] - 1) > 0.1:
            continue
        error = np.abs(points - glyph["points"]).max()
        if error < best_error:
            best, best_error = char, error
    return best


def text_runs(page):
    """Group black outlines into words. Spaces are not reported."""
    shapes = [s for s in page.curves + page.rects
              if s["fill"] and _is_black(s["non_stroking_color"])
              and s["bottom"] - s["top"] < MAX_HEIGHT and s["x1"] - s["x0"] < MAX_HEIGHT]
    # Drop the holes in letters such as "a", "R" and "6".
    shapes = [s for s in shapes if not any(_inside(s, other) for other in shapes)]

    runs = []
    for shape in sorted(shapes, key=lambda s: s["x0"]):
        for run in runs:
            overlap = min(run["bottom"], shape["bottom"]) - max(run["top"], shape["top"])
            gap = shape["x0"] - run["x1"]
            # A comma hangs below the line, so any vertical contact is enough.
            if overlap > 0 and gap < 0.8 * (run["bottom"] - run["top"]):
                run["shapes"].append(shape)
                run["x1"] = max(run["x1"], shape["x1"])
                run["top"] = min(run["top"], shape["top"])
                run["bottom"] = max(run["bottom"], shape["bottom"])
                break
        else:
            runs.append({"shapes": [shape], "x0": shape["x0"], "x1": shape["x1"],
                         "top": shape["top"], "bottom": shape["bottom"]})
    for run in runs:
        height = run["bottom"] - run["top"]
        run["text"] = "".join(_read_glyph(s, height) for s in run["shapes"])
    return runs

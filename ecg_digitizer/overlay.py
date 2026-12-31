"""Draw the extracted signal over the original page, to check it by eye.

The page is cropped to the grid, so the header and footer never appear.
"""
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image, ImageDraw

DPI = 200
USABLE, UNUSABLE = (0, 70, 220), (225, 95, 0)


def grid_image(pdf_path, page_index, box, dpi=DPI):
    with pdfplumber.open(pdf_path) as pdf:
        return pdf.pages[page_index].crop(box).to_image(resolution=dpi).original.convert("RGB")


def trace_pixels(recording, name, dpi=DPI):
    """Where a lead should be on its grid image, worked out from its values in mV."""
    place = recording.places[name]
    x0, top = place.box[0], place.box[1]
    x = place.x + recording.time * recording.calibration.points_per_second
    y = place.zero - recording.leads[name] * recording.calibration.points_per_mv
    return np.column_stack([x - x0, y - top]) * dpi / 72


def save_overlays(recording, pdf_path, prefix, quality):
    """One PNG per page: blue for usable leads, orange for the rest."""
    prefix, paths = Path(prefix), []
    pages = sorted({place.page for place in recording.places.values()})
    for page in pages:
        names = [n for n, place in recording.places.items() if place.page == page]
        image = grid_image(pdf_path, page, recording.places[names[0]].box)
        lines = {name: trace_pixels(recording, name) for name in names}
        # Extra white space above for peaks that the page cuts off.
        margin = max(0, int(10 - min(line[:, 1].min() for line in lines.values())))
        canvas = Image.new("RGB", (image.width, image.height + margin), "white")
        # Fade the page so the thin coloured line stands out inside the ink.
        canvas.paste(Image.blend(image, Image.new("RGB", image.size, "white"), 0.55), (0, margin))
        draw = ImageDraw.Draw(canvas)
        for name, line in lines.items():
            draw.line([(round(x), round(y) + margin) for x, y in line],
                      fill=USABLE if quality[name]["usable"] else UNUSABLE, width=1)
        ending = f"_overlay_{page + 1}.png" if len(pages) > 1 else "_overlay.png"
        paths.append(prefix.with_name(prefix.name + ending))
        canvas.save(paths[-1])
    return paths

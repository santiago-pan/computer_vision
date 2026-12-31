"""Write small ECG PDFs with known signals, laid out like the sample files.

    python tests/fake_pdf.py demo.pdf
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from labels import GLYPHS
from vector import LEADS, ZERO_LINE

MM = 72 / 25.4
WIDTH, HEIGHT = 842, 595
LEFT, STEP, SAMPLES = 56.5, 0.5, 1418
CAP = 10.14   # label height in points
HEADER = ["FC: 72 /min RR: 833 ms", "Eje P: -- \xb0 P: 100 ms", "Eje QRS: -12 \xb0 PQ: 150 ms",
          "Eje T: 40 \xb0 QRS: 92 ms", "QT: 380 ms", "QTc: 410 ms", "Apellidos: SECRETNAME"]


def signals(speed=25, seed=0):
    """Twelve leads (mV) that obey the limb-lead equations."""
    t = np.arange(SAMPLES) * STEP / (MM * speed)
    rng = np.random.default_rng(seed)

    def wave():
        beats = sum(np.exp(-((t - c) / 0.02) ** 2) for c in np.arange(0.5, t[-1], 0.833))
        return rng.uniform(0.4, 1.2) * beats + 0.05 * np.sin(2 * np.pi * rng.uniform(0.2, 0.5) * t)

    i, ii = wave(), wave()
    leads = {"I": i, "II": ii, "III": ii - i, "aVR": -(i + ii) / 2,
             "aVL": i - ii / 2, "aVF": ii - i / 2}
    leads.update({f"V{n}": wave() for n in range(1, 7)})
    return leads


def _letter(char, x, baseline, cap):
    """PDF drawing commands for one outlined letter, and its width."""
    if char in "I-.":
        w, h, up = {"I": (0.13, 1, 0), "-": (0.37, 0.12, 0.3), ".": (0.14, 0.14, 0)}[char]
        return f"{x:.3f} {HEIGHT - baseline + up * cap:.3f} {w * cap:.3f} {h * cap:.3f} re f\n", w * cap
    glyph = GLYPHS[char]
    height = cap * {"a": 0.757, "m": 0.74, "s": 0.757, "z": 0.72, ",": 0.34}.get(char, 1)
    bottom = baseline + (0.2 * cap if char == "," else 0)
    points = [(x + px * height * glyph["aspect"], HEIGHT - (bottom - height + py * height))
              for px, py in glyph["points"]]
    body = f"{points[0][0]:.3f} {points[0][1]:.3f} m\n"
    body += "".join(f"{a:.3f} {b:.3f} l\n" for a, b in points[1:])
    return body + "h f\n", height * glyph["aspect"]


def _word(text, x, baseline, cap):
    out = ""
    for char in text:
        drawing, width = _letter(char, x, baseline, cap)
        out += drawing
        x += width + 0.12 * cap
    return out


def _line(x0, y0, x1, y1):
    return f"{x0:.3f} {HEIGHT - y0:.3f} m {x1:.3f} {HEIGHT - y1:.3f} l S\n"


def page(leads, labels=None, speed=25, gain=10, caption=None, header=HEADER, grid=True, bars=True,
         spacing=36):
    """One page. `leads` maps names to mV; `labels` can override the printed names."""
    out = "0.5 w 1 0.75 0.75 RG\n"
    if grid:
        for x in np.arange(20, 822, MM):
            out += _line(x, 124, x, 563)
        for y in np.arange(124, 563, MM):
            out += _line(20, y, 822, y)
    if bars:
        out += "1 0 0 RG\n"
        mv, sec = gain * MM, speed * MM
        out += _line(27.5, 553 - mv, 27.5, 553) + _line(26.5, 553, 28.5, 553) + _line(26.5, 553 - mv, 28.5, 553 - mv)
        out += _line(29.5, 555.5, 29.5 + sec, 555.5)
        out += _line(29.5, 554.5, 29.5, 556.5) + _line(29.5 + sec, 554.5, 29.5 + sec, 556.5)
    out += "1 w 0 0 0 RG 0 0 0 rg\n"
    for row, (name, signal) in enumerate(leads.items()):
        zero = 144.5 + spacing * row
        x = LEFT + STEP * np.arange(len(signal))
        y = HEIGHT - (zero - signal * gain * MM)
        out += f"{x[0]:.3f} {y[0]:.3f} m\n"
        out += "".join(f"{a:.3f} {b:.3f} l\n" for a, b in zip(x[1:], y[1:])) + "S\n"
        text = (labels or {}).get(name, name)
        out += _word(text, 30, zero + ZERO_LINE * CAP, CAP)
    out += _word(caption or f"{gain}mm/mV,{speed}mm/s", 700, 560, 6.1)
    for n, line in enumerate(header):
        out += f"BT /F1 8 Tf 351 {HEIGHT - 30 - 11 * n} Td ({line}) Tj ET\n"
    return out


def write(path, *pages, image=False):
    """Save pages (from `page`) as a PDF. `image` adds a full-page picture."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None,
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    resources = "/Font << /F1 3 0 R >>"
    if image:
        data = "\x80" * (200 * 150)
        objects.append(f"<< /Type /XObject /Subtype /Image /Width 200 /Height 150 /ColorSpace "
                       f"/DeviceGray /BitsPerComponent 8 /Length {len(data)} >>\nstream\n{data}\nendstream")
        resources += f" /XObject << /Im1 {len(objects)} 0 R >>"
        pages = [f"q {WIDTH} 0 0 {HEIGHT} 0 0 cm /Im1 Do Q\n" + p for p in pages]
    kids = []
    for content in pages:
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}] "
                       f"/Resources << {resources} >> /Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"

    body, offsets = "%PDF-1.4\n", []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{obj}\nendobj\n"
    xref = len(body)
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    body += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    body += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(body.encode("latin-1"))
    return path


if __name__ == "__main__":
    write(Path(sys.argv[1]), page(signals()))

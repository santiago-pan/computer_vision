"""Route A: read ECG leads from the vector lines inside a PDF.

Coordinates are pdfplumber's: points (1/72 inch), x to the right, y downwards.
Voltages come out in mV, with time starting at 0 for the first point.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pdfplumber

from errors import EcgError
from header import read_header
from labels import text_runs

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MIN_TRACE_POINTS = 200
SPEEDS = (12.5, 25.0, 50.0)       # mm per second
GAINS = (2.5, 5.0, 10.0, 20.0)    # mm per mV
# The export software puts 0 mV at this fraction of the label's height above its
# baseline. Measured on a disconnected (flat) lead: 9.15 / 10.14 pt.
ZERO_LINE = 0.902
LIMB_TOLERANCE_MV = 0.03          # the samples stay below 0.006


@dataclass
class Calibration:
    mm: float          # points per grid millimetre
    speed: float       # mm per second
    gain: float        # mm per mV
    filter: str = ""   # as printed

    @property
    def points_per_second(self):
        return self.mm * self.speed

    @property
    def points_per_mv(self):
        return self.mm * self.gain


@dataclass
class Place:
    """Where a lead was found, in points."""
    page: int     # from 0
    x: float      # first sample
    zero: float   # height of 0 mV
    box: tuple    # the grid: x0, top, x1, bottom


@dataclass
class Recording:
    leads: dict                 # name -> voltages in mV
    sample_rate: float          # Hz
    calibration: Calibration
    header: dict
    places: dict                # name -> Place
    limb_error_mv: float = None  # None when the six limb leads aren't all there
    warnings: list = field(default_factory=list)

    @property
    def time(self):
        return np.arange(len(next(iter(self.leads.values())))) / self.sample_rate


def find_traces(page):
    """Long unfilled polylines that run left to right, in drawing order."""
    traces = []
    for curve in page.curves:
        points = np.array(curve["pts"], float)
        if (curve["stroke"] and not curve["fill"] and len(points) >= MIN_TRACE_POINTS
                and np.all(np.diff(points[:, 0]) > 0)
                and np.ptp(points[:, 0]) > 0.1 * page.width):
            traces.append(points)
    return traces


def _check_page_type(page):
    """Explain why a page without traces can't be read."""
    # The sample files stretch a 1 x 1 pixel image over the grid, so ignore tiny images.
    area = sum((i["x1"] - i["x0"]) * (i["bottom"] - i["top"]) for i in page.images
               if min(i["srcsize"]) > 100)
    if area > 0.5 * page.width * page.height:
        raise EcgError("this page is a scanned image; only vector PDFs are supported so far")
    raise EcgError("no ECG traces found on this page")


def _spacing(positions):
    """Exact spacing of evenly spaced lines, allowing for gaps and strays."""
    positions = np.unique(np.round(positions, 2))
    steps = np.diff(positions)
    steps = steps[steps > 0.5]
    if len(steps) < 20:
        raise EcgError("grid not found, so the signal can't be calibrated")
    step = np.median(steps)
    # Neighbouring lines first, then a straight-line fit across the whole page.
    index = np.concatenate([[0], np.cumsum(np.round(np.diff(positions) / step))])
    for _ in range(3):
        slope, start = np.polyfit(index, positions, 1)
        good = np.abs(positions - start - slope * index) < 0.15 * step
        if good.sum() < 20:
            break
        index, positions = index[good], positions[good]
    if np.abs(positions - np.polyval(np.polyfit(index, positions, 1), index)).max() > 0.15 * step:
        raise EcgError("grid lines are not evenly spaced")
    return slope


def _is_reddish(color):
    return isinstance(color, (tuple, list)) and len(color) == 3 and color[0] > color[1] + 0.2


def _scale_bars(lines):
    """Lengths of lines with a short tick across each end: (horizontal, vertical)."""
    found = {"h": [], "v": []}
    short = [l for l in lines if max(abs(l["width"]), abs(l["height"])) < 5]
    for line in lines:
        vertical = abs(line["width"]) < 0.1
        length = abs(line["height"] if vertical else line["width"])
        if not 10 < length < 200:
            continue
        ends = ([(line["x0"], line["top"]), (line["x0"], line["bottom"])] if vertical
                else [(line["x0"], line["top"]), (line["x1"], line["top"])])

        def has_tick(x, y):
            return any((abs(t["width"]) < 0.1) != vertical
                       and abs((t["x0"] + t["x1"]) / 2 - x) < 1
                       and abs((t["top"] + t["bottom"]) / 2 - y) < 1 for t in short)

        if all(has_tick(*end) for end in ends):
            found["v" if vertical else "h"].append(length)
    return found["h"], found["v"]


def _nearest(value, options, what):
    best = min(options, key=lambda o: abs(o / value - 1))
    if abs(best / value - 1) > 0.05:
        raise EcgError(f"unusual {what}: {value:.1f}")
    return best


def calibrate(page, runs):
    grid = [l for l in page.lines if _is_reddish(l["stroking_color"])]
    vertical = [l["x0"] for l in grid if abs(l["height"]) > 0.4 * page.height]
    horizontal = [l["top"] for l in grid if abs(l["width"]) > 0.4 * page.width]
    mm_x, mm_y = _spacing(vertical), _spacing(horizontal)
    if abs(mm_x / mm_y - 1) > 0.01:
        raise EcgError("the grid is not square")
    mm = (mm_x + mm_y) / 2

    seconds, millivolts = _scale_bars(page.lines)
    if len(seconds) != 1 or len(millivolts) != 1:
        raise EcgError("1 s and 1 mV scale bars not found")
    speed = _nearest(seconds[0] / mm, SPEEDS, "paper speed (mm/s)")
    gain = _nearest(millivolts[0] / mm, GAINS, "gain (mm/mV)")

    calibration = Calibration(mm, speed, gain)
    for run in runs:
        caption = re.fullmatch(r"([\d.]+)mm/mV,([\d.]+)mm/s", run["text"])
        if caption and (float(caption[1]), float(caption[2])) != (gain, speed):
            raise EcgError(f"the caption says {run['text']} but the scale bars "
                           f"show {gain:g} mm/mV, {speed:g} mm/s")
        if re.fullmatch(r"[\d.]+-[\d.]+Hz(,[\d.]+Hz)?", run["text"]):
            calibration.filter = run["text"].replace("Hz", " Hz").replace(",", ", ")
    # The outermost lines can be a frame shared with the header, so stay inside.
    box = (min(vertical) + 1, min(horizontal) + 1, max(vertical) - 1, max(horizontal) - 1)
    return calibration, box


def name_traces(traces, runs):
    """Pair traces with the labels on their left: [(name, zero line, trace)]."""
    left = min(t[0, 0] for t in traces)
    labels = sorted((r for r in runs if r["x1"] <= left + 1), key=lambda r: r["top"])
    unknown = [r["text"] for r in labels if r["text"] not in LEADS]
    names = [r["text"] for r in labels]
    if unknown:
        raise EcgError(f"unreadable lead labels: {unknown}")
    if len(names) != len(traces) or len(set(names)) != len(names):
        raise EcgError(f"{len(traces)} traces but labels {names}")

    # Two traces can swap places if the baseline drifts far enough. Software
    # draws leads in page order, so the two orders must agree.
    order = np.argsort([np.median(t[:, 1]) for t in traces])
    if not (np.all(np.diff(order) == 1) or np.all(np.diff(order) == -1)):
        raise EcgError("can't tell which label belongs to which trace")

    named = []
    for label, index in zip(labels, order):
        # Every lead name has an "I" or a "V". Round shapes such as "a" and "5"
        # dip below the baseline and would shift the zero line.
        capital = next(shape for shape, char in zip(label["shapes"], label["text"])
                       if char in "IV")
        height = capital["bottom"] - capital["top"]
        named.append((label["text"], capital["bottom"] - ZERO_LINE * height, traces[index]))
    return named


def limb_error(leads):
    """Largest RMS error (mV) in the equations that link the six limb leads."""
    if not all(name in leads for name in LEADS[:6]):
        return None
    i, ii, iii, avr, avl, avf = (leads[name] for name in LEADS[:6])
    errors = [iii - (ii - i), avr + (i + ii) / 2, avl - (i - iii) / 2, avf - (ii + iii) / 2]
    return float(max(np.sqrt(np.mean(e ** 2)) for e in errors))


def read_page(page):
    traces = find_traces(page)
    if not traces:
        _check_page_type(page)
    runs = text_runs(page)
    calibration, box = calibrate(page, runs)

    first = traces[0][:, 0]
    if any(len(t) != len(first) or np.abs(t[:, 0] - first).max() > 0.01 for t in traces):
        raise EcgError("leads cover different time spans; this layout isn't supported yet")
    steps = np.diff(first)
    if np.ptp(steps) > 0.02 * steps.mean():
        raise EcgError("samples are not evenly spaced")

    leads, places = {}, {}
    for name, zero, trace in name_traces(traces, runs):
        leads[name] = (zero - trace[:, 1]) / calibration.points_per_mv
        places[name] = Place(page.page_number - 1, first[0], zero, box)
    return leads, places, calibration.points_per_second / steps.mean(), calibration


def read_pdf(path):
    """Read one recording, joining its pages. Raises EcgError if anything disagrees."""
    leads, places, first, header = {}, {}, None, None
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            try:
                page_leads, page_places, rate, calibration = read_page(page)
                page_header = read_header(page.extract_text())
                if first is None:
                    first, header = (rate, calibration), page_header
                elif page_header != header:
                    raise EcgError("the header differs from page 1, so this may be another recording")
                elif abs(rate / first[0] - 1) > 0.001:
                    raise EcgError("the time scale differs from page 1")
                repeated = sorted(set(leads) & set(page_leads))
                if repeated:
                    raise EcgError(f"leads repeated from an earlier page: {repeated}")
                if leads and len(next(iter(leads.values()))) != len(next(iter(page_leads.values()))):
                    raise EcgError("the recording length differs from page 1")
            except EcgError as error:
                raise EcgError(f"page {number}: {error}") from None
            leads.update(page_leads)
            places.update(page_places)
    if first is None:
        raise EcgError("the PDF has no pages")

    leads = {name: leads[name] for name in LEADS if name in leads}
    recording = Recording(leads, first[0], first[1], header, places, limb_error(leads))
    if recording.limb_error_mv is None:
        recording.warnings.append("limb leads incomplete: lead names not cross-checked")
    elif recording.limb_error_mv > LIMB_TOLERANCE_MV:
        raise EcgError(f"the limb leads contradict each other by {recording.limb_error_mv:.3f} mV; "
                       "a lead name or zero line is wrong")
    missing = [name for name in LEADS if name not in leads]
    if missing:
        recording.warnings.append(f"missing leads: {', '.join(missing)}")
    return recording

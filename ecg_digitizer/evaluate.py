"""Score image digitizers against the exact signal taken from the PDF's vectors.

    python evaluate.py data/*.pdf --save-images output/images
    external/venv/bin/python raster_modern.py output/images output/modern
    python evaluate.py data/*.pdf --modern output/modern

The first two lines are only needed for the pretrained model. Both methods see the
same pixels.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import damage
import raster_classic
from errors import EcgError
from vector import LEADS, read_pdf

CLOSE_MV = 0.1        # 1 mm on paper
PAGE_SHIFT_S = 0.5    # allowed start offset for the whole page: images don't mark where time starts
SHIFT_S = 0.04        # allowed extra offset per lead
TIMINGS = ("own scale", "10 s")   # time from the measured grid, or stretched to a known 10 s


def visibility(recording, page):
    """{lead: (visible, crossing)} per sample, from the page geometry.

    Not visible: the page cuts that part off. Crossing: another trace touches it.
    """
    places = {n: p for n, p in recording.places.items() if p.page == page}
    height = {n: p.zero - recording.leads[n] * recording.calibration.points_per_mv
              for n, p in places.items()}
    low = {n: np.minimum(y, np.roll(y, 1)) - 0.7 for n, y in height.items()}
    high = {n: np.maximum(y, np.roll(y, 1)) + 0.7 for n, y in height.items()}
    result = {}
    for name, place in places.items():
        touching = np.zeros(len(height[name]), bool)
        for other in places:
            if other != name:
                touching |= (low[name] <= high[other]) & (low[other] <= high[name])
        near = np.convolve(touching, np.ones(5), "same") > 0
        result[name] = (height[name] > place.box[1], near)
    return result


def align(truth, sample_rate, seconds, millivolts, visible):
    """A trace at the true sample times, after the best small shift in time and voltage.

    None when almost nothing was found.
    """
    time = np.arange(len(truth)) / sample_rate
    good = np.isfinite(millivolts)
    if good.sum() < 10:
        return None
    best, smallest = None, np.inf
    for shift in np.arange(-SHIFT_S, SHIFT_S + 1e-9, 0.002):
        at = np.interp(time + shift, seconds[good], millivolts[good], np.nan, np.nan)
        # Don't let interpolation hide a gap in the trace.
        index = np.clip(np.round((time + shift - seconds[0]) / (seconds[1] - seconds[0])).astype(int), 0, len(seconds) - 1)
        at[~good[index]] = np.nan
        used = np.isfinite(at) & visible
        if used.sum() < 10:
            continue
        at -= np.median((at - truth)[used])
        size = np.mean(np.abs((at - truth)[used]))
        if size < smallest:
            best, smallest = at, size
    return best


def score(truth, sample_rate, seconds, millivolts, visible, crossing):
    """Compare one lead with the exact signal. Lost parts count as a flat line."""
    both = visible & crossing
    at = align(truth, sample_rate, seconds, millivolts, visible)
    if at is None:
        at = np.full(len(truth), np.nan)
    found = np.isfinite(at) & visible
    near = found & (np.abs(np.nan_to_num(at, nan=99) - truth) < CLOSE_MV)
    error = (np.where(found, at, np.median(truth[visible])) - truth)[visible]
    power = np.sum((truth[visible] - truth[visible].mean()) ** 2)
    flat = np.ptp(truth[visible]) < 0.001   # a disconnected lead has no signal to compare with
    noise = max(np.sum(error ** 2), 1e-12)
    return {"found": float(found[visible].mean()),
            "close": float(near[visible].mean()),
            "rms_uv": float(1000 * np.sqrt(np.mean(error ** 2))),
            "snr_db": float(10 * np.log10(power / noise)) if not flat else None,
            "close_crossing": float(near[both].mean()) if both.any() else None}


def start_together(recording, names, signals):
    """Move all leads by the one start offset that fits the page best."""
    time = recording.time[:-1]
    traces = []
    for name, (seconds, mv) in zip(names, signals):
        # Fill gaps with NaN, not with a line across them.
        good = np.isfinite(mv)
        if good.sum() > 10:
            traces.append((recording.leads[name][:-1], seconds, np.where(good, mv - np.median(mv[good]), np.nan)))

    def misfit(shift):
        total = 0
        for truth, seconds, mv in traces:
            error = np.abs(np.interp(time + shift, seconds, mv, np.nan, np.nan) - (truth - np.median(truth)))
            total += np.minimum(np.nan_to_num(error, nan=0.3), 0.3).mean()   # lost parts count as wrong
        return total

    coarse = min(np.arange(-PAGE_SHIFT_S, PAGE_SHIFT_S + 1e-9, 0.01), key=lambda s: (round(misfit(s), 9), abs(s)))
    return [(seconds - coarse, mv) for seconds, mv in signals]


def score_page(recording, page, signals):
    """`signals` is a list of (seconds, millivolts), one per lead from top to bottom."""
    names = [n for n in LEADS if n in recording.places and recording.places[n].page == page]
    seen = visibility(recording, page)
    signals = start_together(recording, names, signals)
    return {name: score(recording.leads[name][:-1], recording.sample_rate, *signal,
                        seen[name][0][:-1], seen[name][1][:-1])
            for name, signal in zip(names, signals)}


def summary(scores):
    def middle(key):
        values = [s[key] for s in scores.values() if s[key] is not None]
        return float(np.median(values)) if values else None
    crossing = [s["close_crossing"] for s in scores.values() if s["close_crossing"] is not None]
    return {"found": float(np.mean([s["found"] for s in scores.values()])),
            "close": float(np.mean([s["close"] for s in scores.values()])),
            "rms_uv": middle("rms_uv"), "snr_db": middle("snr_db"),
            "close_crossing": float(np.mean(crossing)) if crossing else None}


def flat_line(recording, page, rows):
    """What a digitizer would score by drawing a straight line. A result has to beat this."""
    time = recording.time
    return summary(score_page(recording, page, [(time, np.zeros(len(time)))] * rows))


def set_length(signals, seconds):
    """Stretch the traces to a known length, instead of trusting the measured time scale."""
    return [(time * seconds / time[-1], mv) for time, mv in signals]


def image_name(path, page, case):
    return f"{Path(path).stem}~{page}~{case}"


def read_modern(path, names):
    """The pretrained model's traces, and what it made of the page."""
    saved = np.load(path)
    if str(saved["error"]):
        raise EcgError(str(saved["error"]))
    rows, raw = saved["rows"], saved["raw"]
    # The model cuts off columns with fewer than 3 traces, then stretches to 5000 samples.
    used = np.flatnonzero(np.isfinite(raw).sum(axis=0) >= 3)
    if len(used) < 2:
        raise EcgError(f"only {len(raw)} of {len(names)} traces found")
    time = np.linspace(0, (used[-1] - used[0]) * float(saved["mm_x"]) / 25, rows.shape[1])
    # Like the classic method, it is told the order of the leads. That only helps if it
    # found the right number of rows; if not, keep the names it chose itself.
    lines = rows if len(rows) == len(names) else [saved["lines"][LEADS.index(n)] for n in names]
    return [(time, line) for line in lines], f"{saved['layout']}, {len(rows)} rows"


def evaluate_page(job):
    path, page, modern = job
    recording = read_pdf(path)
    names = [n for n in LEADS if n in recording.places and recording.places[n].page == page]
    base = {"file": Path(path).stem, "page": page + 1}
    results = [{**base, "case": "", "method": "flat line", "timing": TIMINGS[0], **flat_line(recording, page, len(names))}]
    methods = {"classic": lambda case: (raster_classic.digitize(damage.make(recording, path, page, case), len(names)), "")}
    if modern:
        methods["modern"] = lambda case: read_modern(Path(modern) / f"{image_name(path, page, case)}.npz", names)
    for case in damage.CASES:
        for method, digitize in methods.items():
            row = {**base, "case": case, "method": method}
            try:
                signals, note = digitize(case)
            except EcgError as problem:
                nothing = [(recording.time, np.full(len(recording.time), np.nan))] * len(names)
                lost = summary(score_page(recording, page, nothing))
                results += [{**row, "timing": t, **lost, "note": str(problem)} for t in TIMINGS]
                continue
            for timing in TIMINGS:
                timed = set_length(signals, recording.time[-1]) if timing == "10 s" else signals
                results.append({**row, "timing": timing, **summary(score_page(recording, page, timed)), "note": note})
    return results


def save_images(pdfs_and_pages, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for path, page in pdfs_and_pages:
        recording = read_pdf(path)
        for case in damage.CASES:
            cv2.imwrite(str(folder / f"{image_name(path, page, case)}.png"), damage.make(recording, path, page, case))
    print(f"Saved {len(pdfs_and_pages) * len(damage.CASES)} images in {folder}")


def show(results):
    print(f"{'':32}{'found':>7}{'close':>7}{'crossing':>10}{'error uV':>10}{'SNR dB':>8}")
    for row in results:
        if row["timing"] != TIMINGS[0]:
            continue
        if not row["case"]:
            print(f"{row['file']} page {row['page']}")
        cells = [row.get(k) for k in ("found", "close", "close_crossing", "rms_uv", "snr_db")]
        text = ["-" if v is None else f"{v:.0%}" if i < 3 else f"{v:.0f}" if i == 3 else f"{v:.1f}"
                for i, v in enumerate(cells)]
        print(f"  {row['case'] + ' ' + row['method']:30}{text[0]:>7}{text[1]:>7}{text[2]:>10}{text[3]:>10}{text[4]:>8}"
              f"  {row.get('note', '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdfs", nargs="+")
    parser.add_argument("-o", "--output", default="output/image_scores.csv")
    parser.add_argument("--modern", help="folder of results from raster_modern.py")
    parser.add_argument("--save-images", help="only save the test images in this folder")
    args = parser.parse_args()
    pages = [(path, page) for path in args.pdfs
             for page in sorted({p.page for p in read_pdf(path).places.values()})]
    if args.save_images:
        return save_images(pages, args.save_images)
    with ProcessPoolExecutor(4) as pool:
        results = [row for rows in pool.map(evaluate_page, [(*p, args.modern) for p in pages]) for row in rows]

    columns = ["file", "page", "case", "method", "timing", "found", "close", "close_crossing", "rms_uv", "snr_db", "note"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in results)
    show(results)
    print(f"\nTime comes from the grid each method measured. The CSV also has scores for traces "
          f"stretched to 10 s.\nclose = within {CLOSE_MV} mV. Saved {args.output}")


if __name__ == "__main__":
    main()

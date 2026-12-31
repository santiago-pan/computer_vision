"""Draw the README figures. Only the grid area and the traces are shown, never a page header.

    python figure.py data/b_12_leads.pdf --case "clean 200 dpi" --hero data/b_6_leads.pdf 2
"""
import argparse
import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import damage
import evaluate
import raster_classic
from vector import LEADS, read_pdf

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
COLOURS = {"classic": "#f47230", "modern": "#257de0"}
NAMES = {"classic": "Classic (OpenCV)", "modern": "Pretrained AI"}
PAGES = [("b_6_leads", "2", "B, 6 leads, page 2\nno crossings"), ("b_6_leads", "1", "B, 6 leads, page 1\nsome crossings"),
         ("a", "1", "A, 12 leads\ndrift, noise"), ("b_12_leads", "1", "B, 12 leads\nmany crossings")]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT})


def hero(pdf, page, seconds, output):
    """A simulated phone photo of the first seconds of a page, and what the classic method reads from it."""
    recording = read_pdf(pdf)
    names = [n for n in LEADS if n in recording.places and recording.places[n].page == page]
    place = recording.places[names[0]]
    dpi, cal = 200, recording.calibration
    sheet = damage.page_image(recording, pdf, page, dpi)
    edge = round(damage.MARGIN * sheet.shape[1] / (1 + 2 * damage.MARGIN))
    grid = sheet[edge:-edge, edge:-edge]
    grid = grid[:, :round((place.x - place.box[0] + seconds * cal.points_per_second) * dpi / 72)]
    sheet = cv2.copyMakeBorder(grid, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=(255,) * 3)
    photo = damage.photo(sheet)
    found = raster_classic.digitize(photo, len(names), cal.speed, cal.gain)

    fig, (left, right) = plt.subplots(1, 2, figsize=(13.5, 6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.14})
    left.imshow(photo[:, :, ::-1])
    left.axis("off")
    left.set_title("Photo in", loc="left", fontsize=15, fontweight="bold", color=INK, pad=12)
    right.set_title("Signal out", loc="left", fontsize=15, fontweight="bold", color=INK, pad=12)
    levels = np.array([-recording.places[n].zero / cal.points_per_mv for n in names])
    for name, level, (time, mv) in zip(names, levels, found):
        right.plot(time, mv + level, color=COLOURS["classic"], lw=1.6)
        right.text(-0.06, level, name, ha="right", va="center", color=INK, fontsize=11)
    corner = seconds + 0.12
    right.plot([corner, corner], [levels[-1], levels[-1] + 1], color=INK, lw=2)
    right.text(corner + 0.05, levels[-1] + 0.5, "1 mV", va="center", color=INK)
    right.set_xlim(-0.35, seconds + 0.45)
    right.set_xticks(range(int(seconds) + 1))
    right.set_yticks([])
    right.set_xlabel("seconds")
    right.grid(axis="x", color=GRID)
    right.spines[:].set_visible(False)
    right.tick_params(length=0)
    fig.savefig(output, dpi=130, facecolor="white", bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def traces(pdf, page, case, modern, window, output):
    """The exact signal in grey, with each method's version on top."""
    recording = read_pdf(pdf)
    names = [n for n in LEADS if n in recording.places and recording.places[n].page == page]
    seen = evaluate.visibility(recording, page)
    signals = {"classic": raster_classic.digitize(damage.make(recording, pdf, page, case), len(names)),
               "modern": evaluate.read_modern(Path(modern) / f"{evaluate.image_name(pdf, page, case)}.npz", names)[0]}
    time = recording.time[:-1]
    part = (time >= window[0]) & (time <= window[1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 7.5), sharey=True)
    for axis, (method, found) in zip(axes, signals.items()):
        found = evaluate.start_together(recording, names, found)
        for name, (seconds, mv) in zip(names, found):
            place, truth = recording.places[name], recording.leads[name][:-1]
            visible = seen[name][0][:-1]
            level = -place.zero / recording.calibration.points_per_mv      # keep the page's layout
            axis.plot(time[part], np.where(visible, truth, np.nan)[part] + level, color="#c4c4c4", lw=4,
                      solid_capstyle="round", label="Exact signal" if name == names[0] else None)
            at = evaluate.align(truth, recording.sample_rate, seconds, mv, visible)
            if at is not None:
                axis.plot(time[part], np.where(visible, at, np.nan)[part] + level, color=COLOURS[method], lw=1.3,
                          label=NAMES[method] if name == names[0] else None)
            if axis is axes[0]:
                axis.text(window[0] - 0.04, level, name, ha="right", va="center", color=INK)
        axis.set_xlim(*window)
        axis.set_yticks([])
        axis.set_xlabel("seconds")
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
        axis.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=130, facecolor="white")
    plt.close(fig)


def scores(table, output):
    """Signal-to-noise for every page and kind of damage. 0 dB is what a flat line gets."""
    with open(table) as handle:
        rows = [r for r in csv.DictReader(handle) if r["case"] and r["timing"] == evaluate.TIMINGS[0]]
    cases = list(damage.CASES)
    low = -5
    fig, axes = plt.subplots(1, len(PAGES), figsize=(13, 4.6), sharey=True, sharex=True)
    for axis, (file, page, title) in zip(axes, PAGES):
        axis.axvline(0, color=SOFT, lw=1)
        for y, case in enumerate(cases):
            points = {}
            for row in rows:
                if (row["file"], row["page"], row["case"]) == (file, page, case):
                    points[row["method"]] = max(float(row["snr_db"]), low) if row["snr_db"] else low
            axis.plot(list(points.values()), [y] * len(points), color="#d0d0d0", lw=2, zorder=1)
            for method, value in points.items():
                axis.scatter(value, y, s=64, color=COLOURS[method], edgecolor="white", linewidth=1.5, zorder=2,
                             marker="o" if method == "modern" else "D", label=NAMES[method] if y == 0 else None)
        axis.set_title(title, fontsize=10, color=INK, loc="left")
        axis.grid(axis="x", color=GRID)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0)
    axes[0].set_yticks(range(len(cases)), cases)
    axes[0].invert_yaxis()
    axes[0].set_xlim(low - 1.5, None)
    fig.supxlabel("signal-to-noise ratio, dB (higher is better; a flat line gets 0)", fontsize=10, color=SOFT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output, dpi=130, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--hero", nargs=2, metavar=("PDF", "PAGE"), help="also draw the photo-to-signal image")
    parser.add_argument("--case", default="photo", choices=list(damage.CASES))
    parser.add_argument("--window", type=float, nargs=2, default=(3.2, 6.2), help="seconds to draw")
    parser.add_argument("--modern", default="output/modern")
    parser.add_argument("--table", default="output/image_scores.csv")
    parser.add_argument("-o", "--output", default="results")
    args = parser.parse_args()
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    if args.hero:
        hero(args.hero[0], int(args.hero[1]) - 1, 5, folder / "hero.png")
    traces(args.pdf, args.page - 1, args.case, args.modern, args.window, folder / "traces.png")
    scores(args.table, folder / "scores.png")
    print(f"Saved the figures in {folder}")


if __name__ == "__main__":
    main()

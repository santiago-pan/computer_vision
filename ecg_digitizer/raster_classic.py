"""Route B, 2012 style: trace ECG leads from an image with colour rules.

    straighten the grid -> measure its spacing -> keep the dark ink
    -> find the cheapest path through the ink for each trace

It needs a red or pink grid, black traces, and leads stacked one per row. The
caller says how many rows there are; reading the labels is left out.
"""
import cv2
import numpy as np

from errors import EcgError


def _pinkness(image):
    """How much redder than green each pixel is, whatever the light."""
    blue, green, red = [c.astype(np.float32) for c in cv2.split(image)]
    return (red - np.minimum(green, blue)) / np.maximum(red, 1)


def straighten(image):
    """Find the grid's four corners and warp it to a flat rectangle."""
    pink = (_pinkness(image) > 0.08).astype(np.uint8)
    size = max(3, image.shape[1] // 60) | 1
    filled = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    outlines, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not outlines:
        raise EcgError("no pink grid found")
    hull = cv2.convexHull(max(outlines, key=cv2.contourArea))
    if cv2.contourArea(hull) < 0.2 * image.shape[0] * image.shape[1]:
        raise EcgError("the grid is too small in this image")
    for tolerance in np.arange(0.01, 0.1, 0.005):
        corners = cv2.approxPolyDP(hull, tolerance * cv2.arcLength(hull, True), True)
        if len(corners) == 4:
            break
    else:
        raise EcgError("the grid doesn't have four clear corners")
    corners = corners[:, 0].astype(np.float32)
    total, difference = corners.sum(axis=1), corners[:, 1] - corners[:, 0]
    corners = corners[[total.argmin(), difference.argmin(), total.argmax(), difference.argmax()]]
    top_left, top_right, bottom_right, bottom_left = corners
    width = round(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = round(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))
    flat = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, flat), (width, height),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _rhythm(image, axis, spacing):
    """How strongly the grid repeats at each candidate spacing, in pixels."""
    profile = _pinkness(image).mean(axis=axis)
    profile = profile - cv2.blur(profile.reshape(1, -1), (len(profile) // 20 | 1, 1)).ravel()
    padded = 16 * len(profile)
    power = np.abs(np.fft.rfft(profile * np.hanning(len(profile)), padded))
    frequency = np.arange(len(power)) / padded
    # Every 5th and 10th line is stronger, so all three rhythms must be present.
    twenty, ten, five, one = [np.interp(k / spacing, frequency, power) for k in (0.05, 0.1, 0.2, 1.0)]
    # Nothing repeats every 20 lines. If something does, this is half the true spacing.
    return five * one * ten ** 2 / (ten + twenty + 1e-12)


def grid_spacing(image):
    """Pixels per millimetre along x and y."""
    height, width = image.shape[:2]
    spacing = np.geomspace(width / 330, width / 80, 6000)
    across, down = _rhythm(image, 0, spacing), _rhythm(image, 1, spacing)
    # Judge both directions together: one alone can lock on to half the spacing. A
    # tilted photo stretches them differently, but by less than 12%.
    reach = int(np.log(1.12) / np.log(spacing[1] / spacing[0]))
    window = np.ones((1, 2 * reach + 1), np.uint8)
    nearby = cv2.dilate(down.reshape(1, -1), window, borderType=cv2.BORDER_CONSTANT, borderValue=0).ravel()
    best = int((across * nearby).argmax())
    start = max(best - reach, 0)
    return spacing[best], spacing[start + int(down[start:best + reach + 1].argmax())]


def find_ink(image, mm):
    """Brightness relative to the paper around it: near 1 for paper, near 0 for black.

    Red grid lines are bright in the red channel, so they vanish here.
    """
    red = image[:, :, 2].astype(np.float32)
    paper = cv2.blur(cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((int(3 * mm) | 1,) * 2)), (int(5 * mm) | 1,) * 2)
    darkness = red / np.maximum(paper, 1)
    # JPEG compression can darken the grid. A grid line crosses the whole page, so
    # even the brighter part of its row or column is dark, and dividing by that
    # removes it. A heartbeat fills only part of a column, so it stays. Levels near
    # black are a flat trace, not a grid line.
    for axis in (1, 0):
        lines = np.percentile(darkness, 80, axis=axis, keepdims=True)
        darkness = darkness / np.where(lines < 0.45, 1, lines)
    return darkness


def _runs(column):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], column.astype(np.int8), [0]])))
    return edges[::2], edges[1::2]    # first pixel, and one past the last


def _find_path(columns, row, rows, start, own, others, share, mm, line):
    """Cheapest left-to-right path through the ink: one run of ink per column.

    Jumping across white paper is expensive, bending is a little expensive, and
    so is sharing a thin line that another trace already uses. Leads normally stay in
    page order, so when a column shows every row separately, leaving this trace's
    place costs a little too. `own` is the usual height of this trace.
    """
    back = []
    cost = speed = None
    for x, (top, bottom, middle) in enumerate(columns):
        # The first and last runs are the page edges, for peaks that are cut off.
        here = 0.002 * np.abs(middle - own) / mm
        here[[0, -1]] += 0.5
        if len(middle) == rows + 2:
            here += 0.1 * np.abs(np.arange(len(middle)) - 1 - row)
        thin = bottom - top < 3 * line
        for other in others:
            if other is not None:
                here[other[x]] += share if thin[other[x]] else share / 30
        if cost is None:
            cost, speed = here + np.abs(middle - start) / mm * 5, np.zeros(len(middle))
            back.append(None)
        else:
            old_top, old_bottom, old_middle = columns[x - 1]
            gap = np.maximum(np.maximum(top[None] - old_bottom[:, None], old_top[:, None] - bottom[None]), 0)
            move = middle[None] - old_middle[:, None]
            bend = np.minimum(np.abs(move - speed[:, None]) / mm, 2)
            total = cost[:, None] + 5 * gap / mm + 0.1 * bend + here[None]
            best = total.argmin(axis=0)
            pick = np.arange(len(middle))
            speed = 0.6 * speed[best] + 0.4 * move[best, pick]
            cost = total[best, pick]
            back.append(best)
    path = [int(cost.argmin())]
    for best in back[:0:-1]:
        path.append(int(best[path[-1]]))
    return path[::-1]


def follow(ink, rows, mm):
    """Heights of each trace in each column (NaN where lost), and the first column."""
    height, width = ink.shape
    # Labels and captions are small separate blobs; traces are wide.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(count, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_WIDTH] > 12 * mm
    ink = keep[labels]

    # The traces all start at the same place: the first column with every row inked.
    counts = np.array([len(_runs(ink[:, x])[0]) for x in range(width)])
    starts = np.flatnonzero(counts[:width // 2] >= rows)
    if len(starts) == 0 or starts[0] - np.flatnonzero(counts)[0] > 10 * mm:
        raise EcgError(f"fewer than {rows} separate traces found")
    first = int(starts[0])
    # Stop while most rows still have ink, or the search is forced to swap traces.
    last = int(np.flatnonzero(counts >= 0.8 * rows)[-1])
    top, bottom = _runs(ink[:, first])
    longest = np.sort(np.argsort(bottom - top)[::-1][:rows])
    begin = (top[longest] + bottom[longest] - 1) / 2

    columns, sizes = [], []
    for x in range(first, last + 1):
        top, bottom = _runs(ink[:, x])
        sizes.extend(bottom - top)
        top = np.concatenate([[-1], top, [height]])
        bottom = np.concatenate([[0], bottom, [height + 1]])
        columns.append((top, bottom, (top + bottom - 1) / 2))
    line = float(np.percentile(sizes, 30))   # thickness of a flat trace

    # Let every trace find its own way first, then push them apart step by step.
    # Starting with a strong push would lock in early mistakes.
    paths, own = [None] * rows, begin.copy()
    for share in (0, 0.05, 0.2, 0.6):
        for row in range(rows):
            others = paths[:row] + paths[row + 1:]
            paths[row] = _find_path(columns, row, rows, begin[row], own[row], others, share, mm, line)
        own = np.array([np.median([c[2][p] for c, p in zip(columns, path)]) for path in paths])

    traces = np.full((rows, width), np.nan)
    for row, path in enumerate(paths):
        traces[row, first:last + 1] = _heights(columns, path, paths[:row] + paths[row + 1:], line)
    return traces, first


def _heights(columns, path, others, line):
    """Turn runs of ink into one height per column."""
    top, bottom, middle = (np.array([c[k][p] for c, p in zip(columns, path)], float) for k in range(3))
    edge = np.array([p in (0, len(c[0]) - 1) for c, p in zip(columns, path)])
    shared = np.array([any(o[x] == p for o in others) for x, p in enumerate(path)])
    heights = middle.copy()
    # A tall run is a steep stroke. Its middle is right, except at a peak, where
    # the neighbouring columns both lie on the same side.
    half = (line - 1) / 2
    before, after = np.roll(middle, 1), np.roll(middle, -1)
    tall = bottom - top > 1.8 * line
    up, down = tall & (before > middle) & (after > middle), tall & (before < middle) & (after < middle)
    heights[up], heights[down] = top[up] + half, bottom[down] - 1 - half
    # Where traces merge, bridge from the clear parts, staying inside the ink.
    clear = ~shared & ~edge
    if clear.sum() > 1:
        x = np.arange(len(path))
        bridge = np.interp(x, x[clear], heights[clear])
        heights[shared] = np.clip(bridge, top + half, np.maximum(bottom - 1 - half, top + half))[shared]
    heights[edge] = np.nan
    return heights


def digitize(image, rows, speed=25, gain=10):
    """[(seconds, millivolts)] for each row, top to bottom. 0 mV is the row's median."""
    flat = straighten(image)
    mm_x, mm_y = grid_spacing(flat)
    darkness = find_ink(flat, (mm_x + mm_y) / 2)
    # Blurred ink is faint, so go halfway between it and the paper.
    limit = max(0.6, (1 + np.percentile(darkness, 1)) / 2)
    traces, first = follow(darkness < limit, rows, (mm_x + mm_y) / 2)
    end = np.flatnonzero(np.isfinite(traces).sum(axis=0) >= max(1, rows // 2))[-1] + 1
    seconds = np.arange(end - first) / (mm_x * speed)
    return [(seconds, (np.nanmedian(t) - t[first:end]) / (mm_y * gain)) for t in traces]

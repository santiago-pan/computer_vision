"""Synthetic robustness benchmark: AKAZE (2019) vs. ALIKED + LightGlue.

Each banknote is rendered into a background photo with a known pose, then one
condition is made progressively harder (tilt, size, blur, occlusion, low light,
in-plane rotation) while the others stay mild. A detection counts as correct
when it names the right note and its outline is within 5% of the true outline.

Usage:
    python benchmark.py            # full run (1,068 scenes), ~20 min on an Apple M-series GPU
    python benchmark.py --quick    # 1 sample per level, for a smoke test
Writes results/benchmark.json and results/robustness.png.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from matchers import AkazeMatcher, LightGlueMatcher, REFERENCES, load_references

FRAME_W, FRAME_H = 1280, 720

# Higher-resolution photos used to render the scenes (the references are separate files)
SCENE_SOURCES = {
    'NT$100 front': 'nt100f.jpg', 'NT$100 back': 'nt100b.jpg',
    'NT$1000 front': 'nt1000f.jpg', 'NT$1000 back': 'nt1000b.jpg',
    '£5': 'gbp5.jpg', '€20': 'eur20.jpg', '€50': 'eur50.jpg', '100 CZK': 'czk100.jpg',
}
DISTRACTORS = ['nt500f.jpg', 'nt500b.jpg']  # a real note with no reference: must not be named

# Photos already in this repository, used as cluttered backgrounds
BACKGROUNDS = [
    '../products_detector/products/estante1.jpg',
    '../products_detector/products/estante2.jpg',
    '../products_detector/products/estante3.jpg',
    '../neural_style_transfer/tensorflow1/images/content_1.jpg',
    '../neural_style_transfer/tensorflow1/images/content_3.jpg',
    '../neural_style_transfer/tensorflow1/images/content_4.jpg',
    '../galaxy/nebula.jpeg',
]

# condition -> (levels, axis label)
CONDITIONS = {
    'tilt': ([0, 20, 35, 50, 60, 70, 78], 'Camera tilt (degrees)'),
    'size': ([0.6, 0.4, 0.28, 0.2, 0.14, 0.1, 0.07], 'Note width (fraction of frame)'),
    'blur': ([0, 6, 12, 18, 25, 35, 45], 'Motion blur (pixels)'),
    'occlusion': ([0, 0.2, 0.35, 0.5, 0.6, 0.7, 0.8], 'Note covered (fraction)'),
    'light': ([1, 0.6, 0.4, 0.25, 0.15, 0.1, 0.06], 'Brightness (fraction)'),
    'rotation': ([0, 30, 60, 90, 120, 150, 180], 'In-plane rotation (degrees)'),
}


def load_backgrounds():
    out = []
    for path in BACKGROUNDS:
        img = cv2.imread(path)
        h, w = img.shape[:2]
        s = max(FRAME_W / w, FRAME_H / h)
        img = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_AREA)
        y, x = (img.shape[0] - FRAME_H) // 2, (img.shape[1] - FRAME_W) // 2
        out.append(img[y:y + FRAME_H, x:x + FRAME_W])
    return out


def rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def note_corners_in_frame(aspect, tilt, tilt_axis, rotation, size, rng):
    """Project a flat note through a pinhole camera; return its 4 corners in the frame."""
    w, h = 1.0, aspect
    pts = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    # Tilt about an in-plane axis at a random angle, then rotate in the image plane
    R = rot('z', rotation) @ rot('z', tilt_axis) @ rot('x', tilt) @ rot('z', -tilt_axis)
    cam = (R @ pts.T).T + np.array([0, 0, 2.0])
    proj = cam[:, :2] / cam[:, 2:3]
    # Scale so the note's projected width matches the requested size, then place it
    span = proj.max(0) - proj.min(0)
    s = size * FRAME_W / max(span[0], 1e-6)
    proj = (proj - proj.mean(0)) * s
    span = proj.max(0) - proj.min(0)
    if span[1] > 0.95 * FRAME_H:  # keep tall poses inside the frame
        proj *= 0.95 * FRAME_H / span[1]
        span = proj.max(0) - proj.min(0)
    lo = -proj.min(0)
    hi = np.array([FRAME_W, FRAME_H]) - proj.max(0)
    return proj + rng.uniform(lo, np.maximum(lo, hi))


def motion_blur(img, length, angle):
    if length < 2:
        return img
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1), (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def render(note, bg, rng, tilt=None, size=None, blur=0, occlusion=0.0, light=1.0, rotation=None,
           occluders=None):
    """Composite `note` into `bg`; return (frame, true corners)."""
    h, w = note.shape[:2]
    tilt = rng.uniform(0, 20) if tilt is None else tilt
    size = rng.uniform(0.4, 0.5) if size is None else size
    rotation = rng.uniform(-20, 20) if rotation is None else rotation * rng.choice([-1, 1])
    corners = note_corners_in_frame(h / w, tilt, rng.uniform(0, 180), rotation, size, rng).astype(np.float32)

    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    warped = cv2.warpPerspective(note, H, (FRAME_W, FRAME_H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (FRAME_W, FRAME_H))
    frame = bg.copy()
    frame[mask > 127] = warped[mask > 127]

    if occlusion > 0:
        # Cover a band of the note, from a random edge, with a patch of another photo
        band = np.zeros((h, w), np.uint8)
        side = rng.integers(4)
        if side == 0:
            band[:, :int(w * occlusion)] = 255
        elif side == 1:
            band[:, w - int(w * occlusion):] = 255
        elif side == 2:
            band[:int(h * occlusion)] = 255
        else:
            band[h - int(h * occlusion):] = 255
        band = cv2.warpPerspective(band, H, (FRAME_W, FRAME_H)) > 127
        patch = occluders[rng.integers(len(occluders))]
        frame[band] = np.roll(patch, rng.integers(FRAME_W), axis=1)[band]

    frame = motion_blur(frame, int(blur), rng.uniform(0, 180))
    if light < 1:
        noise = rng.normal(0, 4, frame.shape)
        frame = np.clip(frame.astype(np.float32) * light + noise, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), corners


def corner_error(det, truth):
    """Mean corner distance as a fraction of the true outline's diagonal (order-free)."""
    best = min(np.linalg.norm(np.roll(det, k, 0) - truth, axis=1).mean() for k in range(4))
    diag = np.linalg.norm(truth.max(0) - truth.min(0))
    return best / diag


def evaluate(matchers, scenes):
    rows = []
    for scene in scenes:
        row = {k: v for k, v in scene.items() if k not in ('frame', 'corners')}
        for key, m in matchers.items():
            t = time.perf_counter()
            det = m.identify(scene['frame'])
            ms = (time.perf_counter() - t) * 1000
            if scene['name'] is None:
                ok = det is None
            else:
                ok = det is not None and det.name == scene['name'] and \
                    corner_error(det.corners, scene['corners']) < 0.05
            row[key] = {'ok': bool(ok), 'pred': det.name if det else None, 'ms': ms}
        rows.append(row)
    return rows


def make_scenes(samples, seed=0):
    rng = np.random.default_rng(seed)
    bgs = load_backgrounds()
    notes = {name: cv2.imread(os.path.join('images/scenes', f)) for name, f in SCENE_SOURCES.items()}
    scenes = []
    for cond, (levels, _) in CONDITIONS.items():
        for level in levels:
            for name, note in notes.items():
                for _ in range(samples):
                    bi = rng.integers(len(bgs))
                    others = [b for i, b in enumerate(bgs) if i != bi]
                    frame, corners = render(note, bgs[bi], rng, occluders=others, **{cond: level})
                    scenes.append({'condition': cond, 'level': level, 'name': name,
                                   'frame': frame, 'corners': corners})
    # Negatives: an unknown note (NT$500) and empty backgrounds must give no detection
    for f in DISTRACTORS:
        note = cv2.imread(os.path.join('images/scenes', f))
        for _ in range(8 * samples):
            frame, _ = render(note, bgs[rng.integers(len(bgs))], rng)
            scenes.append({'condition': 'unknown note', 'level': 0, 'name': None, 'frame': frame, 'corners': None})
    for _ in range(4 * samples):
        scenes.append({'condition': 'empty', 'level': 0, 'name': None,
                       'frame': bgs[rng.integers(len(bgs))], 'corners': None})
    return scenes


def plot(rows, labels, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {'akaze': '#eb6834', 'lightglue': '#2a78d6'}
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#c3c2b7', 'axes.labelcolor': '#52514e',
                         'xtick.color': '#52514e', 'ytick.color': '#52514e'})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), facecolor='#fcfcfb')
    for ax, (cond, (levels, xlabel)) in zip(axes.flat, CONDITIONS.items()):
        ax.set_facecolor('#fcfcfb')
        for key in ('akaze', 'lightglue'):
            rates = [np.mean([r[key]['ok'] for r in rows if r['condition'] == cond and r['level'] == lv])
                     for lv in levels]
            ax.plot(range(len(levels)), np.array(rates) * 100, color=colors[key], lw=2,
                    marker='o', ms=6, mec='#fcfcfb', mew=1.5, label=labels[key])
        ax.set_xticks(range(len(levels)), [f'{lv:g}' for lv in levels])
        ax.set_xlabel(xlabel)
        ax.set_ylim(-4, 104)
        ax.set_yticks([0, 50, 100], ['0%', '50%', '100%'])
        ax.grid(axis='y', color='#e8e7e2', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_title(cond.capitalize(), loc='left', fontsize=11, color='#0b0b0b', fontweight='bold')
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper right', ncol=2, frameon=False, fontsize=10)
    fig.suptitle('Banknotes correctly identified and outlined, as each condition gets harder',
                 x=0.01, ha='left', fontsize=13, color='#0b0b0b')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110, facecolor=fig.get_facecolor())


def summarize(rows, keys):
    out = {}
    for key in keys:
        pos = [r for r in rows if r['name'] is not None]
        neg = [r for r in rows if r['name'] is None]
        out[key] = {
            'accuracy': float(np.mean([r[key]['ok'] for r in pos])),
            'false_positive_rate': float(np.mean([not r[key]['ok'] for r in neg])),
            'median_ms': float(np.median([r[key]['ms'] for r in rows])),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--samples', type=int, default=3, help='scenes per note per level')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    refs = load_references()
    matchers = {'akaze': AkazeMatcher(refs), 'lightglue': LightGlueMatcher(refs)}
    labels = {k: m.label for k, m in matchers.items()}

    scenes = make_scenes(1 if args.quick else args.samples)
    print(f'{len(scenes)} scenes, {len(REFERENCES)} references')
    rows = evaluate(matchers, scenes)

    os.makedirs(args.out, exist_ok=True)
    summary = summarize(rows, matchers)
    with open(os.path.join(args.out, 'benchmark.json'), 'w') as f:
        json.dump({'summary': summary, 'rows': rows}, f, indent=1, ensure_ascii=False)
    plot(rows, labels, os.path.join(args.out, 'robustness.png'))

    for key, s in summary.items():
        print(f"{labels[key]:<20} accuracy {s['accuracy']:.1%}   false positives "
              f"{s['false_positive_rate']:.1%}   {s['median_ms']:.0f} ms/frame")


if __name__ == '__main__':
    main()

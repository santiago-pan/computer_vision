"""Score the classic reader against fast-alpr on the 2004 photos.

The photos and their labels stay in assets/ (gitignored): they show real
plates. Everything written to results/ is privacy-safe: per-character
right/wrong only, and pixelated plates in images.

Usage:
    python evaluate.py
"""
import json
import os
import time

import cv2
import numpy as np

from classic import ClassicPlateReader

FRAMES = 'assets/frames'
LABELS = 'assets/labels.json'
NOISE_SERIES = ['coche1.jpg', 'coche1EfectoIluminiacion.jpg', 'coche1Ruido20%.jpg',
                'coche1Ruido30.jpg', 'coche1Ruido35.jpg']
SERIES_TITLES = ['Original', 'Lighting effect', 'Noise 20%', 'Noise 30%', 'Noise 35%']


def char_marks(pred, truth):
    """Per-position marks: 1 right, 0 wrong, -1 missing (aligned by position)."""
    return [(1 if i < len(pred) and pred[i] == c else 0 if i < len(pred) else -1)
            for i, c in enumerate(truth)]


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[-1]


class ModernReader:
    label = 'fast-alpr (YOLOv9 + CCT OCR)'

    def __init__(self):
        from fast_alpr import ALPR
        self.alpr = ALPR(detector_model='yolo-v9-t-384-license-plate-end2end',
                         ocr_model='cct-xs-v2-global-model')

    def read(self, img):
        results = self.alpr.predict(img)
        if not results:
            return '', None
        # The main car's plate is the largest detection
        r = max(results, key=lambda r: (r.detection.bounding_box.x2 - r.detection.bounding_box.x1) *
                                       (r.detection.bounding_box.y2 - r.detection.bounding_box.y1))
        b = r.detection.bounding_box
        text = (r.ocr.text if r.ocr else '').replace('_', '')
        return text, (b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1)


def pixelate(img, box, pad=0.25):
    x, y, w, h = box
    x0, y0 = max(0, int(x - pad * w)), max(0, int(y - pad * h))
    x1, y1 = min(img.shape[1], int(x + w * (1 + pad))), min(img.shape[0], int(y + h * (1 + pad)))
    roi = img[y0:y1, x0:x1]
    small = cv2.resize(roi, (max(1, roi.shape[1] // 12), max(1, roi.shape[0] // 12)), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img


def marks_strip(marks, width, label):
    """A row of coloured cells, one per plate character, plus a label."""
    strip = np.full((34, width, 3), 252, np.uint8)
    cv2.putText(strip, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    colors = {1: (122, 175, 27), 0: (72, 73, 227), -1: (200, 200, 200)}  # BGR: aqua, red, grey
    cell, gap = 18, 3
    x = width - len(marks) * (cell + gap) - 6
    for m in marks:
        cv2.rectangle(strip, (x, 8), (x + cell, 8 + cell), colors[m], -1)
        x += cell + gap
    return strip


def noise_figure(rows, frames, path):
    tiles = []
    for name, title in zip(NOISE_SERIES, SERIES_TITLES):
        r = rows[name]
        img = pixelate(frames[name].copy(), r['plate_box'])
        img = img[60:430, 95:570]  # the car, without the bystander on the left
        w = 300
        img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
        head = np.full((30, w, 3), 252, np.uint8)
        cv2.putText(head, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (11, 11, 11), 1, cv2.LINE_AA)
        tiles.append(cv2.vconcat([head, img,
                                  marks_strip(r['classic']['marks'], w, 'Classic (2004 style)'),
                                  marks_strip(r['modern']['marks'], w, 'fast-alpr (2025)')]))
    gap = np.full((tiles[0].shape[0], 8, 3), 252, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = cv2.hconcat([out, gap, t])
    cv2.imwrite(path, out)


def main():
    labels = json.load(open(LABELS))
    frames = {f: cv2.imread(os.path.join(FRAMES, f)) for f in labels}
    readers = {'classic': ClassicPlateReader(), 'modern': ModernReader()}
    for r in readers.values():
        r.read(next(iter(frames.values())))  # warm-up

    rows = {}
    for name, truth in labels.items():
        row = {}
        for key, reader in readers.items():
            t = time.perf_counter()
            out = reader.read(frames[name])
            ms = (time.perf_counter() - t) * 1000
            text, box = (out.text, out.box) if key == 'classic' else out
            row[key] = {'exact': text == truth,
                        'char_accuracy': max(0.0, 1 - edit_distance(text, truth) / len(truth)),
                        'marks': char_marks(text, truth), 'ms': ms}
            if key == 'modern':
                row['plate_box'] = box
            elif row.get('plate_box') is None:
                row['plate_box'] = box
        rows[name] = row

    os.makedirs('results', exist_ok=True)
    summary = {key: {'exact': int(sum(r[key]['exact'] for r in rows.values())),
                     'char_accuracy': float(np.mean([r[key]['char_accuracy'] for r in rows.values()])),
                     'median_ms': float(np.median([r[key]['ms'] for r in rows.values()]))}
               for key in readers}
    public = {n: {k: {kk: vv for kk, vv in v.items() if kk != 'marks'} for k, v in r.items() if k != 'plate_box'}
              for n, r in rows.items()}
    with open('results/results.json', 'w') as f:
        json.dump({'photos': len(rows), 'summary': summary, 'per_photo': public}, f, indent=1)
    noise_figure(rows, frames, 'results/noise_series.png')

    print(f"| Photo | Classic | fast-alpr |\n| --- | :---: | :---: |")
    for n, r in rows.items():
        mark = lambda d: ('✓' if d['exact'] else '✗') + f" ({d['char_accuracy']:.0%})"
        print(f"| `{n}` | {mark(r['classic'])} | {mark(r['modern'])} |")
    for key, s in summary.items():
        print(f"{key}: {s['exact']}/{len(rows)} exact, {s['char_accuracy']:.0%} characters, "
              f"{s['median_ms']:.0f} ms/photo")


if __name__ == '__main__':
    main()

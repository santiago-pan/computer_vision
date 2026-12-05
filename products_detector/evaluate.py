"""Compare the 2019 AKAZE detector with OWLv2 + DINOv2 + LightGlue on hand-labelled shelves.

Each of four products (one reference photo each) is searched for on three
shelf photos. Detections are scored against labels.json (see scoring.py).

Usage:
    python evaluate.py            # run everything, write results/
    python evaluate.py --cached   # redraw figures from results/raw.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from classic import ClassicDetector, merge, MIN_MATCHES
from scoring import SHELVES, average_precision, counts, load_labels, match, pr_points

COLORS = {'akaze': '#eb6834', 'owl': '#1baf7a', 'modern': '#2a78d6'}
LABELS = {'akaze': 'AKAZE sliding window (2019)', 'owl': 'OWLv2 image prompt',
          'modern': 'OWLv2 + DINOv2 + LightGlue'}
RAW = 'results/raw.json'


def run(labels):
    from modern import ModernDetector, OwlImagePrompt
    scenes = {s: cv2.imread(f'products/{s}.jpg') for s in SHELVES}
    modern = ModernDetector()
    owl = OwlImagePrompt(modern.proposals)
    raw = {'times': {'akaze': [], 'owl': [], 'modern_index': {}, 'modern_search': []}, 'dets': {}}
    for s in SHELVES:
        t = time.perf_counter()
        modern.index(scenes[s], s)
        raw['times']['modern_index'][s] = time.perf_counter() - t
    for p, v in labels.items():
        ref = cv2.imread('products/' + v['reference'])
        akaze = ClassicDetector(ref)
        for s in SHELVES:
            out = {}
            t = time.perf_counter()
            # Low threshold so every operating point can be evaluated afterwards
            out['akaze'] = [(d.box.tolist(), d.score) for d in merge(akaze.candidates(scenes[s], min_inliers=8))]
            raw['times']['akaze'].append(time.perf_counter() - t)
            t = time.perf_counter()
            out['modern'] = [(d.box.tolist(), d.score) for d in modern.candidates(ref, scenes[s], s)]
            raw['times']['modern_search'].append(time.perf_counter() - t)
            t = time.perf_counter()
            out['owl'] = [(d.box.tolist(), d.score) for d in owl.candidates(ref, scenes[s])]
            raw['times']['owl'].append(time.perf_counter() - t)
            raw['dets'][f'{p}|{s}'] = out
            print(p, s, {k: len(x) for k, x in out.items()})
    os.makedirs('results', exist_ok=True)
    for out in raw['dets'].values():
        for m in out:
            out[m] = [([round(x) for x in b], round(sc, 3)) for b, sc in out[m]]
    json.dump(raw, open(RAW, 'w'))
    return raw


def catalogue(raw, labels):
    """Variant: the four references compete, each box keeps only its best-matching product."""
    out = json.loads(json.dumps(raw))
    for s in SHELVES:
        best = {}
        for p in labels:
            for b, sc in raw['dets'][f'{p}|{s}']['modern']:
                k = tuple(round(x, 1) for x in b)
                best[k] = max(best.get(k, 0), sc)
        for p in labels:
            out['dets'][f'{p}|{s}']['catalogue'] = [
                (b, sc) for b, sc in raw['dets'][f'{p}|{s}']['modern'] if sc >= best[tuple(round(x, 1) for x in b)]]
    return out


def pooled(raw, labels, method, product=None, threshold=None):
    """Scores and outcomes pooled over shelves (and products unless one is given)."""
    scored, n = [], 0
    for p, v in labels.items():
        if product and p != product:
            continue
        for s in SHELVES:
            dets = [(b, sc) for b, sc in raw['dets'][f'{p}|{s}'][method] if threshold is None or sc >= threshold]
            o = match(dets, v['shelves'][s])
            scored += list(zip(sorted([sc for _, sc in dets], reverse=True), o))
            n += len(v['shelves'][s]['boxes'])
    return scored, n


def best_f1_threshold(raw, labels, method):
    scored, n = pooled(raw, labels, method)
    thr, prec, rec = pr_points(scored, n)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    return float(thr[int(np.argmax(f1))])


def totals(raw, labels, method, threshold):
    out = {'right': 0, 'wrong': 0, 'missed': 0}
    per = {}
    for p, v in labels.items():
        per[p] = {'right': 0, 'wrong': 0, 'missed': 0}
        for s in SHELVES:
            dets = [(b, sc) for b, sc in raw['dets'][f'{p}|{s}'][method] if sc >= threshold]
            if method.startswith('akaze'):
                dets = merge_boxes(dets)
            c = counts(dets, v['shelves'][s])
            for k in out:
                out[k] += c[k]
                per[p][k] += c[k]
    return out, per


def merge_boxes(dets):
    from classic import Detection as D
    quads = [D(np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], np.float32), sc) for b, sc in dets]
    return [(d.box.tolist(), d.score) for d in merge(quads)]


def plot_pr(raw, labels, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(1, len(labels), figsize=(13, 3.6), dpi=150, sharey=True)
    fig.patch.set_facecolor('#fcfcfb')
    for ax, (p, v) in zip(axes, labels.items()):
        ax.set_facecolor('#fcfcfb')
        for m in ('akaze', 'owl', 'modern'):
            scored, n = pooled(raw, labels, m, p)
            thr, prec, rec = pr_points(scored, n)
            ax.plot(np.concatenate([[0], rec]), np.concatenate([[1], prec]), color=COLORS[m], lw=2,
                    ls='--' if m == 'owl' else '-',
                    label=f'{LABELS[m]}' if p == next(iter(labels)) else None)
        n = sum(len(v['shelves'][s]['boxes']) for s in SHELVES)
        ax.set_title(f'{p}  ({n} on the shelves)', fontsize=10, loc='left', color='#222')
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Recall (share of packages found)')
        ax.grid(color='#e6e6e3', lw=0.8)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax.spines[side].set_color('#bbb')
    axes[0].set_ylabel('Precision (share of\ndetections that are right)')
    fig.legend(loc='upper right', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.text(0.01, 0.97, 'Precision vs. recall as the acceptance threshold is lowered', fontsize=11, color='#222',
             va='top')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def draw_shelf(raw, labels, shelf, method, threshold, title, products=None):
    img = cv2.imread(f'products/{shelf}.jpg')
    ink = {'Dobry apple 1L': (60, 200, 60), 'Dobry orange 1L': (0, 150, 255),
           'Dobry multifruit 1L': (220, 60, 200), 'Rich apple 1L': (230, 200, 0)}
    for p, v in labels.items():
        if products and p not in products:
            continue
        lab = v['shelves'][shelf]
        dets = [(b, sc) for b, sc in raw['dets'][f'{p}|{shelf}'][method] if sc >= threshold]
        if method == 'akaze':
            dets = merge_boxes(dets)
        dets = sorted(dets, key=lambda d: -d[1])
        found = set()
        for (b, _), o in zip(dets, match(dets, lab)):
            x0, y0, x1, y1 = map(int, b)
            if o == 1:
                cv2.rectangle(img, (x0, y0), (x1, y1), ink[p], 14)
                c = ((x0 + x1) / 2, (y0 + y1) / 2)
                found |= {i for i, g in enumerate(lab['boxes']) if g[0] <= c[0] <= g[2] and g[1] <= c[1] <= g[3]}
            elif o == 0:  # wrong: a cross over the box
                cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 220), 14)
                cv2.line(img, (x0, y0), (x1, y1), (40, 40, 220), 10)
                cv2.line(img, (x1, y0), (x0, y1), (40, 40, 220), 10)
        for i, g in enumerate(lab['boxes']):
            if i not in found:  # missed: dashed outline
                x0, y0, x1, y1 = g
                for t in np.linspace(0, 1, 12)[::2]:
                    for a, b in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
                        p0 = (int(a[0] + (b[0] - a[0]) * t), int(a[1] + (b[1] - a[1]) * t))
                        p1 = (int(a[0] + (b[0] - a[0]) * (t + 1 / 11)), int(a[1] + (b[1] - a[1]) * (t + 1 / 11)))
                        cv2.line(img, p0, p1, ink[p], 8)
    w = 900
    img = cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)
    head = np.full((44, w, 3), 252, np.uint8)
    cv2.putText(head, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (34, 34, 34), 2, cv2.LINE_AA)
    return cv2.vconcat([head, img])


def legend_strip(w, products):
    strip = np.full((70, w, 3), 252, np.uint8)
    items = [(p, c) for p, c in [('Dobry apple 1L', (60, 200, 60)), ('Dobry orange 1L', (0, 150, 255)),
             ('Dobry multifruit 1L', (220, 60, 200)), ('Rich apple 1L', (230, 200, 0))] if p in products]
    x = 12
    for name, c in items:
        cv2.rectangle(strip, (x, 12), (x + 24, 32), c, 4)
        cv2.putText(strip, name, (x + 32, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 34, 34), 1, cv2.LINE_AA)
        x += 60 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
    cv2.putText(strip, 'solid box: found     dashed: missed     red cross: a detection on the wrong product', (12, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 34, 34), 1, cv2.LINE_AA)
    return strip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cached', action='store_true')
    args = ap.parse_args()
    labels = load_labels()
    raw = json.load(open(RAW)) if args.cached else run(labels)
    raw = catalogue(raw, labels)
    LABELS['catalogue'] = 'Same, references competing per box'

    ops = {'akaze': float(MIN_MATCHES), 'akaze_best': best_f1_threshold(raw, labels, 'akaze'), 'modern': best_f1_threshold(raw, labels, 'modern'),
           'owl': best_f1_threshold(raw, labels, 'owl'), 'catalogue': best_f1_threshold(raw, labels, 'catalogue')}
    summary = {'operating_points': ops, 'methods': {}}
    raw['dets'] = {k: dict(v, akaze_best=v['akaze']) for k, v in raw['dets'].items()}
    LABELS['akaze_best'] = 'AKAZE at its best threshold'
    for m in ('akaze', 'akaze_best', 'owl', 'modern', 'catalogue'):
        tot, per = totals(raw, labels, m, ops[m])
        aps = {}
        for p in labels:
            scored, n = pooled(raw, labels, m, p)
            thr, prec, rec = pr_points(scored, n)
            aps[p] = average_precision(prec, rec)
        summary['methods'][m] = {'label': LABELS[m], 'totals': tot, 'per_product': per, 'average_precision': aps,
                                 'mean_ap': float(np.mean(list(aps.values())))}
        print(f"{LABELS[m]:<30} mAP {summary['methods'][m]['mean_ap']:.2f}  at {ops[m]:.2f}: {tot}")
    t = raw['times']
    summary['seconds'] = {'akaze_per_product_and_shelf': float(np.median(t['akaze'])),
                          'owl_per_product_and_shelf': float(np.median(t['owl'])),
                          'modern_index_per_shelf': float(np.median(list(t['modern_index'].values()))),
                          'modern_search_per_product_and_shelf': float(np.median(t['modern_search']))}
    print(summary['seconds'])
    json.dump(summary, open('results/summary.json', 'w'), indent=1)

    plot_pr(raw, labels, 'results/precision_recall.png')
    shown = ['Dobry apple 1L', 'Dobry orange 1L']
    a = draw_shelf(raw, labels, 'estante1', 'akaze', ops['akaze'],
                   f"{LABELS['akaze']}, {ops['akaze']:.0f} inliers", shown)
    b = draw_shelf(raw, labels, 'estante1', 'modern', ops['modern'],
                   f"{LABELS['modern']}, {ops['modern']:.0f} inliers", shown)
    gap = np.full((a.shape[0], 12, 3), 252, np.uint8)
    top = cv2.hconcat([a, gap, b])
    cv2.imwrite('results/comparison.jpg', cv2.vconcat([top, legend_strip(top.shape[1], shown)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == '__main__':
    main()

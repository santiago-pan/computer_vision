"""Score detections against the hand labels (labels.json).

A detection is matched by its centre: it is right when the centre falls inside
a labelled box of that product not yet matched, ignored when it falls inside
an ignore box (or a box already matched by a higher-scoring detection that
also covers an ignore region), and wrong otherwise.
"""
import json

import numpy as np

SHELVES = ['estante1', 'estante2', 'estante3']


def load_labels(path='labels.json'):
    return json.load(open(path))['products']


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def match(dets, shelf_labels):
    """dets: list of (box, score). Returns per-detection outcome: 1 right, 0 wrong, -1 ignored."""
    gt = shelf_labels['boxes']
    used = [False] * len(gt)
    outcome = []
    for box, _ in sorted(dets, key=lambda d: -d[1]):
        c = centre(box)
        hit = next((i for i, g in enumerate(gt) if not used[i] and inside(c, g)), None)
        if hit is not None:
            used[hit] = True
            outcome.append(1)
        elif any(inside(c, g) for g in shelf_labels['ignore']):
            outcome.append(-1)
        else:
            outcome.append(0)
    return outcome


def pr_points(scored, n_gt):
    """scored: list of (score, outcome) pooled over shelves. Returns thresholds, precision, recall."""
    scored = sorted([s for s in scored if s[1] != -1], key=lambda s: -s[0])
    tp = np.cumsum([o == 1 for _, o in scored])
    fp = np.cumsum([o == 0 for _, o in scored])
    thr = np.array([s for s, _ in scored])
    return thr, tp / np.maximum(tp + fp, 1), tp / max(n_gt, 1)


def average_precision(prec, rec):
    """Area under the interpolated precision-recall curve (VOC style)."""
    if len(prec) == 0:
        return 0.0
    p = np.concatenate([[0], prec, [0]])
    r = np.concatenate([[0], rec, [rec[-1]]])
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def counts(dets, shelf_labels):
    o = match(dets, shelf_labels)
    return {'right': o.count(1), 'wrong': o.count(0), 'missed': len(shelf_labels['boxes']) - o.count(1)}

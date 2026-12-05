"""AKAZE vs. ALIKED + LightGlue on real footage: the ECB's €20 printing video.

One frame per second is matched against every reference. Seconds are hand
labelled (video_labels.json) as showing a finished €20 note, a partly printed
sheet, or no banknote at all. A second counts as found when the best match
names a Europa-series €20 (front or back); any match on a no-note second is a
false alarm.

The video is CC BY 3.0 (European Central Bank) and is not stored in the repo:
    curl -L -o videos/ecb_20euro_printing.webm \\
      https://upload.wikimedia.org/wikipedia/commons/6/6a/New_20_Euro_Banknotes_Printing_Production.webm

Usage:
    python video_eval.py            # score every second, write results/video_*
    python video_eval.py --gif      # also render the side-by-side demo GIF
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from matchers import AkazeMatcher, LightGlueMatcher, load_references

VIDEO = 'videos/ecb_20euro_printing.webm'
LABELS = 'video_labels.json'
CACHE = 'videos/candidates.json'
TARGET = ('€20 Europa front', '€20 Europa back')
DEFAULT_MIN_INLIERS = 20  # the 2019 detector's threshold
COLORS = {'akaze': '#eb6834', 'lightglue': '#2a78d6'}
ALARM = '#d03b3b'
CREDIT = 'Video: European Central Bank, CC BY 3.0'


def seconds_by_label(labels):
    out = {}
    for key in ('finished', 'partly_printed', 'no_note'):
        for a, b in labels[key]:
            for t in range(a, b + 1):
                out[t] = key
    return out


def frames_per_second(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        if i % round(fps) == 0:
            yield i // round(fps), frame
        i += 1


def collect(matchers):
    """Run every matcher on one frame per second; cache all candidates."""
    rows = {}
    for t, frame in frames_per_second(VIDEO):
        rows[t] = {}
        for key, m in matchers.items():
            start = time.perf_counter()
            found = m.candidates(frame)
            ms = (time.perf_counter() - start) * 1000
            rows[t][key] = {'ms': ms, 'found': [[d.name, d.inliers, d.corners.round(1).tolist()] for d in found]}
        if t % 30 == 0:
            print(f'{t} s', {k: max((f[1] for f in v['found']), default=0) for k, v in rows[t].items()})
    with open(CACHE, 'w') as f:
        json.dump(rows, f)
    return rows


def best(found, min_inliers):
    ok = [f for f in found if f[1] >= min_inliers]
    return max(ok, key=lambda f: f[1], default=None)


def score(rows, truth, key, min_inliers):
    res = {'finished': [0, 0], 'partly_printed': [0, 0], 'no_note': [0, 0], 'wrong_note': 0}
    for t, label in truth.items():
        b = best(rows[t][key]['found'], min_inliers)
        res[label][1] += 1
        if label == 'no_note':
            res[label][0] += b is not None
        else:
            res[label][0] += b is not None and b[0] in TARGET
            res['wrong_note'] += b is not None and b[0] not in TARGET
    return res


def zero_alarm_threshold(rows, truth, key):
    """Lowest inlier threshold that never fires on a no-banknote second."""
    ks = range(4, 400)
    return min(k for k in ks if all(score(rows, truth, key, j)['no_note'][0] == 0 for j in range(k, 400)))


def plot_curve(rows, truth, keys, labels, thresholds, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    fig.patch.set_facecolor('#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    for key in keys:
        pts = []
        for k in range(4, 200):
            s = score(rows, truth, key, k)
            pts.append((s['no_note'][0], s['finished'][0] / s['finished'][1]))
        x, y = zip(*pts)
        ax.plot(x, y, color=COLORS[key], lw=2, label=labels[key])
        s = score(rows, truth, key, thresholds[key])
        px, py = s['no_note'][0], s['finished'][0] / s['finished'][1]
        ax.plot(px, py, 'o', ms=8, color=COLORS[key], mec='#fcfcfb', mew=2, zorder=3)
        ax.annotate(f'{thresholds[key]} inliers: {py:.0%}, no false alarm', (px, py), textcoords='offset points',
                    xytext=(10, 6) if key == 'lightglue' else (10, -16), fontsize=9, color='#444')
    n_neg = sum(v == 'no_note' for v in truth.values())
    ax.set_xlabel(f'False alarms (of {n_neg} seconds with no banknote)')
    ax.set_ylabel('Seconds with a finished €20 found')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-1, 40)
    ax.grid(color='#e6e6e3', lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#bbb')
    ax.legend(frameon=False, loc='lower right')
    ax.set_title('Every inlier threshold, from strict (left) to loose (right)', fontsize=11, loc='left', color='#222')
    fig.text(0.99, 0.01, CREDIT, ha='right', fontsize=7, color='#888')
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_timeline(rows, truth, keys, labels, thresholds, path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    n = len(rows)
    fig, ax = plt.subplots(figsize=(11, 2.6), dpi=150)
    fig.patch.set_facecolor('#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    shade = {'finished': '#4a4a48', 'partly_printed': '#b4b4b0', 'no_note': '#ecece8'}
    for t in range(n):
        if t in truth:
            ax.bar(t, 0.8, bottom=2, width=1.0, color=shade[truth[t]], lw=0)
        for i, key in enumerate(keys):
            b = best(rows[t][key]['found'], thresholds[key])
            if b is None:
                continue
            good = b[0] in TARGET and truth.get(t) != 'no_note'
            ax.bar(t, 0.8, bottom=1 - i, width=1.0, color=COLORS[key] if good else ALARM, lw=0)
    ax.set_yticks([2.4, 1.4, 0.4])
    ax.set_yticklabels(['Hand labels'] + [f'{labels[k]}, {thresholds[k]} inliers' for k in keys])
    ax.set_xlim(0, n)
    ax.set_xticks(range(0, n, 60))
    ax.set_xticklabels([f'{t // 60}:{t % 60:02d}' for t in range(0, n, 60)])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [Patch(color=shade['finished'], label='finished €20'),
               Patch(color=shade['partly_printed'], label='partly printed sheet'),
               Patch(color=shade['no_note'], label='no banknote'),
               Patch(color=ALARM, label='wrong note')]
    ax.legend(handles=handles, frameon=False, ncol=4, loc='upper left', bbox_to_anchor=(0, -0.18), fontsize=9)
    ax.set_title('One frame per second; coloured where the method names a €20', fontsize=11, loc='left',
                 color='#222')
    fig.text(0.99, 0.01, CREDIT, ha='right', fontsize=7, color='#888')
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_gif(matchers, labels, segments, path, fps_out=3, panel_w=400):
    """Side-by-side clips; each matcher uses its own min_inliers."""
    from PIL import Image
    cap = cv2.VideoCapture(VIDEO)
    vfps = cap.get(cv2.CAP_PROP_FPS)
    step = round(vfps / fps_out)
    frames = []
    for a, b in segments:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a * vfps))
        for i in range(int((b - a) * vfps)):
            ok, frame = cap.read()
            if not ok or i % step:
                continue
            panels = []
            for key, m in matchers.items():
                det = m.identify(frame)
                if det is not None and det.name not in TARGET:
                    color = (59, 59, 208)  # wrong note
                else:
                    color = tuple(int(COLORS[key][j:j + 2], 16) for j in (5, 3, 1))  # hex -> BGR
                out = frame.copy()
                if det is not None:
                    cv2.polylines(out, [np.int32(det.corners)], True, color, 5, cv2.LINE_AA)
                out = cv2.resize(out, (panel_w, int(out.shape[0] * panel_w / out.shape[1])),
                                 interpolation=cv2.INTER_AREA)
                head = np.full((48, panel_w, 3), 252, np.uint8)
                result = 'no banknote' if det is None else \
                    f"{det.name.replace('€', 'EUR ').replace('£', 'GBP ')} ({det.inliers} inliers)"
                cv2.putText(head, f'{labels[key]} (needs {m.min_inliers})', (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (34, 34, 34), 1, cv2.LINE_AA)
                cv2.putText(head, result, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (34, 34, 34) if det is None or det.name in TARGET else (59, 59, 208), 1, cv2.LINE_AA)
                panels.append(cv2.vconcat([head, out]))
            gap = np.full((panels[0].shape[0], 6, 3), 252, np.uint8)
            row = cv2.hconcat([panels[0], gap, panels[1]])
            foot = np.full((20, row.shape[1], 3), 252, np.uint8)
            cv2.putText(foot, CREDIT, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (136, 136, 136), 1, cv2.LINE_AA)
            frames.append(Image.fromarray(cv2.cvtColor(cv2.vconcat([row, foot]), cv2.COLOR_BGR2RGB)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps_out), loop=0,
                   optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recompute', action='store_true', help='ignore the cached matches')
    ap.add_argument('--gif', action='store_true')
    args = ap.parse_args()

    labels = json.load(open(LABELS))
    truth = seconds_by_label(labels)
    refs = load_references()
    keys = ['akaze', 'lightglue']
    names = {'akaze': AkazeMatcher.label, 'lightglue': LightGlueMatcher.label}

    if os.path.exists(CACHE) and not args.recompute:
        rows = {int(t): r for t, r in json.load(open(CACHE)).items()}
        matchers = None
    else:
        matchers = {'akaze': AkazeMatcher(refs), 'lightglue': LightGlueMatcher(refs)}
        rows = collect(matchers)

    os.makedirs('results', exist_ok=True)
    thresholds = {key: zero_alarm_threshold(rows, truth, key) for key in keys}
    plot_curve(rows, truth, keys, names, thresholds, 'results/video_curve.png')
    plot_timeline(rows, truth, keys, names, thresholds, 'results/video_timeline.png')

    summary = {'video': labels['video'], 'source': labels['source'], 'min_inliers': DEFAULT_MIN_INLIERS,
               'seconds': {k: sum(v == k for v in truth.values()) for k in ('finished', 'partly_printed', 'no_note')},
               'methods': {}}
    for key in keys:
        s = score(rows, truth, key, DEFAULT_MIN_INLIERS)
        clean = thresholds[key]  # each method at its own best threshold, for a like-for-like comparison
        c = score(rows, truth, key, clean)
        summary['methods'][key] = {
            'label': names[key],
            'at_20_inliers': {'finished_found': s['finished'][0], 'partly_printed_found': s['partly_printed'][0],
                              'false_alarms': s['no_note'][0], 'wrong_note': s['wrong_note']},
            'median_ms_per_frame': float(np.median([r[key]['ms'] for r in rows.values()])),
            'no_false_alarm_threshold': clean,
            'finished_found_at_that_threshold': c['finished'][0],
            'partly_printed_found_at_that_threshold': c['partly_printed'][0],
            'wrong_note_at_that_threshold': c['wrong_note'],
        }
    with open('results/video.json', 'w') as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    print(json.dumps(summary, indent=1, ensure_ascii=False))

    if args.gif:
        matchers = matchers or {'akaze': AkazeMatcher(refs), 'lightglue': LightGlueMatcher(refs)}
        for key, m in matchers.items():
            m.min_inliers = thresholds[key]
        render_gif(matchers, names, [(211, 214), (403, 408), (416, 421)], 'results/video_demo.gif')


if __name__ == '__main__':
    main()

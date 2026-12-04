"""Side-by-side comparison: classic pipeline (2019) vs. UFLDv2 (deep learning).

Usage:
    python compare.py assets/tonkin/ specs/tonkin.json --start 275 --count 50 --still 25
Writes results/comparison.gif and results/comparison.png.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
from PIL import Image

from ldw import ClassicLaneDetector
from open_set import open_set
from ufld import UFLDv2Detector, draw_lanes

PANEL_WIDTH = 400


def label(img, text, ms):
    h, w = img.shape[:2]
    scale = PANEL_WIDTH / w
    img = cv2.resize(img, (PANEL_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (PANEL_WIDTH, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f'{ms:.0f} ms', (PANEL_WIDTH - 55, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (180, 180, 180), 1, cv2.LINE_AA)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frames')
    parser.add_argument('specs')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--count', type=int, default=80)
    parser.add_argument('--still', type=int, default=None,
                        help='frame index (within the clip) to save as the PNG still')
    parser.add_argument('--out', default='results')
    args = parser.parse_args()

    specs = open_set(args.specs)
    classic = ClassicLaneDetector(specs)
    deep = UFLDv2Detector()

    paths = sorted(glob.glob(os.path.join(args.frames, '*' + specs['ext'])))
    paths = paths[args.start:args.start + args.count]
    deep.detect(cv2.imread(paths[0]))  # warm-up

    frames, t_classic, t_deep = [], [], []
    for path in paths:
        img = cv2.imread(path)

        t = time.perf_counter()
        left, _, _ = classic.process_frame(img)
        t_classic.append((time.perf_counter() - t) * 1000)

        t = time.perf_counter()
        right = draw_lanes(img, deep.detect(img))
        t_deep.append((time.perf_counter() - t) * 1000)

        row = cv2.hconcat([label(left, 'Classic: edges + bird view + peaks', t_classic[-1]),
                           label(right, 'UFLDv2: ResNet-18, CULane', t_deep[-1])])
        frames.append(row)

    os.makedirs(args.out, exist_ok=True)
    still = frames[args.still if args.still is not None else len(frames) // 2]
    cv2.imwrite(os.path.join(args.out, 'comparison.png'), still)

    images = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    palette = images[len(images) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    images[0].save(os.path.join(args.out, 'comparison.gif'), save_all=True,
                   append_images=images[1:], duration=int(1000 / specs['fps']), loop=0,
                   optimize=True)

    print(f'classic: {np.median(t_classic):.1f} ms/frame (median)')
    print(f'UFLDv2:  {np.median(t_deep):.1f} ms/frame (median, {deep.device})')


if __name__ == '__main__':
    main()

"""Find every instance of a product on a shelf photo, from one reference photo.

Usage:
    python detect.py products/producto12.jpg products/estante1.jpg                  # modern pipeline
    python detect.py products/producto12.jpg products/estante1.jpg --method akaze   # the 2019 detector
Writes results/<product>_<shelf>_<method>.jpg.
"""
import argparse
import os

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reference')
    ap.add_argument('shelf')
    ap.add_argument('--method', choices=['modern', 'akaze'], default='modern')
    ap.add_argument('--min-inliers', type=float, help='acceptance threshold (default: 75 modern, 24 akaze)')
    args = ap.parse_args()

    ref, shelf = cv2.imread(args.reference), cv2.imread(args.shelf)
    if args.method == 'akaze':
        from classic import ClassicDetector, MIN_MATCHES
        dets = ClassicDetector(ref).detect(shelf, args.min_inliers or MIN_MATCHES)
    else:
        from modern import ModernDetector
        dets = ModernDetector().detect(ref, shelf, key=args.shelf, min_inliers=args.min_inliers or 75)

    out = shelf.copy()
    for d in dets:
        cv2.polylines(out, [np.int32(d.quad)], True, (214, 120, 42), 10, cv2.LINE_AA)
    os.makedirs('results', exist_ok=True)
    name = lambda p: os.path.splitext(os.path.basename(p))[0]
    path = f'results/{name(args.reference)}_{name(args.shelf)}_{args.method}.jpg'
    cv2.imwrite(path, out)
    print(f'{len(dets)} found, saved {path}')


if __name__ == '__main__':
    main()

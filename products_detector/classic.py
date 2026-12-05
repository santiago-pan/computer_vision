"""The 2019 product detector: AKAZE matching in a sliding window.

The reference photo is padded with a 10% black margin. A window of that size
slides over the shelf with 25% overlap. In each window, AKAZE features are
matched to the reference (brute-force Hamming, ratio test 0.75), and a RANSAC
homography with more than 24 inliers is a detection. Overlapping detections
are then merged.

Rewritten from the original script, keeping its parameters. The fixes: the
last row and column of windows are now scanned, and the reference features
are computed once instead of in every window.
"""
from dataclasses import dataclass

import cv2
import numpy as np

MARGIN = 0.1
OVERLAP = 0.25
MIN_MATCHES = 24
RATIO = 0.75


@dataclass
class Detection:
    quad: np.ndarray   # 4x2 outline of the product in the shelf image
    score: float       # RANSAC inliers

    @property
    def box(self):
        x0, y0 = self.quad.min(0)
        x1, y1 = self.quad.max(0)
        return np.array([x0, y0, x1, y1])


def pad(gray, margin=MARGIN):
    m = int(gray.shape[0] * margin / 2)
    out = np.zeros((gray.shape[0] + 2 * m, gray.shape[1] + 2 * m), np.uint8)
    out[m:m + gray.shape[0], m:m + gray.shape[1]] = gray
    return out


def windows(h, w, wh, ww, overlap=OVERLAP):
    sy, sx = int(wh * (1 - overlap)), int(ww * (1 - overlap))
    ys = list(range(0, max(h - wh, 0) + 1, sy))
    xs = list(range(0, max(w - ww, 0) + 1, sx))
    if ys[-1] + wh < h:
        ys.append(h - wh)
    if xs[-1] + ww < w:
        xs.append(w - ww)
    return [(y, x) for y in ys for x in xs]


def merge(dets, overlap=0.2):
    """Non-maximum suppression on bounding boxes (Felzenszwalb style, as in 2019)."""
    keep = []
    for d in sorted(dets, key=lambda d: -d.score):
        x0, y0, x1, y1 = d.box
        area = (x1 - x0) * (y1 - y0)
        ok = True
        for k in keep:
            X0, Y0, X1, Y1 = k.box
            inter = max(0, min(x1, X1) - max(x0, X0)) * max(0, min(y1, Y1) - max(y0, Y0))
            if inter > overlap * area:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


class ClassicDetector:
    label = 'AKAZE sliding window (2019)'

    def __init__(self, reference_bgr):
        self.akaze = cv2.AKAZE_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.ref = pad(cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY))
        self.ref_kp, self.ref_desc = self.akaze.detectAndCompute(self.ref, None)

    def candidates(self, scene_bgr, min_inliers=MIN_MATCHES):
        """All window detections with at least `min_inliers` inliers, before merging."""
        gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
        h, w = self.ref.shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
        found = []
        for y, x in windows(*gray.shape, h, w):
            kp, desc = self.akaze.detectAndCompute(gray[y:y + h, x:x + w], None)
            if desc is None or len(kp) < 12:
                continue
            good = [m[0] for m in self.matcher.knnMatch(self.ref_desc, desc, k=2)
                    if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
            if len(good) < min_inliers:
                continue
            p1 = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
            p2 = np.float32([kp[m.trainIdx].pt for m in good])
            H, status = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
            if H is None or status.sum() <= min_inliers:
                continue
            quad = cv2.perspectiveTransform(corners, H).reshape(4, 2) + (x, y)
            found.append(Detection(quad, float(status.sum())))
        return found

    def detect(self, scene_bgr, min_inliers=MIN_MATCHES):
        return merge(self.candidates(scene_bgr, min_inliers))

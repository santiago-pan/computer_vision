"""One-shot banknote matchers: classic AKAZE vs. learned ALIKED + LightGlue.

Both match a camera frame against one reference photo per banknote side, then
verify the matches with the same RANSAC homography. The note with the most
inliers wins if it has at least `min_inliers`.
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np

# name -> reference image
REFERENCES = {
    'NT$100 front': 'nt100f.jpg',
    'NT$100 back': 'nt100b.jpg',
    'NT$1000 front': 'nt1000f.jpg',
    'NT$1000 back': 'nt1000b.jpg',
    '£5': 'gbp5.jpg',
    '€20': 'eur20.jpg',
    '€20 Europa front': 'eur20e_f.jpg',
    '€20 Europa back': 'eur20e_b.jpg',
    '€50': 'eur50.jpg',
    '100 CZK': 'czk100.jpg',
}


@dataclass
class Detection:
    name: str
    inliers: int
    H: np.ndarray        # homography reference -> frame
    corners: np.ndarray  # 4x2 note outline in the frame


def load_references(folder='images'):
    return {name: cv2.imread(os.path.join(folder, f)) for name, f in REFERENCES.items()}


class NoteMatcher:
    min_inliers = 20

    def __init__(self, references):
        self.names = list(references)
        self.sizes = [img.shape[:2] for img in references.values()]
        self.ref_features = [self.extract(img) for img in references.values()]

    def extract(self, img):
        raise NotImplementedError

    def match(self, ref_feat, frame_feat):
        """Return matched point arrays (N x 2 in the reference, N x 2 in the frame)."""
        raise NotImplementedError

    def candidates(self, frame):
        """Every reference's RANSAC-verified match: a list of Detection, unfiltered."""
        frame_feat = self.extract(frame)
        found = []
        for name, (h, w), ref_feat in zip(self.names, self.sizes, self.ref_features):
            p1, p2 = self.match(ref_feat, frame_feat)
            if len(p1) < 4:
                continue
            H, status = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
            if H is None:
                continue
            corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            found.append(Detection(name, int(status.sum()), H,
                                   cv2.perspectiveTransform(corners, H).reshape(4, 2)))
        return found

    def identify(self, frame):
        """Return the best Detection in a BGR frame, or None."""
        found = [d for d in self.candidates(frame) if d.inliers >= self.min_inliers]
        return max(found, key=lambda d: d.inliers, default=None)


class AkazeMatcher(NoteMatcher):
    """The 2019 approach: AKAZE binary features, brute-force Hamming, ratio test."""
    label = 'AKAZE (2019)'
    min_inliers = 10  # the 2019 code used 20; on real footage AKAZE rarely gets there (see video_eval.py)

    def __init__(self, references):
        self.detector = cv2.AKAZE_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        super().__init__(references)

    def extract(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, desc = self.detector.detectAndCompute(gray, None)
        return kp, desc

    def match(self, ref_feat, frame_feat, ratio=0.75):
        (kp1, d1), (kp2, d2) = ref_feat, frame_feat
        if d1 is None or d2 is None or len(d2) < 2:
            return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
        good = [m[0] for m in self.matcher.knnMatch(d1, d2, k=2)
                if len(m) == 2 and m[0].distance < ratio * m[1].distance]
        p1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 2)
        p2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 2)
        return p1, p2


class LightGlueMatcher(NoteMatcher):
    """Learned features (ALIKED, 2023) matched by a transformer (LightGlue, 2023)."""
    label = 'ALIKED + LightGlue'

    def __init__(self, references, device=None, max_keypoints=2048):
        import torch
        from lightglue import ALIKED, LightGlue

        self.torch = torch
        if device is None:
            device = 'mps' if torch.backends.mps.is_available() else \
                     'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.extractor = ALIKED(max_num_keypoints=max_keypoints).eval().to(self.device)
        self.glue = LightGlue(features='aliked').eval().to(self.device)
        super().__init__(references)

    def extract(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = self.torch.from_numpy(rgb).permute(2, 0, 1).float().div(255)
        with self.torch.no_grad():
            return self.extractor.extract(x.to(self.device))

    def match(self, ref_feat, frame_feat):
        with self.torch.no_grad():
            out = self.glue({'image0': ref_feat, 'image1': frame_feat})
        matches = out['matches'][0].cpu().numpy()
        p1 = ref_feat['keypoints'][0].cpu().numpy()[matches[:, 0]]
        p2 = frame_feat['keypoints'][0].cpu().numpy()[matches[:, 1]]
        return p1.astype(np.float32), p2.astype(np.float32)


METHODS = {'akaze': AkazeMatcher, 'lightglue': LightGlueMatcher}


def draw_detection(frame, det, color=(255, 128, 0)):
    out = frame.copy()
    if det is None:
        cv2.putText(out, 'no banknote', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3, cv2.LINE_AA)
        return out
    cv2.polylines(out, [np.int32(det.corners)], True, color, 4, cv2.LINE_AA)
    # OpenCV's Hershey fonts are ASCII only
    name = det.name.replace('€', 'EUR ').replace('£', 'GBP ')
    text = f'{name}  ({det.inliers} inliers)'
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(out, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return out

"""Modern one-shot product detection: detect, retrieve, verify.

1. Detect: OWLv2 (Minderer et al., 2023), an open-vocabulary detector, boxes
   every package on the shelf from text queries ("a product package", ...).
   The shelf is processed in overlapping tiles so small packages stay visible.
2. Retrieve: every box is embedded with DINOv2 (Oquab et al., 2023), a
   self-supervised vision transformer, and so is the reference photo. The 30
   boxes most similar to the reference are kept as candidates.
3. Verify: ALIKED keypoints matched by LightGlue (2023) between the reference
   and each candidate, then a RANSAC homography. The inlier count is the score.

Steps 1 and 2 do not depend on the product, so a shelf is processed once and
searched for any number of products. `OwlImagePrompt` is a simpler baseline:
OWLv2 prompted with the reference photo itself.
"""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image

OWL = 'google/owlv2-base-patch16-ensemble'
DINO = 'facebook/dinov2-base'
QUERIES = ['a product package', 'a juice carton', 'a bottle']
TOP_K = 30          # candidates per shelf passed to verification
MIN_INLIERS = 40    # operating point (see evaluate.py)


def device():
    return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'


def tiles(h, w, size, overlap=0.25):
    step = int(size * (1 - overlap))
    ys = list(range(0, max(h - size, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - size, 0) + 1, step)) or [0]
    if ys[-1] + size < h:
        ys.append(h - size)
    if xs[-1] + size < w:
        xs.append(w - size)
    return [(max(y, 0), max(x, 0)) for y in ys for x in xs]


def nms(boxes, scores, iou=0.5):
    import torchvision
    if len(boxes) == 0:
        return []
    keep = torchvision.ops.nms(torch.tensor(np.array(boxes), dtype=torch.float32),
                               torch.tensor(scores, dtype=torch.float32), iou)
    return keep.tolist()


def drop_nested(boxes, scores, frac=0.8):
    """Remove boxes mostly inside a higher-scoring larger box (tile-border fragments)."""
    order = np.argsort(scores)[::-1]
    keep = []
    for i in order:
        x0, y0, x1, y1 = boxes[i]
        a = (x1 - x0) * (y1 - y0)
        nested = False
        for j in keep:
            X0, Y0, X1, Y1 = boxes[j]
            inter = max(0, min(x1, X1) - max(x0, X0)) * max(0, min(y1, Y1) - max(y0, Y0))
            if inter > frac * a and (X1 - X0) * (Y1 - Y0) > a:
                nested = True
                break
        if not nested:
            keep.append(i)
    return sorted(keep)


@dataclass
class Detection:
    box: np.ndarray   # x0, y0, x1, y1 in the shelf image
    score: float      # LightGlue inliers (or OWLv2 confidence for the image-prompt baseline)

    @property
    def quad(self):
        x0, y0, x1, y1 = self.box
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


class OwlProposals:
    """Class-agnostic package boxes from OWLv2 text queries, tiled over the shelf."""

    def __init__(self, dev=None, tile=1200, score=0.12):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.dev = dev or device()
        self.processor = Owlv2Processor.from_pretrained(OWL)
        self.model = Owlv2ForObjectDetection.from_pretrained(OWL).eval().to(self.dev)
        self.tile, self.score = tile, score

    @torch.no_grad()
    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        boxes, scores = [], []
        for y, x in tiles(h, w, self.tile):
            crop = Image.fromarray(cv2.cvtColor(bgr[y:y + self.tile, x:x + self.tile], cv2.COLOR_BGR2RGB))
            inputs = self.processor(text=[QUERIES], images=crop, return_tensors='pt').to(self.dev)
            out = self.model(**inputs)
            side = max(crop.size)  # OWLv2 pads to a square: boxes are relative to the padded side
            res = self.processor.post_process_grounded_object_detection(
                out, threshold=self.score, target_sizes=torch.tensor([[side, side]]))[0]
            for b, s in zip(res['boxes'].cpu().numpy(), res['scores'].cpu().numpy()):
                x0, x1 = np.clip([b[0], b[2]], 0, crop.size[0])
                y0, y1 = np.clip([b[1], b[3]], 0, crop.size[1])
                if x1 - x0 < 20 or y1 - y0 < 20:
                    continue
                boxes.append([x0 + x, y0 + y, x1 + x, y1 + y])
                scores.append(float(s))
        keep = nms(boxes, scores, 0.5)
        boxes, scores = np.array([boxes[i] for i in keep]), np.array([scores[i] for i in keep])
        # Drop boxes around whole groups of packages
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ok = area < 4 * np.median(area)
        boxes, scores = boxes[ok], scores[ok]
        keep = drop_nested(boxes, scores)
        return boxes[keep], scores[keep]


class DinoEmbedder:
    """Global DINOv2 embedding (CLS token and mean patch token), L2-normalised."""

    def __init__(self, dev=None):
        from transformers import AutoImageProcessor, AutoModel
        self.dev = dev or device()
        self.processor = AutoImageProcessor.from_pretrained(DINO)
        self.model = AutoModel.from_pretrained(DINO).eval().to(self.dev)

    @torch.no_grad()
    def __call__(self, crops_bgr, batch=32):
        out = []
        for i in range(0, len(crops_bgr), batch):
            imgs = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[i:i + batch]]
            # Squash to the square input instead of centre-cropping, to keep the whole package
            inputs = self.processor(images=imgs, return_tensors='pt', do_center_crop=False,
                                    size={'height': 224, 'width': 224}).to(self.dev)
            h = self.model(**inputs).last_hidden_state
            e = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1)
            out.append(torch.nn.functional.normalize(e, dim=1).cpu())
        return torch.cat(out).numpy()


class GlueVerifier:
    """Geometric verification: ALIKED + LightGlue matches, RANSAC homography inliers."""

    def __init__(self, dev=None, max_keypoints=1024, side=512):
        from lightglue import ALIKED, LightGlue
        self.dev = dev or device()
        self.extractor = ALIKED(max_num_keypoints=max_keypoints).eval().to(self.dev)
        self.glue = LightGlue(features='aliked').eval().to(self.dev)
        self.side = side

    @torch.no_grad()
    def features(self, bgr):
        s = self.side / max(bgr.shape[:2])
        img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        x = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255)
        return self.extractor.extract(x.to(self.dev))

    @torch.no_grad()
    def inliers(self, ref_feat, crop_feat):
        out = self.glue({'image0': ref_feat, 'image1': crop_feat})
        m = out['matches'][0].cpu().numpy()
        if len(m) < 4:
            return 0
        p1 = ref_feat['keypoints'][0].cpu().numpy()[m[:, 0]]
        p2 = crop_feat['keypoints'][0].cpu().numpy()[m[:, 1]]
        H, status = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)
        return int(status.sum()) if H is not None else 0


class ModernDetector:
    label = 'OWLv2 + DINOv2 + LightGlue'

    def __init__(self, top_k=TOP_K):
        self.proposals = OwlProposals()
        self.embedder = DinoEmbedder(self.proposals.dev)
        self.verifier = GlueVerifier(self.proposals.dev)
        self.top_k = top_k
        self._shelves = {}

    def index(self, scene_bgr, key):
        """Detect and embed every package on a shelf once."""
        if key not in self._shelves:
            boxes, _ = self.proposals(scene_bgr)
            crops = [scene_bgr[int(y0):int(y1), int(x0):int(x1)] for x0, y0, x1, y1 in boxes]
            self._shelves[key] = {'boxes': boxes, 'crops': crops, 'emb': self.embedder(crops), 'feat': {}}
        return self._shelves[key]

    def candidates(self, reference_bgr, scene_bgr, key):
        """Top-k retrieved boxes, each scored by verification inliers."""
        shelf = self.index(scene_bgr, key)
        sims = shelf['emb'] @ self.embedder([reference_bgr])[0]
        ref_feat = self.verifier.features(reference_bgr)
        out = []
        for i in np.argsort(-sims)[:self.top_k]:
            if i not in shelf['feat']:
                shelf['feat'][i] = self.verifier.features(shelf['crops'][i])
            out.append(Detection(shelf['boxes'][i], float(self.verifier.inliers(ref_feat, shelf['feat'][i]))))
        return out

    def detect(self, reference_bgr, scene_bgr, key, min_inliers=MIN_INLIERS):
        return [d for d in self.candidates(reference_bgr, scene_bgr, key) if d.score >= min_inliers]


class OwlImagePrompt:
    """Baseline: OWLv2 prompted with the reference photo (image-guided detection), tiled.

    Scores are the raw logits: the sigmoid saturates at 1.0 for many boxes, and
    transformers' post-processing rescales scores per tile, which breaks
    comparisons across tiles.
    """
    label = 'OWLv2 image prompt'

    def __init__(self, proposals):
        self.p = proposals

    @torch.no_grad()
    def candidates(self, reference_bgr, scene_bgr, min_logit=-3.0):
        p = self.p
        query = Image.fromarray(cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2RGB))
        qpix = p.processor(images=query, return_tensors='pt')['pixel_values'].to(p.dev)
        h, w = scene_bgr.shape[:2]
        boxes, scores = [], []
        for y, x in tiles(h, w, p.tile):
            crop = scene_bgr[y:y + p.tile, x:x + p.tile]
            pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            pix = p.processor(images=pil, return_tensors='pt')['pixel_values'].to(p.dev)
            out = p.model.image_guided_detection(pixel_values=pix, query_pixel_values=qpix)
            s = out.logits[0, :, 0].cpu().numpy()
            b = out.target_pred_boxes[0].cpu().numpy()  # cx, cy, w, h relative to the padded square
            side = max(pil.size)
            for (cx, cy, bw, bh), sc in zip(b, s):
                if sc < min_logit:
                    continue
                x0, y0 = (cx - bw / 2) * side, (cy - bh / 2) * side
                x1, y1 = (cx + bw / 2) * side, (cy + bh / 2) * side
                x0, x1 = np.clip([x0, x1], 0, pil.size[0])
                y0, y1 = np.clip([y0, y1], 0, pil.size[1])
                if x1 - x0 < 20 or y1 - y0 < 20:
                    continue
                boxes.append([x0 + x, y0 + y, x1 + x, y1 + y])
                scores.append(float(sc))
        keep = nms(boxes, scores, 0.3)
        return [Detection(np.array(boxes[i]), scores[i]) for i in keep]

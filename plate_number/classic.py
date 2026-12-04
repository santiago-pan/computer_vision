"""Classic licence plate reader, in the style of a 2004 university project.

Three hand-built stages, no machine learning:
  1. Locate: vertical edges + morphological closing, then keep plate-shaped
     regions that contain a row of character-like blobs.
  2. Segment: binarise the plate and split it into characters with
     connected components.
  3. Read: compare each character with templates rendered from DIN fonts
     (the typeface family used on Spanish plates) by normalised correlation,
     constrained by the Spanish plate formats (1234 BCD, CA 1234 AB).
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
FONT = '/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf'
GLYPH_W, GLYPH_H = 24, 48


@dataclass
class ClassicResult:
    text: str
    box: tuple          # x, y, w, h of the plate in the image
    char_boxes: list    # character boxes in image coordinates


def render_templates(font_path=FONT):
    font = ImageFont.truetype(font_path, 120)
    templates = {}
    for ch in ALPHABET:
        img = Image.new('L', (160, 160), 0)
        ImageDraw.Draw(img).text((20, 0), ch, fill=255, font=font)
        arr = np.array(img)
        ys, xs = np.nonzero(arr > 127)
        templates[ch] = normalise_glyph(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    return templates


def normalise_glyph(binary):
    """Fit a white-on-black glyph into a fixed box, keeping its aspect ratio."""
    h, w = binary.shape
    s = min(GLYPH_W / w, GLYPH_H / h)
    resized = cv2.resize(binary, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((GLYPH_H, GLYPH_W), np.float32)
    y, x = (GLYPH_H - resized.shape[0]) // 2, (GLYPH_W - resized.shape[1]) // 2
    out[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    out = cv2.GaussianBlur(out, (5, 5), 0)  # tolerate small shifts
    out -= out.mean()
    return out / (np.linalg.norm(out) + 1e-6)


def segment_characters(plate_gray, core, plate_bgr=None):
    """Return character boxes (x, y, w, h) inside a grey plate crop, in reading order.

    `core` is the detected text region inside the crop; character sizes are
    judged against it. A local (adaptive) threshold copes with shadows and
    uneven light across the plate.
    """
    cx, cy, cw, ch = core
    blur = cv2.GaussianBlur(plate_gray, (3, 3), 0)
    block = max(15, ch | 1)
    binary = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 7)
    if plate_bgr is not None:
        # Ignore the blue EU strip on the left of modern plates
        hsv = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (95, 110, 90), (130, 255, 255))
        binary[cv2.dilate(blue, np.ones((3, 3), np.uint8)) > 0] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    H, W = plate_gray.shape
    chars = []
    for x, y, w, h, area in stats[1:]:
        if 0.25 * ch < h < 1.2 * ch and 0.08 * h < w < 1.0 * h and area > 0.15 * w * h \
                and x > 0 and y > 0 and x + w < W and y + h < H:
            chars.append((x, y, w, h))
    if len(chars) < 2:
        return [], binary
    # Keep the dominant text line(s): characters of similar height
    med = np.median([c[3] for c in chars])
    chars = [c for c in chars if 0.75 * med < c[3] < 1.25 * med]
    return sorted(chars, key=lambda c: (round(c[1] / (1.3 * med)), c[0])), binary


def binarise_char(gray_crop):
    """Upscale one character and threshold it on its own, keeping its holes open."""
    big = cv2.resize(gray_crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    _, binary = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary


def locate_candidates(gray):
    """Plate-shaped regions with dense vertical edges."""
    sobel = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    edges = cv2.convertScaleAbs(sobel)
    _, edges = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Join the characters (and the gap between number and letter groups) into one blob
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (27, 5)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5)))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = gray.shape
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.08 * W or h < 12 or w * h > 0.2 * W * H:
            continue
        if 1.0 <= w / h <= 7.5:
            boxes.append((x, y, w, h))
    return boxes


DIGITS = '0123456789'
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
CONSONANTS = 'BCDFGHJKLMNPRSTVWXYZ'
# Spanish formats: 2000 onwards (1234 BCD) and the older provincial ones (CA 1234 AB)
FORMATS = {
    'DDDDCCC': [DIGITS] * 4 + [CONSONANTS] * 3,
    'LDDDDL': [LETTERS] + [DIGITS] * 4 + [LETTERS],
    'LDDDDLL': [LETTERS] + [DIGITS] * 4 + [LETTERS] * 2,
    'LLDDDDL': [LETTERS] * 2 + [DIGITS] * 4 + [LETTERS],
    'LLDDDDLL': [LETTERS] * 2 + [DIGITS] * 4 + [LETTERS] * 2,
}


class ClassicPlateReader:
    def __init__(self, use_formats=True):
        self.use_formats = use_formats
        fonts = ['DIN Alternate Bold.ttf', 'DIN Condensed Bold.ttf']
        self.templates = [render_templates('/System/Library/Fonts/Supplemental/' + f) for f in fonts]

    def char_scores(self, glyph):
        """Best correlation with each character over all template fonts."""
        g = normalise_glyph(glyph)
        return {c: max(float((t[c] * g).sum()) for t in self.templates) for c in ALPHABET}

    def decode(self, scores):
        """Pick the plate format whose allowed characters fit best."""
        if self.use_formats:
            options = [allowed for allowed in FORMATS.values() if len(allowed) == len(scores)]
        else:
            options = []
        if not options:
            options = [[ALPHABET] * len(scores)]
        best_text, best_score = '', -np.inf
        for allowed in options:
            text = ''.join(max(chars, key=s.get) for chars, s in zip(allowed, scores))
            total = np.mean([s[c] for c, s in zip(text, scores)])
            if total > best_score:
                best_text, best_score = text, total
        return best_text

    def read(self, img):
        gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 3)  # salt-and-pepper noise
        img = cv2.medianBlur(img, 3)
        best = None
        # Strong smoothing to find the plate, light smoothing to read it
        for x, y, w, h in locate_candidates(cv2.medianBlur(gray, 5)):
            # Grow the region a little so the plate border is included
            px, py = int(0.08 * w), int(0.25 * h)
            x0, y0 = max(0, x - px), max(0, y - py)
            x1, y1 = min(gray.shape[1], x + w + px), min(gray.shape[0], y + h + py)
            plate = gray[y0:y1, x0:x1]
            chars, binary = segment_characters(plate, (x - x0, y - y0, w, h), img[y0:y1, x0:x1])
            # A plate holds 6-8 characters on a light background
            score = -abs(len(chars) - 7) + (plate.mean() > 100)
            if len(chars) >= 4 and (best is None or score > best[0]):
                best = (score, (x0, y0, x1 - x0, y1 - y0), chars, plate)
        if best is None:
            return ClassicResult('', None, [])
        _, (x0, y0, w, h), chars, plate = best
        scores = [self.char_scores(binarise_char(plate[cy:cy + ch, cx:cx + cw])) for cx, cy, cw, ch in chars]
        return ClassicResult(self.decode(scores), (x0, y0, w, h),
                             [(x0 + cx, y0 + cy, cw, ch) for cx, cy, cw, ch in chars])

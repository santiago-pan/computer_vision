"""Make test images from a PDF page: clean, or damaged like a scan or a photo.

Only the grid is drawn, on a white sheet, so the header and footer never appear.
"""
import cv2
import numpy as np

from overlay import grid_image

MARGIN = 0.04   # white border, as a fraction of the width


def page_image(recording, pdf_path, page, dpi):
    box = next(p.box for p in recording.places.values() if p.page == page)
    grid = np.array(grid_image(pdf_path, page, box, dpi))[:, :, ::-1]   # OpenCV uses BGR
    edge = round(MARGIN * grid.shape[1])
    return cv2.copyMakeBorder(grid, edge, edge, edge, edge, cv2.BORDER_CONSTANT, value=(255,) * 3)


def rotate(image, degrees=2.0):
    height, width = image.shape[:2]
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    return cv2.warpAffine(image, turn, (width, height), flags=cv2.INTER_AREA, borderValue=(255,) * 3)


def blur(image, points=0.6):
    """Blur of the same physical size at any resolution. `points` is in 1/72 inch."""
    return cv2.GaussianBlur(image, (0, 0), points * image.shape[1] / 866)


def jpeg(image, quality=25):
    return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)


def shadow(image, darkest=0.45):
    """Light falling off diagonally, as when a hand or phone blocks the lamp."""
    height, width = image.shape[:2]
    across = np.linspace(0, 1, width) * 0.7 + np.linspace(0, 1, height)[:, None] * 0.3
    light = 1 - (1 - darkest) / (1 + np.exp(-(across - 0.6) * 12))
    return np.clip(image * light[:, :, None], 0, 255).astype(np.uint8)


def perspective(image, amount=0.05):
    height, width = image.shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    moved = corners + np.float32([[1, 0.6], [-0.4, 1], [-1, -0.5], [0.3, -1]]) * amount * height
    view = cv2.getPerspectiveTransform(corners, moved)
    return cv2.warpPerspective(image, view, (width, height), flags=cv2.INTER_AREA, borderValue=(235,) * 3)


def photo(image):
    return jpeg(shadow(blur(perspective(image), 0.4)), 60)


# name: (dots per inch, damage)
CASES = {
    "clean 300 dpi": (300, lambda i: i),
    "clean 200 dpi": (200, lambda i: i),
    "clean 100 dpi": (100, lambda i: i),
    "rotated": (200, rotate),
    "blurred": (200, blur),
    "jpeg": (200, jpeg),
    "shadow": (200, shadow),
    "perspective": (200, perspective),
    "photo": (200, photo),
}


def make(recording, pdf_path, page, case):
    dpi, change = CASES[case]
    return change(page_image(recording, pdf_path, page, dpi))

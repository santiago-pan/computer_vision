# Icon Detector

Locates app icons in phone screenshots with classic computer vision, with no
training data needed.

<p align="center">
  <img src="./tmus1.webp" alt="Input screenshot" height="420">
  &nbsp;&nbsp;➜&nbsp;&nbsp;
  <img src="./iphone-out.jpg" alt="Detected icons" height="420">
</p>

## How it works

Two detectors are implemented in `icon-detector.py`:

- **Contour detector** (default): Canny edges → external contours → keep
  bounding boxes that are roughly square (aspect ratio 0.8–1.2) and larger
  than 25 px.
- **MSER detector**: Maximally Stable Extremal Regions with a minimum area,
  filtered by size, which is useful for icons with weak edges.

## Usage

```bash
python icon-detector.py <screenshot> <output>
```

The detections are shown in a window; press any key to close it.

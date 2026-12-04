# Lane Detection

A lane-departure warning pipeline built with classic OpenCV operations.

<p align="center">
  <img src="./results/image.png" alt="Detected lanes" width="70%">
</p>

## Pipeline

| 1. Filtering | 2. Bird's-eye view |
| :---: | :---: |
| <img src="./results/intermediate.png" height="220"> | <img src="./results/frame000.png" height="220"> |
| Grayscale, morphological opening and HLS colour thresholding isolate lane markings. | A perspective warp turns the road into a top-down view where lanes are parallel. |

3. **Peak search**: the warped image is split into horizontal slices. Peaks
   in each slice's column histogram locate the lane lines.
4. **Restore perspective**: the detected points are projected back onto the
   original frame.

## Usage

Put frame sequences in `assets/<sequence>/` with a `specs.json` describing
the camera geometry (tilt, far/near points, apertures, fps), then:

```bash
python ldw.py
```

`video2frame.py` extracts frames from a video, and `hough.py` contains a
Hough-transform variant. The demo frames come from the
[Caltech Lanes](http://www.vision.caltech.edu/malaa/datasets/caltech-lanes/) dataset.

# Banknote Detector

Real-time banknote recognition from a webcam feed using OpenCV local features.

<p align="center">
  <img src="./demo/demo.gif" alt="Banknote detector demo" width="80%">
</p>

## How it works

1. **Reference notes**: AKAZE keypoints and binary descriptors are computed
   once for the front and back of each banknote in `images/`.
2. **Matching**: each webcam frame is matched against every reference with a
   brute-force Hamming matcher and Lowe's ratio test.
3. **Verification**: with at least 4 good matches, a RANSAC homography is
   estimated. The note with the most inliers wins, and its outline is
   projected onto the frame.

## Usage

```bash
python note_detector.py   # opens the webcam; press q to quit
```

To recognise other currencies, add front/back photos to `images/` and list
them in `loadBankNotes()` in `note_detector.py`.

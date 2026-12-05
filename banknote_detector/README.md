# Banknote Detector: AKAZE (2019) vs. LightGlue

In 2019 I built a webcam banknote recogniser from one photo of each note side,
with AKAZE features and a RANSAC homography and no training. This folder keeps
that pipeline and runs it next to **ALIKED + LightGlue**, a learned feature
matcher from 2023, on real footage: the European Central Bank's video of
€20 notes being printed, cut and packed.

<p align="center">
  <img src="./results/video_demo.gif" alt="AKAZE vs. LightGlue on the ECB €20 printing video" width="100%">
  <br><sub>Same frames, same reference photos. Video: <a href="https://commons.wikimedia.org/wiki/File:New_20_Euro_Banknotes_Printing_Production.webm">European Central Bank</a>, CC BY 3.0.</sub>
</p>

| | AKAZE (2019) | ALIKED + LightGlue (2023) |
| --- | :---: | :---: |
| Seconds with a finished €20 found, at the 2019 threshold (20 inliers) | **0 / 67** | **18 / 67** |
| Same, each at its loosest threshold with no false alarm | 11 / 67 (9 inliers) | 18 / 67 (19 inliers) |
| False alarms on 244 seconds with no banknote | 0 | 0 |
| Partly printed sheets recognised | 1 / 67 | 6 / 67 |
| Time per frame, 11 references (Apple M-series) | 49 ms (CPU) | 930 ms (GPU) |

## The test

The video ([`video_eval.py`](./video_eval.py)) is 9 minutes long. One frame per
second is matched against 11 reference photos: the 2019 set (Taiwan dollar,
pound, koruna and first-series euro notes) plus the front and back of the
Europa-series €20 seen in the video. I labelled each second by hand
([`video_labels.json`](./video_labels.json)):

- **67 seconds with a finished €20**, from full-frame close-ups to uncut
  sheets of 40 notes;
- **67 seconds with partly printed sheets**, before the final ink layers;
- **244 seconds with no banknote**: paper handling, ink, machines, boxes;
- the rest are ambiguous (stacks seen edge-on, blurred sheets) and not scored.

A second counts as found when the best match names the Europa €20. Any match
on a no-banknote second is a false alarm.

<p align="center">
  <img src="./results/video_timeline.png" alt="Detections along the video" width="100%">
</p>

## What the comparison shows

- **AKAZE's threshold is the problem.** The 2019 code accepted a match at
  20 RANSAC inliers. On this footage AKAZE never gets there, even when one
  note fills the frame (8 to 19 inliers). LightGlue gets 50 to 600 on the same
  frames.
- **Dropping the threshold only partly rescues AKAZE.** At 9 inliers it
  still has no false alarms and finds the close-ups, but it misses the uncut
  sheet filmed from above, where each note is small and repeated many times.
  LightGlue finds it (120 to 180 inliers). The curve below sweeps every
  threshold, and AKAZE only catches up by accepting dozens of false alarms.
- **Both still miss most seconds.** Sheets filmed at a steep angle, notes
  half hidden in the cutting machine and bundles in a box defeat both one-shot
  matchers: LightGlue never gets above 9 inliers on them.
  The reference photos also carry a large "specimen" watermark that the real
  notes don't have.
- **The learned matcher confuses euro notes.** Its three wrong answers name
  the first-series €50 on a €20 under a magnifier (both share the EU flag,
  the stars and "EURO"), and an NT$1000 on a sheet lying in a tray.
- **It costs 19× more time.** LightGlue runs once per reference, so with
  11 notes it manages about one frame per second on a laptop GPU. AKAZE runs
  at 20 fps on the CPU.

<p align="center">
  <img src="./results/video_curve.png" alt="Found vs. false alarms for every inlier threshold" width="70%">
</p>

## A controlled test

Real footage mixes every difficulty at once. [`benchmark.py`](./benchmark.py)
separates them. It renders each reference note into background photos with a
known pose (1,068 scenes) and makes one condition harder at a time. A
detection counts only if it names the right note and its outline is within 5%
of the true one. Each method uses the threshold it needed on the video
(about 10 for AKAZE, 20 for LightGlue).

<p align="center">
  <img src="./results/robustness.png" alt="Accuracy as tilt, size, blur, occlusion, light and rotation get harder" width="100%">
</p>

- **LightGlue wins on viewpoint and light.** It still finds 80% of notes at
  70° of camera tilt, where AKAZE finds none. It still works at 10%
  brightness, while AKAZE fails from 25% down.
- **LightGlue is not rotation-invariant.** At 60° of in-plane rotation it
  finds fewer than half the notes, and from 90° almost none. AKAZE is
  unaffected. ALIKED was trained on mostly upright photos. Matching rotated
  copies of the frame should fix this, at 4× the cost.
- **Size, blur and occlusion are close.** AKAZE does slightly better on
  mid-sized notes. LightGlue handles heavier blur and covering.
- **Notes from the same series fool LightGlue.** An NT$500, which has no
  reference, is named NT$1000 or NT$100 in 30 of 48 scenes, because the three
  share a layout and printed patterns. AKAZE gets fooled in 6.

## The two pipelines

**AKAZE (2019)** ([`matchers.py`](./matchers.py)):

1. **Features**: AKAZE keypoints with binary descriptors, computed once per
   reference photo and once per frame.
2. **Matching**: brute-force Hamming matching with Lowe's ratio test (0.75).
3. **Verification**: a RANSAC homography. The note with the most inliers wins
   if it passes the threshold, and its outline is projected onto the frame.

**ALIKED + LightGlue (2023)**: the same verification, but the features come
from [ALIKED](https://github.com/Shiaoming/ALIKED), a small CNN keypoint
detector, and they are matched by [LightGlue](https://github.com/cvg/LightGlue)
(Apache-2.0), a transformer that looks at all keypoints of both images at once
instead of comparing descriptors one by one. Neither needs training on
banknotes: adding a currency still means adding a photo.

## Where the field is today

- **Learned local features and matchers** (SuperPoint, ALIKED, DISK with
  LightGlue) have replaced SIFT/AKAZE in most matching pipelines, such as
  3D reconstruction and visual localisation.
- **Dense matchers** (LoFTR, RoMa) skip keypoints and match every pixel. They
  are more robust to blur and low texture, but slower still.
- **Banknote readers in production**, such as apps for blind users and
  cash-handling machines, use a small CNN classifier or detector trained on
  thousands of photos per currency. They are faster and more robust than
  one-shot matching, at the cost of collecting and labelling data for every
  new note.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python note_detector.py                    # webcam, LightGlue
python note_detector.py --method akaze     # webcam, the 2019 pipeline

# The video comparison (130 MB video, kept out of the repo)
mkdir -p videos && curl -L -o videos/ecb_20euro_printing.webm \
  https://upload.wikimedia.org/wikipedia/commons/6/6a/New_20_Euro_Banknotes_Printing_Production.webm
python video_eval.py --gif
```

The LightGlue weights (ALIKED and the matcher, 50 MB) download on first use.
To recognise other notes, add a photo to `images/` and list it in
`REFERENCES` in [`matchers.py`](./matchers.py).

## The 2019 version

<p align="center">
  <img src="./demo/demo.gif" alt="The 2019 webcam demo" width="60%">
</p>

## Credits

- Video: *New 20 Euro Banknotes Printing Production*, European Central Bank,
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via
  [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:New_20_Euro_Banknotes_Printing_Production.webm).
  The frames in `results/` are unmodified apart from scaling and the drawn outlines.
- Europa-series €20 reference images: European Central Bank, via
  [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:The_Europa_series_20_%E2%82%AC_obverse_side.jpg),
  reproduced under ECB decisions ECB/2003/4 and ECB/2003/5.

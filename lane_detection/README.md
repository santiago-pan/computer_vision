# Lane Detection: classic vs. deep learning

The same road, two eras of lane detection: my 2019 hand-tuned OpenCV pipeline
next to a 2022 deep network, **Ultra-Fast Lane Detection v2**.

<p align="center">
  <img src="./results/comparison.gif" alt="Classic pipeline vs. UFLDv2 on a highway clip" width="100%">
</p>

| | Classic pipeline (2019) | UFLDv2 (2022) |
| --- | --- | --- |
| **How** | Edge filtering → bird's-eye warp → histogram peaks | ResNet-18 classifies lane positions on row/column anchors |
| **Setup** | Hand-calibrated camera trapezoid per video (`specs/*.json`) | None: pretrained on CULane (~88k images) |
| **Output** | Unordered marking points in the ego lane | Up to 4 lanes as ordered curves, ego lane included |
| **Speed** (Apple M-series) | ~6 ms/frame (CPU) | ~22 ms/frame (GPU, PyTorch MPS) |
| **Weak spots** | Road arrows, cars over the lines, curves, recalibration | Faded markings far from its training data |

On this clip the classic pipeline picks up painted arrows and car edges as
lane points, and it never sees the neighbouring lanes. UFLDv2 tracks all four
lanes through occlusions, but it still drops them on a stretch of faded,
patched asphalt near the end of the video. Training data matters.

## Where the field is today

Image-space lane detection has largely levelled off: top models score about
80–82 F1 on CULane, the main benchmark (CLRNet, CLRerNet). Research has
moved on to:

- **3D lanes**: predicting lanes with height from a single camera
  (PersFormer, LATR, GLane3D) on OpenLane.
- **Online maps and topology**: multi-camera models that draw a vector lane
  map live and work out how lanes connect at junctions (MapTR, TopoNet,
  LaneSegNet) on OpenLane-V2.
- **End-to-end driving**: lanes as an internal step of models that plan the
  car's path directly.

UFLDv2 is not the most accurate of these (75.0 F1 on CULane with ResNet-18),
but it is among the fastest and simplest to run, which makes it a good
baseline.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./get_assets.sh          # demo clip (42 MB) + UFLDv2 weights (787 MB)

python compare.py assets/tonkin/ specs/tonkin.json --start 275 --count 50 --still 25
python ldw.py assets/tonkin/ specs/tonkin.json    # classic, interactive
python ufld.py assets/tonkin/                      # UFLDv2, interactive
```

`ufld.py` is a self-contained re-implementation of the UFLDv2 inference code,
so it doesn't need the original repository. The weights load in PyTorch's
safe `weights_only` mode.

## The classic pipeline (2019)

| 1. Filtering | 2. Bird's-eye view |
| :---: | :---: |
| <img src="./results/intermediate.png" height="220"> | <img src="./results/frame000.png" height="220"> |
| Bilateral filter, Canny edges and morphological closing isolate lane markings. | A perspective warp turns the road into a top-down view where lanes are parallel. |

3. **Peak search**: the warped image is split into horizontal slices. Peaks
   in each slice's column histogram locate the lane lines.
4. **Restore perspective**: the detected points are projected back onto the
   original frame.

<p align="center"><img src="./results/image.png" alt="Classic pipeline output" width="70%"></p>

To use another video, extract frames with `video2frame.py` and write a specs
file with the camera trapezoid (`center_point`, `far_point`, `near_point`,
`far_aperture`, `near_aperture`, `tilt`). `hough.py` contains a
Hough-transform variant.

## Credits

- Demo clip: [Tonkin Highway, Redcliffe Bridge to Great Eastern Highway](https://commons.wikimedia.org/wiki/File:Tonkin_Highway,_Redcliffe_Bridge_to_Great_Eastern_Highway.ogv)
  by Evad37, public domain (CC0), via Wikimedia Commons.
- UFLDv2: Qin, Wang and Li, [*Ultra Fast Deep Lane Detection with Hybrid Anchor Driven Ordinal Classification*](https://arxiv.org/abs/2206.07389),
  TPAMI 2022. [Code and weights](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) (MIT).
- 2019 results: [Caltech Lanes](http://www.vision.caltech.edu/malaa/datasets/caltech-lanes/) dataset (Aly, IV 2008).

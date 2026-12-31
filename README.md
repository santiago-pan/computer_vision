<h1 align="center">Computer Vision Projects</h1>

<p align="center">
  Computer vision experiments, many of them classic methods against today's deep learning:
  ECG digitizing, feature matching, lane detection, plate reading and style transfer.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python 3">
  <img src="https://img.shields.io/badge/OpenCV-4-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/TensorFlow-1%20%26%202-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white" alt="Keras">
</p>

---

## Featured: ECG Digitizer

<p align="center">
  <a href="./ecg_digitizer"><img src="./ecg_digitizer/results/hero.png" alt="A tilted photo of an ECG, and the signals read from it" width="100%"></a>
</p>

**Turns ECG printouts back into signals a computer can analyse.** Some ECG PDFs still
hold the exact signal as vector lines. I read it out and use it to score a classic
OpenCV tracer against a pretrained 2026 neural network, sample by sample.

| 36 clean and damaged images | Classic (OpenCV) | Pretrained AI |
| --- | :---: | :---: |
| Better result | **31** | 5 |
| Mean signal-to-noise ratio | **11.4 dB** | 6.9 dB |
| Within 0.1 mV where leads cross, still the hard part | 43% | 20% |

The classic tracer was tuned on these pages, and the photos and other damage are simulated.
**[See the comparison and how fair it is →](./ecg_digitizer)**

<sub><b>OpenCV</b> · <b>PyTorch</b> · U-Net · Dynamic programming · WFDB</sub>

## More projects

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="./banknote_detector"><img src="./banknote_detector/results/video_still.png" alt="Banknote detector: AKAZE vs. LightGlue"></a>
      <h3><a href="./banknote_detector">Banknote Detector</a></h3>
      One-shot banknote recognition from a single photo per note: the 2019
      AKAZE pipeline against ALIKED + LightGlue on the ECB's €20 printing video.
      <br><sub><b>OpenCV</b> · <b>PyTorch</b> · AKAZE · LightGlue · Homography</sub>
    </td>
    <td width="50%" valign="top">
      <a href="./products_detector"><img src="./products_detector/results/comparison.jpg" alt="Products detector: AKAZE vs. OWLv2 + DINOv2 + LightGlue"></a>
      <h3><a href="./products_detector">Products Detector</a></h3>
      Finds every package of a product on a supermarket shelf from one photo:
      the 2019 AKAZE sliding window against OWLv2 + DINOv2 + LightGlue.
      <br><sub><b>OpenCV</b> · <b>PyTorch</b> · AKAZE · OWLv2 · DINOv2 · LightGlue</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="./lane_detection"><img src="./lane_detection/results/comparison.png" alt="Lane detection: classic vs. UFLDv2"></a>
      <h3><a href="./lane_detection">Lane Detection</a></h3>
      A hand-tuned OpenCV pipeline (edge filtering, bird's-eye warp, histogram
      peaks) compared side by side with UFLDv2, a 2022 deep lane detector.
      <br><sub><b>OpenCV</b> · <b>PyTorch</b> · UFLDv2 · Perspective transform</sub>
    </td>
    <td width="50%" valign="top">
      <a href="./neural_style_transfer"><img src="./neural_style_transfer/results/outputs/styleid/canal__starry_night.jpg" alt="Neural style transfer"></a>
      <h3><a href="./neural_style_transfer">Neural Style Transfer</a></h3>
      Repaints photos as Van Gogh, Hokusai or Munch: my 2019 TensorFlow
      optimisation against AdaIN and StyleID on Stable Diffusion.
      <br><sub><b>TensorFlow</b> · <b>PyTorch</b> · VGG-19 · AdaIN · Stable Diffusion</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="./galaxy"><img src="./galaxy/preview.gif" alt="Galaxy flythrough"></a>
      <h3><a href="./galaxy">Galaxy Flythrough</a></h3>
      Procedural 3D starfield: 20,000 stars rotated, projected with a pinhole
      camera model and rendered over a nebula into a video.
      <br><sub><b>OpenCV</b> · NumPy · 3D projection</sub>
    </td>
    <td width="50%" valign="top">
      <a href="./icon-detector"><img src="./icon-detector/iphone-out.jpg" alt="Icon detector" height="300"></a>
      <h3><a href="./icon-detector">Icon Detector</a></h3>
      Locates app icons in phone screenshots using edge detection, contour
      analysis and MSER regions.
      <br><sub><b>OpenCV</b> · Canny · MSER</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="./image_classification"><img src="./image_classification/tensorflow2/train.py_plot.png" alt="Training curves"></a>
      <h3><a href="./image_classification">Image Classification</a></h3>
      Cats vs. dogs CNN trained with data augmentation, with TensorFlow 1 and
      Keras / TensorFlow 2 versions.
      <br><sub><b>TensorFlow</b> · Keras · CNN</sub>
    </td>
    <td width="50%" valign="top">
      <h3><a href="./coursera">Deep Learning Fundamentals</a></h3>
      Neural networks built from scratch in NumPy while following the
      Deep Learning Specialization: logistic regression, deep networks,
      optimizers (Momentum, Adam) and convolutions step by step.
      <br><sub><b>NumPy</b> · TensorFlow · Keras</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="./plate_number"><img src="./plate_number/results/noise_series.png" alt="Licence plate recognition: classic vs. fast-alpr"></a>
      <h3><a href="./plate_number">Licence Plate Recognition</a></h3>
      A rebuilt 2004-style plate reader (edges, segmentation, template
      matching) against fast-alpr, a YOLO detector plus transformer reader.
      <br><sub><b>OpenCV</b> · YOLOv9 · ONNX · OCR</sub>
    </td>
    <td width="50%" valign="top"></td>
  </tr>
</table>

## Getting started

```bash
git clone https://github.com/santiago-pan/computer_vision.git
cd computer_vision
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Each project is self-contained: `cd` into its folder and follow its README.

## Repository layout

```
.
├── ecg_digitizer/           # ECG printouts to signals: OpenCV vs. pretrained U-Net
├── banknote_detector/       # Banknote recognition: AKAZE vs. LightGlue
├── products_detector/       # Shelf product detection: AKAZE vs. OWLv2 + DINOv2
├── lane_detection/          # Classic lane detection vs. UFLDv2
├── plate_number/            # Licence plate reading: 2004 style vs. fast-alpr
├── neural_style_transfer/   # Style transfer: 2015 optimisation vs. AdaIN vs. StyleID
├── image_classification/    # Cats vs. dogs CNN
├── galaxy/                  # Procedural 3D starfield video
├── icon-detector/           # App icon localisation in screenshots
└── coursera/                # Deep learning fundamentals from scratch
```

# Products Detector: AKAZE (2019) vs. OWLv2 + DINOv2 + LightGlue

Find every package of one product on a supermarket shelf, given a single
photo of that product and no training. In 2019 I did this with AKAZE
features in a sliding window. This folder keeps that detector and runs it
next to a modern **detect, retrieve, verify** pipeline built from 2023 models,
on three hand-labelled shelf photos.

<p align="center">
  <img src="./results/comparison.jpg" alt="AKAZE vs. the modern pipeline on a juice shelf" width="100%">
  <br><sub>Searching shelf 1 for two products. Dashed boxes are packages the method missed.</sub>
</p>

| | AKAZE (2019) | OWLv2 + DINOv2 + LightGlue | Same, products competing |
| --- | :---: | :---: | :---: |
| Average precision (mean of 4 products) | 0.38 | **0.86** | **0.92** |
| Packages found, of 52 | 8 | 32 | 49 |
| Wrong detections | 4 | 13 | 26 |
| Time, one product on one shelf (Apple M-series) | 0.6 s | 3.9 s per shelf, then 3.7 s per product | same |

Average precision summarises every threshold at once (1.0 is perfect). The
counts use one fixed threshold per method: 24 inliers for AKAZE, as in 2019,
and 75 (or 32) inliers for the modern pipeline, its best on these shelves.

## The test

The products are juice cartons, and the hard part is telling them apart:
three of the four targets are the same brand (Dobry) with the same green
design. Only the fruit and a small label change.

| Product | Reference photo | On the shelves |
| --- | :---: | :---: |
| Dobry apple 1L | <img src="./products/producto12.jpg" height="90"> | 24 |
| Dobry orange 1L | <img src="./products/producto7.jpg" height="90"> | 13 |
| Dobry multifruit 1L | <img src="./products/producto6.jpg" height="90"> | 11 |
| Rich apple 1L | <img src="./products/producto8.jpg" height="90"> | 4 |

I drew a box around every target package on the three shelves
([`labels.json`](./labels.json)). Two kinds of package are left out of the
score, neither right nor wrong:

- the 2-litre cartons of the same juices, which share the design;
- the two packages the orange and Rich references were cropped from.

A detection is right if its centre falls on a labelled package of that
product ([`scoring.py`](./scoring.py)).

<p align="center">
  <img src="./results/precision_recall.png" alt="Precision vs. recall per product" width="100%">
</p>

## What the comparison shows

- **AKAZE finds few packages.** At the 2019 threshold it finds 8 of 52.
  Lowering it to 12 inliers finds 23, but with 70 wrong detections. It only
  does well on Rich apple (average precision 0.89), whose reference was cut
  from the same shelf photo. Its boxes are also loose, because the homography
  is fitted to the padded reference.
- **Finding packages is solved; naming them isn't.** OWLv2 puts a box on
  all 52 labelled packages, with no training on shelves. The hard part is
  deciding which boxes are the product.
- **One global embedding isn't enough for look-alikes.** DINOv2 similarity
  alone ranks other Dobry flavours too high. Checking the top 30 candidates
  with LightGlue raises average precision from 0.69 to 0.86. Text, fruit and
  label positions have to line up geometrically.
- **The shared brand design is the main remaining error.** The multifruit
  reference gets 75 to 97 LightGlue inliers on other Dobry cartons,
  because the top half of every Dobry carton is identical. When the four
  references compete and each box goes to the best match, the pipeline finds
  49 of 52. Of its 26 wrong detections, 22 are on packages with no reference,
  mostly other Dobry flavours (peach, apricot, red apple).
- **OWLv2 prompted with the photo is not enough.** Image-guided OWLv2 is the
  simplest one-shot detector, but it finds "a carton like this one", not this
  product (average precision 0.39).

## The pipelines

**AKAZE (2019)** ([`classic.py`](./classic.py)), rewritten from the original
script with its parameters:

1. Pad the reference with a 10% margin and slide a window of that size over
   the shelf, 25% overlap.
2. In each window, match AKAZE features to the reference (brute-force
   Hamming, ratio test 0.75) and fit a RANSAC homography. More than 24
   inliers is a detection.
3. Merge overlapping detections.

The rewrite fixes two bugs: the last row and column of windows were never
scanned, and the reference features were recomputed in every window.

**Detect, retrieve, verify** ([`modern.py`](./modern.py)):

1. **Detect**: [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble)
   (Apache-2.0), an open-vocabulary detector, boxes every package from the
   text "a product package", in overlapping tiles.
2. **Retrieve**: [DINOv2](https://huggingface.co/facebook/dinov2-base)
   (Apache-2.0) embeds each box and the reference. The 30 most similar boxes
   are kept.
3. **Verify**: [ALIKED + LightGlue](https://github.com/cvg/LightGlue)
   (Apache-2.0) match each candidate to the reference. The RANSAC inlier count
   is the score.

Steps 1 and 2 don't depend on the product, so a shelf is indexed once and then
searched for any number of products.

## Where the field is today

- **Detect, then retrieve** is the standard practical design. A generic
  detector trained on dense shelves such as
  [SKU-110K](https://arxiv.org/abs/1904.00853) boxes every package. A
  retrieval model then names each one from a catalogue of reference photos.
  Adding a product means adding a photo, not retraining.
- **Detectors prompted by an example image** have improved, from
  [OS2D](https://arxiv.org/abs/2003.06800), built for shelves, through OWLv2
  to [SAM 3](https://arxiv.org/abs/2511.16719) (2025). A single example is
  ambiguous, though: it can mean "this product" or "any carton". SAM 3's own
  paper finds example prompts score below text prompts.
- **Training-free combinations** of a segmenter, DINOv3 features and LightGlue
  are the current research front for one-shot detection
  ([2026](https://arxiv.org/abs/2605.04501)). They are close to the pipeline
  here.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detect.py products/producto12.jpg products/estante1.jpg                 # modern
python detect.py products/producto12.jpg products/estante1.jpg --method akaze  # 2019
python evaluate.py              # the full comparison (~3 min); --cached to redraw only
```

The models (OWLv2, DINOv2, ALIKED, LightGlue: about 1 GB) download on first use.

## The 2019 version

The original demo searched shelf 3 for a 2-litre orange carton, the one
`producto15.jpg` was cropped from, so one of its matches was the reference
itself.

| Keypoints and boxes | Detections |
| :---: | :---: |
| <img src="./results/color_map_producto15_estante3.jpg" height="300"> | <img src="./results/detection_map_producto15_estante3.jpg" height="300"> |

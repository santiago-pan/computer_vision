# Licence Plate Recognition: 2004 vs. today

In 2004 I photographed 14 parked cars in Cádiz and Jerez to test a plate
reader for a university project. The original code is lost, so this folder
rebuilds that **classic pipeline** and runs it next to **fast-alpr**, a modern
open-source reader, on the same photos.

<p align="center">
  <img src="./results/noise_series.png" alt="Classic reader vs. fast-alpr as noise increases" width="100%">
  <br><sub>One plate under increasing noise. Each cell is one plate character: green right, red wrong, grey missing. Plates are pixelated for privacy.</sub>
</p>

| | Classic (2004 style) | fast-alpr (2025) |
| --- | :---: | :---: |
| Plates read exactly | **3 / 14** | **12 / 14** |
| Characters right | 62% | 96% |
| Time per photo (Apple M-series) | 3 ms | 14 ms |
| Training data | none, hand-tuned on these photos | trained on plates from 60+ countries |

## The two pipelines

**Classic** ([`classic.py`](./classic.py)), a reconstruction of a typical 2004 design:

1. **Locate**: vertical Sobel edges → morphological closing → plate-shaped regions.
2. **Segment**: local thresholding, the blue EU strip removed by colour, then
   connected components of character size.
3. **Read**: each character is compared with templates rendered from DIN fonts
   (the typeface family on Spanish plates). The Spanish plate formats
   (`1234 BCD`, `CA 1234 AB`) decide which positions are digits and which are letters.

**Modern** ([fast-alpr](https://github.com/ankandrew/fast-alpr), MIT):

1. **Detect**: a YOLOv9-tiny plate detector (ONNX, 384 px input).
2. **Read**: a Compact Convolutional Transformer
   ([fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)) reads the
   whole plate in one pass, with no character segmentation.

## What the comparison shows

- **Noise breaks the classic chain.** At 20% noise, segmentation starts
  merging and splitting characters. At 35% it can't find the plate at all.
  fast-alpr reads all five variants perfectly.
- **Every classic stage passes its mistakes on.** A wrong threshold gives wrong
  blobs, which give wrong letters. The modern reader skips segmentation entirely.
- **Neither handles everything.** Both miss the square two-row plate, and both
  get one character wrong on an old provincial plate. Rare layouts are still
  hard when they're scarce in training data.

<details>
<summary>Per-photo results</summary>

| Photo | Classic | fast-alpr |
| --- | :---: | :---: |
| `coche1.jpg` | ✗ (86%) | ✓ (100%) |
| `coche1EfectoIluminiacion.jpg` | ✗ (86%) | ✓ (100%) |
| `coche1Ruido20%.jpg` | ✗ (43%) | ✓ (100%) |
| `coche1Ruido30.jpg` | ✗ (14%) | ✓ (100%) |
| `coche1Ruido35.jpg` | ✗ (0%) | ✓ (100%) |
| `coche2.jpg` | ✗ (50%) | ✓ (100%) |
| `coche3.jpg` (two-row plate) | ✗ (50%) | ✗ (50%) |
| `coche4.jpg` | ✓ (100%) | ✓ (100%) |
| `coche5.JPG` | ✗ (25%) | ✓ (100%) |
| `coche6.JPG` | ✓ (100%) | ✓ (100%) |
| `coche7.JPG` | ✗ (86%) | ✓ (100%) |
| `coche8.JPG` | ✓ (100%) | ✓ (100%) |
| `coche9.JPG` | ✗ (43%) | ✓ (100%) |
| `coche10.JPG` | ✗ (88%) | ✗ (88%) |

Percentages are characters right (1 − edit distance / plate length).
</details>

## Where the field is today

- **Two-stage deep pipelines** are the industry standard: a YOLO or DETR
  detector, then a reader that handles the whole plate at once (CRNN+CTC,
  attention models such as TRBA or PARSeq). Mixing synthetic and real plates
  from many countries now beats commercial systems on most benchmarks
  ([Laroca et al., 2025](https://raysonlaroca.github.io/papers/laroca2025advancing-published.pdf)).
- **Any plate layout**: vision-and-language models read single-row, two-row
  and motorcycle plates with one model, up to 99.9% on UFPR-ALPR
  ([2025](https://arxiv.org/pdf/2510.10533)).
- **General vision-language models** (Gemini, Qwen-VL, GPT) read
  plates with no training and do well on hard photos
  ([2026](https://arxiv.org/pdf/2607.02025)). They are slower and costlier
  than a dedicated reader, though, and can invent characters.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py   # needs assets/frames/*.jpg and assets/labels.json
```

fast-alpr downloads its two models (11 MB) on first use.

## Privacy

The photos show real plates, so they and their labels stay out of the
repository (`assets/` is gitignored). The code publishes only per-character
right/wrong results and pixelated plates.

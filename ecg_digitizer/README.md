<h1 align="center">ECG Digitizer</h1>

<p align="center">
  Turns ECG printouts back into signals a computer can analyse.<br>
  A classic OpenCV tracer against a pretrained neural network, scored on the exact signal.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10">
  <img src="https://img.shields.io/badge/OpenCV-4-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV 4">
  <img src="https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch U-Net">
  <img src="https://img.shields.io/badge/output-CSV%20%C2%B7%20WFDB-257de0" alt="Output: CSV and WFDB">
</p>

<p align="center">
  <img src="./results/hero.png" alt="A tilted, shaded photo of an ECG, and the six signals read from it" width="100%">
  <br><sub>Real output of the classic tracer. The photo is simulated from a PDF page, and it is the easiest of the four pages: its leads don't cross.</sub>
</p>

More than 12 years ago I worked at a company that, among other things, tried to scan
paper electrocardiograms and turn them into data. This project tries the problem again
with today's tools, and three things stood out:

- **Sometimes there is nothing to scan.** ECGs exported as PDF can still hold the
  signal as vector lines. Reading those gives the exact values, with no image processing.
- **The old approach holds up.** On 36 test images, classic tracing beat a pretrained
  2026 neural network in 31.
- **The old problem is still open.** Where one lead's heartbeat runs through another,
  both methods get most of it wrong.

| | Classic (OpenCV) | Open-ECG-Digitizer (2026) |
| --- | :---: | :---: |
| Better signal-to-noise ratio, 36 images | **31** | 5 |
| Mean signal-to-noise ratio (a flat line gets 0 dB) | **11.4 dB** | 6.9 dB |
| Same, only the page where leads don't cross | 14.1 dB | 13.2 dB |
| Signal within 0.1 mV (1 mm on paper) | 94% | 77% |
| Same, only where leads cross | 43% | 20% |
| Time per image at 200 dpi (Apple M3 Max, CPU) | 1–2 s | 5–11 s |

The classic tracer was tuned on these pages and does a narrower job, so read
[how fair is it?](#how-fair-is-it) before drawing conclusions.

> [!WARNING]
> This is an experiment, not a medical device. Don't use it for diagnosis.

## How it works

```mermaid
flowchart LR
    PDF[ECG as PDF] --> V[Read the vector lines]
    V --> S[Exact signal]
    S --> O[CSV, WFDB, quality report]
    PDF --> D[36 clean and damaged images]
    D --> C[Classic tracer]
    D --> N[Pretrained U-Net]
    C --> E[Score]
    N --> E
    S -- right answer --> E
```

The usual difficulty in testing a digitizer is not having the true signal. Here the PDF
provides it, so every image can be scored sample by sample.

## Where leads cross

<p align="center">
  <img src="./results/traces.png" alt="Classic tracer and pretrained AI drawn over the exact signal" width="100%">
  <br><sub>Three seconds of the hardest page, from a clean 200 dpi image. Grey is the exact signal, so grey on its own is what a method missed.</sub>
</p>

- **Crossings decide the result.** Without them the two methods are close. With them,
  the AI leaves gaps and sometimes loses the rest of a lead.
- **The classic method fails silently.** It always draws a line, even where it is
  guessing. The AI leaves a hole, which is safer for later analysis.
- **Those are the parts that matter.** Leads mostly cross at the heartbeats.

## Damaged images

[`damage.py`](./damage.py) makes nine versions of each page: clean at three resolutions,
then rotated, blurred, compressed, shaded, tilted, and a mix that imitates a phone photo.

<p align="center">
  <img src="./results/scores.png" alt="Signal-to-noise ratio of both methods for every page and kind of damage" width="100%">
</p>

- **Percentages flatter both.** An ECG is mostly flat, so drawing a straight line
  already gets 31–65% of a page within 0.1 mV. Signal-to-noise is the fairer number.
- **The AI needs large images.** At 100 dpi it found 1 of 12 leads on one page.
  After doubling the image size it found all 12.
- **The AI's time axis can drift.** On crowded pages it trims the ends and stretches
  the rest to 10 seconds, moving beats by up to 0.45 s. The scores here use the grid
  spacing it measured instead, which was right.

### How fair is it?

- **I tuned the classic method on these pages**, and the AI had never seen them. So I
  also ran both on 12 images neither had seen: the same leads, shuffled and packed closer
  together. The classic method won all 12, by 9.7 to 6.0 dB clean and 9.0 to 3.9 dB as
  photos. On six clean pages of simple synthetic beats without crossings, the AI won all six.
- **The classic method has a narrower job.** It needs a red grid, black ink and one lead
  per row, and is told how many rows to expect. The AI reads lead names, handles many
  layouts and was built for real photos. It recognised the layout of all 36 images.
- **This is two recordings and simulated damage.** Creased paper, handwriting and real
  cameras are harder, and could well reverse the result.

## Inside each method

<details>
<summary><b>Reading the PDF</b>: exact values from vector lines</summary>
<br>

[`vector.py`](./vector.py) finds the drawn lines, takes the scale from the grid and
the printed 1 mV and 1 s marks, and names each lead by matching the outlines of its
label. It then checks the names with the equations that link the six limb leads
(II = I + III, and so on). If anything disagrees, it stops with an error instead of
guessing.

| Check on two recordings, three files | Result |
| --- | --- |
| Same recording exported in two layouts | all 12 leads agree within 1 µV |
| Limb-lead equations | within 6 µV RMS |
| Heart rate, measured / printed by the device | 80 / 80 and 68 / 68 bpm |
| QRS duration | 90 / 90 and 94 / 94 ms |
| QT interval | 374 / 356 and 330 / 350 ms: **not reliable yet** |

It writes CSV, [WFDB](https://physionet.org/content/wfdb/) (the PhysioNet format), a
JSON report with a quality check per lead, and the signal drawn over the original
grid. It never saves names, dates or the device's diagnosis.

The PDF is not the original recording. It holds about 142 samples per second, already
filtered to 0.05–35 Hz, so finer detail is gone.

</details>

<details>
<summary><b>Classic tracer</b>: colour rules and a shortest path</summary>
<br>

[`raster_classic.py`](./raster_classic.py), with techniques that were available back then:

1. **Straighten**: find the four corners of the pink grid and warp it flat.
2. **Scale**: a Fourier transform of the grid lines gives pixels per millimetre.
3. **Ink**: red lines are bright in the red channel, so dividing by the local paper
   brightness leaves only black ink, even in shadow.
4. **Trace**: the cheapest left-to-right path through the ink for each lead (dynamic
   programming). Jumping over white paper, bending and sharing another lead's ink all cost.

</details>

<details>
<summary><b>Pretrained AI</b>: two U-Nets</summary>
<br>

[`raster_modern.py`](./raster_modern.py) runs
[Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) unchanged:

1. **Segment**: a U-Net labels each pixel as trace, grid, text or background.
2. **Straighten and scale** from the grid it found.
3. **Trace** each line in the segmented image, leaving gaps where lines overlap.
4. **Name the leads**: a second U-Net reads the labels and matches them to known layouts.

</details>

## Run it

The recordings are not in this repository, because they are medical data. A made-up
ECG shows how it works:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python tests/fake_pdf.py demo.pdf                 # write a synthetic ECG
python digitize.py demo.pdf -o output/demo        # CSV, WFDB, report and overlay
python -m pytest                                  # tests on real recordings are skipped
```

It reads vector PDFs like the ones it was built on: Spanish headers, one typeface, and
every lead covering the full 10 seconds. Other exports are refused with an error.

To compare the image methods on your own PDFs:

```bash
./get_model.sh                                    # needs Python 3.12; 1.2 GB on disk
python evaluate.py data/*.pdf --save-images output/images
external/venv/bin/python raster_modern.py output/images output/modern
python evaluate.py data/*.pdf --modern output/modern
```

The model peaks at about 24 GB of memory on a 200 dpi page and 36 GB at 300 dpi, so run
nothing else beside it, or leave the 300 dpi images out.
Without it, `python evaluate.py data/*.pdf` scores the classic method alone.

[`PLAN.md`](./PLAN.md) has the full notes: every check, known limits and what was tried
and dropped.

## Where the field is today

- **Digitizing is an active contest topic.** It was a task in the
  [2024 PhysioNet Challenge](https://moody-challenge.physionet.org/2024/results), won with a
  [Hough transform plus U-Net](https://arxiv.org/abs/2410.14185), and returned as a
  [Kaggle competition](https://www.kaggle.com/competitions/physionet-ecg-image-digitization).
- **Segment, then trace** is the usual recipe: a network finds the ink, and
  classic geometry turns it into a signal.
- **Overlapping leads are a known gap.** A [2025 paper](https://arxiv.org/abs/2506.10617)
  trains a U-Net on overlapping traces for exactly this.
- **Some skip the signal.** Other models look for heart disease
  [directly in the picture](https://arxiv.org/abs/2507.19961).

## Credits

- Open-ECG-Digitizer: Stenhede, Bjørnstad and Ranjbar,
  [*Digitizing Paper ECGs at Scale: An Open-Source Algorithm for Clinical Research*](https://doi.org/10.1038/s41746-025-02327-1),
  npj Digital Medicine 2026. [Code and weights](https://github.com/Ahus-AIM/Open-ECG-Digitizer)
  under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), downloaded by
  `get_model.sh` and not included here.

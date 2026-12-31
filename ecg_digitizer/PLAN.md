# ECG Digitizer: plan

Goal: turn ECG PDFs into calibrated digital signals (time in seconds, voltage in
mV, one channel per lead) that software can process.

Status: **all phases are done.** The [README](./README.md) is the summary; this file has the
details, limits and decisions.

## The main finding

**These PDFs are not scans. The signal is still inside them.** The export
software drew each lead as one continuous vector line of 1,418 points. We can
read those points directly, with no image processing.

This also removes the hardest part of the old problem. Where two leads cross on
the page, they are still two separate lines in the file. Where a peak is cut off
at the top of the grid, the hidden points are still there.

So the plan has two routes:

- **Route A, vector:** read the lines from the PDF. Near-exact, and enough for
  these files.
- **Route B, image:** trace the curves from pixels, for scans and photos. Route A
  supplies the correct answer to score it against, which is usually the hard
  thing to get.

## The sample files

There are three files but only two recordings. Both B files hold the same one.

| | A | B, 6 leads per page | B, 12 leads per page |
| --- | --- | --- | --- |
| File in `data/` | `a.pdf` | `b_6_leads.pdf` | `b_12_leads.pdf` |
| Pages | 1 | 2 | 1 |
| Signal | Drifting baseline, noise | Clean, two wide early beats | Same as the 6-lead file |
| Time columns where traces touch | 5.7% | 1.2% and 0% | 6.4% |
| Peaks cut off by the frame | none | lead I | leads I and II, up to 1.05 mV hidden |
| Difficulty as an image | Medium | Easy | Hard |

- **A has unusable chest leads.** The device printed "chest electrodes missing",
  and V5 is perfectly flat. V1–V6 should be extracted but marked unreliable.
- **B may come from a patient simulator.** Its regular beats are 797–804 ms apart,
  which is a single sample of variation, and the patient name is a support
  placeholder. It is good for testing, but don't treat it as typical patient data.

## What was checked

| Check | Result |
| --- | --- |
| Scale | Grid is true size: 10 mm = 28.35 pt, so 25 mm/s and 10 mm/mV hold exactly |
| Duration and sampling | 10.0 s, one point every 7.06 ms (141.7 Hz) |
| Voltage resolution | About 1 µV |
| Same recording in both B layouts | All 12 leads agree within 0.2 µV |
| Lead II = I + III, and the aVR, aVL, aVF equivalents | Up to 5.4 µV RMS, worst sample 78 µV |
| Zero line, from the limb leads | Within 0.3 µV |
| Mean RR interval, A | 746.7 ms measured, 746 ms printed |
| Mean RR interval, B | 879 ms measured without the two wide beats, 879 ms printed |

### Limits of the data

- **It is not the original recording.** The export has 141.7 points per second and
  was already filtered to 0.05–35 Hz. Upsampling to 500 Hz helps compatibility but
  restores no detail. Fine QRS detail and pacemaker spikes may be lost.
- **A few samples disagree by up to 78 µV.** For lead III, only 15–22 of the 1,418
  samples are off by more than 20 µV, and the median error is 0.3 µV or less. The
  likely cause is how the export thins out points, but that isn't proven.
- **The last sample of a lead can jump.** It is drawn that way in the PDF. Leave it
  out of any measurement.
- **The zero line follows a rule of this export software.** 0 mV sits at a fixed height beside
  each lead label. That was measured on A's disconnected lead and confirmed by the
  limb leads. Other brands will need their own rule.

## Phases

### Phase 0: set up safely (done)

- Put the PDFs in `ecg_digitizer/data/` and add that folder to `.gitignore`
  **before** copying anything. This repository pushes to GitHub.
- The files are not fully anonymous. The patient name is a placeholder, but they
  still show a clinic name and address, a birth date, a patient ID and exam dates.
  The clinic is also in the PDF metadata.
- **Nothing in the repository or in any output may name the manufacturer, device,
  clinic or location.** Exports keep measurements only.
- Published figures show only the grid area, never the header.
- The copies in `data/` have neutral names, because the original filenames contain
  exam dates and times.

### Phase 1: vector extraction (done)

How it works:

1. **Find the traces** by shape: long, unfilled, running left to right. A page
   without any is reported as a scan or as having no ECG.
2. **Calibrate.** The grid gives the exact millimetre, and the drawn 1 s and 1 mV
   bars give speed and gain. The printed caption must agree.
3. **Name the leads.** Labels and captions are outlines, so they are matched with
   stored letter shapes. The limb-lead equations then confirm I to aVF; they catch
   every possible swap among those six.
4. **Read the printed measurements.** Personal fields are never kept.
5. **Join pages**, refusing repeated leads or mismatched headers.

Anything that doesn't add up stops with an error instead of a guess.

**Result:** all three files give 12 named leads, both B files match within 1 µV,
and mean RR is within 1 ms of the printed value.

**Known limits:**

- Only this typeface, Spanish headers, and layouts where every lead covers the
  same time span.
- V1–V6 names rest on the label and page order alone, with no equation to check them.
- If the baseline drifts so far that two leads swap places, the page is refused.
- Traces split into several pieces are not joined yet.

### Phase 2: output and quality report (done)

`python digitize.py ecg.pdf -o out/ecg` writes:

| File | Content |
| --- | --- |
| `ecg.csv` | Time in seconds and one column per lead in mV |
| `ecg.hea`, `ecg.dat` | WFDB, the PhysioNet format that most ECG tools read |
| `ecg_report.json` | Scale, printed measurements, and a quality check per lead |
| `ecg_overlay.png` | The extracted signal drawn over the original grid |

- `--resample 500` adds a second CSV and WFDB copy, named "interpolated". It
  follows the straight lines drawn in the PDF and adds no detail.
- **Quality flags:** flat, noisy (over 8 µV), drifting (over 1 mV) and electrodes
  missing. Only flat and electrodes missing mark a lead unusable. The noise and
  drift limits come from just two recordings, so treat them as hints.
- An electrode message with unfamiliar wording marks every lead unusable.
- The overlay is cropped to the grid, so the header and footer never appear.

**Result:** saved files reload within rounding (0.1 µV for CSV, 0.5 µV for WFDB).
V1–V6 are unusable in A, and every lead is usable in B. Over 99% of samples land on
the printed ink when a separate PDF engine draws the page. A test compares the
saved files with the words in each PDF and finds nothing identifying.

DICOM or HL7 aECG will be added only if a hospital system needs them.

### Phase 3: basic measurements (done)

The command prints these next to the device's values and adds them to the report.

1. **Find beats** in all usable leads combined. A beat must be both tall and steep,
   which separates it from T waves. The limit rises with background noise.
2. **Flag beats** by shape and timing only. Wide: 1.5 times the typical width. Early:
   sooner than 0.8 times the typical interval.
3. **Measure QRS and QT** on the average normal beat. Each is measured again leaving
   out one beat at a time. If it moves by more than 20 ms, or is impossible, it is
   reported as not measured.

| | A measured | A printed | B measured | B printed |
| --- | --- | --- | --- | --- |
| Heart rate, bpm | 80 | 80 | 68 | 68 |
| Mean RR, ms | 747 | 746 | 880 | 879 |
| QRS, ms | 90 | 90 | 94 | 94 |
| QT, ms | 374 | 356 | 330 | 350 |
| Flagged beats | none | | 4.29 s and 8.25 s, wide and early | |

- **The QRS match is partly by design.** The edge limits were chosen while looking at
  these two recordings, so it is not independent proof.
- **QT is about 20 ms off, in opposite directions.** One reason in B is that the
  tangent method leaves out the T wave's slow tail. A has only two usable leads,
  both weak in the T wave. Don't rely on QT yet.
- **Noise:** in 168 synthetic recordings with rising noise, no beat was missed or
  invented. Above a certain level it warns that wide or small beats may be missed.
- An extra beat within 0.36 s of a normal one can be mistaken for its T wave.
- Mean RR counts pauses but not wide beats, because that matches the device.

**Out of scope: diagnosis.** The diagnosis text printed by the device is not read or
stored. That box can also hold notes typed by clinic staff.

**NeuroKit2 was tried and dropped.** On single leads it missed the wide beats in some,
and it gave QRS widths of 96–190 ms on A. SciPy was enough.

The next useful step here would be a public database with beats labelled by experts,
such as MIT-BIH, since two recordings can't show how well this works in general.

### Phase 4: the image route, then vs. now (done)

This follows the other projects here: a classic method against a modern one.

1. **Make test images** from the PDFs: clean at 300, 200 and 100 dpi, then with
   rotation, blur, JPEG damage, shadows and perspective. Route A gives the exact
   answer for each.
2. **Classic (2012 style):** remove the red grid by colour, find dark pixels, and
   follow each trace column by column with OpenCV.
3. **Modern:** a pretrained model, no training to begin with.
4. **Score both** on voltage error, signal-to-noise ratio, percentage of samples
   recovered, and errors at crossings specifically.

**Result: the classic method won on these pages,** with the better signal-to-noise
in 31 of 36 images. Values are classic / pretrained AI:

| Page | Within 0.1 mV: clean 200 dpi | photo | flat line | At crossings, clean 200 dpi | Signal-to-noise, dB: clean 200 dpi | photo |
| --- | --- | --- | --- | --- | --- | --- |
| B, 6 leads, page 2 (no crossings) | 96% / 95% | 94% / 94% | 65% | none | 15.3 / 12.6 | 14.4 / 14.1 |
| B, 6 leads, page 1 | 95% / 91% | 94% / 92% | 31% | 54% / 28% | 16.3 / 7.1 | 14.0 / 7.8 |
| A | 96% / 91% | 97% / 76% | 44% | 61% / 20% | 16.2 / 10.2 | 16.9 / 6.4 |
| B, 12 leads | 93% / 77% | 91% / 17% | 48% | 27% / 15% | 5.7 / 1.8 | 3.4 / −1.6 |

"Flat line" is what drawing a straight line would score. Most of an ECG is nearly flat,
so read the percentages next to it. A flat line gets about 0 dB.

- **Without crossings they are close,** and the AI is better in 3 of 9 versions.
- **With crossings the AI leaves gaps** at tall heartbeats and sometimes loses the rest
  of a lead. The classic method always draws something, so it can also be wrong without
  showing it. Neither is good at crossings.
- **Low resolution breaks the AI,** but only because it isn't enlarged first. At 100 dpi
  it found 1 of 12 traces on B. After doubling the image size it found all 12.
- **The AI's own time scale is wrong on crowded pages.** It cuts up to 0.7 s off the
  ends, then stretches the rest to 10 s, which moves beats by up to 0.45 s. The scores
  above use the grid spacing it measured, which is right. The CSV has both.

**How fair is this?**

- The classic method was tuned on these pages; the AI has never seen them. As a check,
  both traced 12 images neither had seen: real leads in random order, closer together.
  The classic method won all 12 (9.7 against 6.0 dB clean, 9.0 against 3.9 dB as photos).
  This was a one-off check, not part of the scripts, and the heartbeats were the same.
- On six clean drawn pages with simple beats and no crossings, the AI won all six.
- Both are given the lead order and the classic method also the number of rows. The AI
  can read lead names by itself, and got the layout right on all 36 images.
- The classic method needs a red grid, black ink and one lead per row. The AI is built
  for many layouts and real photos. All the damage here is simulated.
- Start time, and the 0 mV level of each lead, are not scored, because the image doesn't
  show them.
- The classic method is not the old company's. It only uses techniques of that period.

**To run it** (needs `external/`, which is not committed):

```
python evaluate.py data/*.pdf --save-images output/images
external/venv/bin/python raster_modern.py output/images output/modern
python evaluate.py data/*.pdf --modern output/modern
python figure.py data/b_12_leads.pdf --case "clean 200 dpi" --hero data/b_6_leads.pdf 2
```

The AI takes 1–25 s per image on the CPU and **24 GB of memory at 200 dpi, 36 GB at
300 dpi**, so run one at a time. It doesn't run on the Mac GPU without changes. `./get_model.sh`
sets it up, with fixed versions and checksums.

Add real printed-and-scanned pages if possible. Synthetic damage is always easier
than the real thing.

**Done:** the table per file and damage level is `output/image_scores.csv`, and the
figures are in `results/`.

| Modern candidate | Why | Watch out for |
| --- | --- | --- |
| [Open-ECG-Digitizer](https://github.com/Ahus-AIM/Open-ECG-Digitizer) (**first choice**) | Handles photos and any set of leads; weights included; active | CC BY-SA licence; Python 3.12; **tested here, results above** |
| [ECG-Digitiser](https://github.com/felixkrones/ECG-Digitiser) | Won the 2024 PhysioNet Challenge; BSD-2 licence | Its weights expect 3 rows of 4 short leads, not our layout, so it probably needs retraining |
| [ECGtizer](https://github.com/UMMISCO/ecgtizer) | Aimed at PDFs and paper; Unlicense | Not evaluated yet |

If training is needed, [ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit)
(BSD-3) makes synthetic ECG images from public recordings.

### Phase 5: publish (done)

- README with three figures, featured at the top of the main README.
- `python tests/fake_pdf.py demo.pdf` writes a made-up ECG, so anyone can try the tool
  without the real files.
- Checked in a clean copy with a fresh install: every command works, and the tests on
  real recordings are skipped.

## Technical choices

- **pdfplumber** to read the PDF. It is MIT licensed and works with the repo's
  Python 3.10. On these files it returned the same points as PyMuPDF, which is
  AGPL and whose current version needs Python 3.11.
- **Separate environment for the modern model**, since it needs Python 3.12.
- **Tests from generated PDFs**, so the test suite never contains the real files.

```
ecg_digitizer/
├── PLAN.md
├── requirements.txt
├── digitize.py        # command line
├── vector.py          # Route A: traces, calibration, lead names
├── labels.py          # reads outlined letters, using glyphs.json
├── header.py          # printed values, personal data removed
├── quality.py         # flags per lead
├── measure.py         # beats, rate, QRS and QT
├── output.py          # CSV, WFDB and JSON report
├── overlay.py         # signal drawn over the page
├── damage.py          # clean and damaged test images
├── raster_classic.py  # Route B, 2012 style
├── raster_modern.py   # Route B, pretrained model
├── evaluate.py        # scores image methods against Route A
├── figure.py          # comparison figures
├── results/           # published figures, no headers
├── tests/
├── data/, output/     # PDFs and results, never committed
├── external/          # pretrained model, never committed
├── get_model.sh       # downloads the pretrained model
└── README.md
```

## Main risks

| Risk | Response |
| --- | --- |
| Only one device and software version tested | Avoid fixed positions; collect PDFs from other brands before claiming wider support |
| Other PDFs may split a trace into pieces or store it as an image | Refused with a clear error today; join pieces when a real example turns up |
| Wrong lead names produce believable but wrong data | Limb-lead equations and label matching must agree, otherwise stop with an error |
| Results mistaken for medical advice | Clear notice in the README and output; no diagnosis |

## Questions to settle

1. **Are there other samples?** Another brand's PDF or a real paper scan would be
   the most useful addition.

## Related work

A [2026 JMIR study](https://formative.jmir.org/2026/1/e80597) also rebuilds ECG
signals from vector paths in PDFs, calibrated on the 1 mV mark. Only its search
summary was available for this plan, so read it in full before supporting other brands.

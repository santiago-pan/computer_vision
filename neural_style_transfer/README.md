# Neural Style Transfer: 2015 optimisation vs. AdaIN vs. Stable Diffusion

Repaint a photo in the style of a painting. In 2019 I implemented the
original method (Gatys et al., 2015) in TensorFlow 1 and 2: optimise the
pixels until the image's VGG-19 features match the photo's content and the
painting's textures. This folder runs that code next to two later
generations, on the same photos and public-domain paintings.

<p align="center">
  <img src="./results/comparison.jpg" alt="Optimisation vs. AdaIN vs. StyleID" width="100%">
  <br><sub>Paintings: Van Gogh, <i>The Starry Night</i> (1889); Hokusai, <i>The Great Wave</i> (c. 1831); Munch, <i>The Scream</i> (1893). All public domain, via Wikimedia Commons.</sub>
</p>

| | Optimisation (my 2019 code) | AdaIN (2017) | StyleID (2024) |
| --- | :---: | :---: | :---: |
| How it works | 1,000 gradient steps on the pixels | one pass through a trained network | style injected into Stable Diffusion's attention |
| Training | none | a decoder, trained once for any style | none (uses Stable Diffusion 1.4) |
| Time per image (Apple M-series) | 12 min (CPU) | 0.1 s (GPU) | 30 s (GPU) |
| Content distance to the photo (LPIPS, lower keeps more) | 0.58 | 0.56 | 0.55 |
| Style distance to the painting (log10 Gram difference, lower is closer) | −0.50 | −0.49 | −0.06 |

All three use the same photos, at a long side of 512–600 pixels. TensorFlow
has no working GPU support on this Mac, so the 2019 code ran on the CPU. Part
of that run shared the machine with other jobs; on its own it takes about 10
minutes.

## What the comparison shows

- **Optimisation copies textures, everywhere.** It matches the painting's
  feature statistics directly, so it scores best on the Gram metric, tied with
  AdaIN. It also
  paints the wave's foam into the sky and Van Gogh's swirls onto the
  mountains, because it has no idea what is sky and what is mountain.
- **AdaIN makes it instant, at a cost in quality.** A single forward pass
  transfers the colour and texture statistics. It works for any painting,
  about 7,000× faster, but leaves repeated texture patches and smears fine
  detail.
- **StyleID keeps the scene and borrows the painting's vocabulary.** The
  photo's attention queries decide where things are, and the painting's
  keys and values decide what they look like. Boats, houses and reflections
  stay intact. The Starry Night canal even gets a swirling yellow moon.
  It is also the most conservative: with The Great Wave it mostly recolours
  the photo. On average its Gram distance is about 2.8 times the others'.
- **The metrics barely separate the methods.** Content distance is about
  the same for all three, and both metrics change more with the choice of
  painting than with the method. The Gram metric is the quantity the 2015
  method minimises, so it favours it by construction. Recent papers use
  ArtFID and CSD style similarity instead, which need large image sets or
  extra models. Look at the [full grid](./results/all_results.jpg).

## The three methods

**Optimisation, 2015 method** ([`tensorflow2/neural_style_transfer.py`](./tensorflow2/neural_style_transfer.py),
my 2019 code). The output starts as the photo. Adam updates its pixels for
1,000 steps to minimise content loss (VGG-19 `block5_conv2` features of the
photo), style loss (Gram matrices of `block1`–`block5_conv1` of the painting)
and total variation. A TensorFlow 1 version is in [`tensorflow1/`](./tensorflow1).

**AdaIN** ([`adain.py`](./adain.py), Huang & Belongie 2017). A VGG encoder,
then adaptive instance normalisation: the photo's features take the
painting's per-channel mean and standard deviation. A decoder trained on
COCO photos and WikiArt paintings turns them back into an image. Weights
from [pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN) (MIT).

**StyleID** ([`styleid.py`](./styleid.py), Chung et al., CVPR 2024). Both
images are inverted into Stable Diffusion's noise space with DDIM (50
steps). The photo is then regenerated. In the decoder's self-attention
layers, its queries are blended with the original ones (γ = 0.75), while the
keys and values come from the painting. A temperature of τ = 1.5 sharpens
the attention, and the starting noise takes the painting's colour statistics.
Adapted from the authors' [diffusers implementation](https://github.com/jiwoogit/StyleID) (MIT).

## Where the field is today

- **Feed-forward networks** made style transfer real-time from 2016: one
  network per style at first, then any style (AdaIN and WCT in 2017,
  transformer-based StyTr² in 2022). This is what phone apps run.
- **Diffusion models** took over from 2023. Training-free methods such as
  StyleID manipulate a pretrained model's attention, so they need no
  style-transfer training at all.
- **The 2025–26 work** refines that recipe. Examples include scheduling the
  style injection over layers and timesteps
  ([NTIRE 2026](https://arxiv.org/abs/2605.26538), which improves on StyleID's
  ArtFID by 6%), injecting into specific SDXL blocks
  ([AttenST](https://arxiv.org/abs/2503.07307)), and moving to rectified-flow
  models without inversion ([2025](https://arxiv.org/abs/2511.20986)). They
  are evaluated with ArtFID and CSD style similarity.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./get_weights.sh                       # AdaIN weights (94 MB)

python compare.py --method adain       # seconds
python compare.py --method styleid     # downloads Stable Diffusion 1.4 (2.1 GB), ~5 min
python compare.py --method gatys       # ~2 h on a Mac CPU
python compare.py --evaluate           # metrics and figures in results/

# One image with the 2019 code
cd tensorflow2 && python neural_style_transfer.py images/content_3.jpg ../styles/great_wave.jpg out.jpg
```

Stable Diffusion 1.4 is released under the CreativeML OpenRAIL-M licence.

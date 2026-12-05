"""Metrics and figures for compare.py.

Two common, lightweight measures, computed with every output resized to the
content photo's size (long side 512):

- Content distance: LPIPS (AlexNet) between the output and the content photo.
  Lower keeps more of the photo.
- Style distance: mean squared difference of VGG-19 Gram matrices
  (relu1_1 ... relu4_1) between the output and the painting, in log10. Lower
  means closer colours and textures. The 2015 method minimises almost exactly
  this quantity, so it is favoured by construction.

Neither replaces looking at the images: style transfer has no ground truth.
"""
import json

import numpy as np
import torch
from PIL import Image

from compare import CONTENTS, METHODS, OUT, STYLES, TIMES, pairs

LABELS = {'gatys': 'Optimisation, 2015 method\n(TensorFlow 2 code, 2019)', 'adain': 'AdaIN (2017)',
          'styleid': 'StyleID on Stable Diffusion\n(2024)'}
SIDE = 512


def load(path, size=None):
    img = Image.open(path).convert('RGB')
    if size is None:
        s = SIDE / max(img.size)
        size = (round(img.width * s), round(img.height * s))
    return img.resize(size, Image.LANCZOS)


def to_tensor(img):
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255)[None]


class Metrics:
    def __init__(self):
        import lpips
        from adain import WEIGHTS, vgg_net
        self.lpips = lpips.LPIPS(net='alex', verbose=False).eval()
        vgg = vgg_net()
        vgg.load_state_dict(torch.load(f'{WEIGHTS}/vgg_normalised.pth', map_location='cpu'))
        layers = list(vgg.children())
        self.stages = [torch.nn.Sequential(*layers[a:b]).eval() for a, b in [(0, 4), (4, 11), (11, 18), (18, 31)]]

    @torch.no_grad()
    def content(self, out, content):
        return float(self.lpips(to_tensor(out) * 2 - 1, to_tensor(content) * 2 - 1))

    @torch.no_grad()
    def grams(self, img):
        x, out = to_tensor(img), []
        for stage in self.stages:
            x = stage(x)
            f = x.flatten(2)
            out.append(f @ f.transpose(1, 2) / f.shape[2])
        return out

    def style(self, out, style):
        return float(np.log10(np.mean([((a - b) ** 2).mean().item()
                                       for a, b in zip(self.grams(out), self.grams(style))])))


def evaluate():
    m = Metrics()
    rows = {}
    for c, s in pairs():
        content = load(CONTENTS[c])
        style = load(STYLES[s])
        rows[f'{c}__{s}'] = {}
        for method in METHODS:
            out = load(f'{OUT}/{method}/{c}__{s}.jpg', content.size)
            rows[f'{c}__{s}'][method] = {'content': m.content(out, content), 'style': m.style(out, style)}
        print(c, s, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in rows[f'{c}__{s}'].items()})
    times = json.load(open(TIMES))
    summary = {method: {'content_lpips': float(np.mean([r[method]['content'] for r in rows.values()])),
                        'style_log_gram': float(np.mean([r[method]['style'] for r in rows.values()])),
                        'median_seconds': float(np.median(list(times[method].values())))}
               for method in METHODS}
    print(json.dumps(summary, indent=1))
    json.dump({'summary': summary, 'per_pair': rows}, open('results/metrics.json', 'w'), indent=1)
    grid([('lake', 'starry_night'), ('boats', 'great_wave'), ('canal', 'the_scream')], 'results/comparison.jpg')
    grid(pairs(), 'results/all_results.jpg', width=260)


def grid(items, path, width=300):
    """Rows: content, style, then one column per method."""
    from PIL import ImageDraw, ImageFont
    font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 15 if width >= 300 else 13)
    heads = ['Photo', 'Painting'] + [LABELS[m] for m in METHODS]
    pad, head_h = 6, 44
    tiles = []
    for c, s in items:
        content = load(CONTENTS[c])
        h = round(content.height * width / content.width)
        row = [content.resize((width, h), Image.LANCZOS)]
        st = load(STYLES[s])
        st = st.resize((round(st.width * h / st.height), h), Image.LANCZOS)
        if st.width > width:  # centre crop to the column width
            x = (st.width - width) // 2
            st = st.crop((x, 0, x + width, h))
        else:
            canvas = Image.new('RGB', (width, h), (252, 252, 251))
            canvas.paste(st, ((width - st.width) // 2, 0))
            st = canvas
        row.append(st)
        row += [load(f'{OUT}/{m}/{c}__{s}.jpg').resize((width, h), Image.LANCZOS) for m in METHODS]
        tiles.append(row)
    W = len(heads) * width + (len(heads) - 1) * pad
    H = head_h + sum(r[0].height for r in tiles) + pad * len(tiles)
    out = Image.new('RGB', (W, H), (252, 252, 251))
    d = ImageDraw.Draw(out)
    for i, t in enumerate(heads):
        d.multiline_text((i * (width + pad) + 4, 4), t, fill=(34, 34, 34), font=font, spacing=2)
    y = head_h
    for row in tiles:
        for i, im in enumerate(row):
            out.paste(im, (i * (width + pad), y))
        y += row[0].height + pad
    out.save(path, quality=90)

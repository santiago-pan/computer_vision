"""AdaIN: real-time style transfer for any style (Huang & Belongie, ICCV 2017).

A VGG-19 encoder maps both images to relu4_1 features. Adaptive instance
normalisation gives the content features the per-channel mean and standard
deviation of the style features, and a trained decoder turns the result back
into an image: one forward pass, no optimisation.

Network definition and weights from https://github.com/naoto0804/pytorch-AdaIN
(MIT licence); download the weights with get_weights.sh.
"""
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

WEIGHTS = 'weights'


def decoder_net():
    def block(cin, cout, relu=True):
        layers = [nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(cin, cout, (3, 3))]
        return layers + [nn.ReLU()] if relu else layers
    up = nn.Upsample(scale_factor=2, mode='nearest')
    return nn.Sequential(*block(512, 256), up, *block(256, 256), *block(256, 256), *block(256, 256),
                         *block(256, 128), nn.Upsample(scale_factor=2, mode='nearest'), *block(128, 128),
                         *block(128, 64), nn.Upsample(scale_factor=2, mode='nearest'), *block(64, 64),
                         *block(64, 3, relu=False))


def vgg_net():
    def conv(cin, cout):
        return [nn.ReflectionPad2d((1, 1, 1, 1)), nn.Conv2d(cin, cout, (3, 3)), nn.ReLU()]
    pool = lambda: nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True)
    return nn.Sequential(nn.Conv2d(3, 3, (1, 1)), *conv(3, 64), *conv(64, 64), pool(),
                         *conv(64, 128), *conv(128, 128), pool(),
                         *conv(128, 256), *conv(256, 256), *conv(256, 256), *conv(256, 256), pool(),
                         *conv(256, 512), *conv(512, 512), *conv(512, 512), *conv(512, 512), pool(),
                         *conv(512, 512), *conv(512, 512), *conv(512, 512), *conv(512, 512))


def adaptive_instance_norm(content, style, eps=1e-5):
    c_mean, c_std = content.mean((2, 3), keepdim=True), content.std((2, 3), keepdim=True) + eps
    s_mean, s_std = style.mean((2, 3), keepdim=True), style.std((2, 3), keepdim=True) + eps
    return (content - c_mean) / c_std * s_std + s_mean


def to_tensor(img, max_side):
    img = img.convert('RGB')
    s = max_side / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(255)[None]


class AdaIN:
    def __init__(self, device=None, max_side=512):
        self.device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
        vgg = vgg_net()
        vgg.load_state_dict(torch.load(f'{WEIGHTS}/vgg_normalised.pth', map_location='cpu'))
        self.encoder = nn.Sequential(*list(vgg.children())[:31]).eval().to(self.device)  # up to relu4_1
        self.decoder = decoder_net()
        self.decoder.load_state_dict(torch.load(f'{WEIGHTS}/decoder.pth', map_location='cpu'))
        self.decoder.eval().to(self.device)
        self.max_side = max_side

    @torch.no_grad()
    def __call__(self, content, style, alpha=1.0):
        """content, style: PIL images. alpha < 1 keeps more of the content."""
        c = to_tensor(content, self.max_side).to(self.device)
        s = to_tensor(style, self.max_side).to(self.device)
        fc, fs = self.encoder(c), self.encoder(s)
        t = alpha * adaptive_instance_norm(fc, fs) + (1 - alpha) * fc
        out = self.decoder(t).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((out * 255).round().astype(np.uint8))

    def stylize_files(self, content_path, style_path):
        return self(Image.open(content_path), Image.open(style_path))

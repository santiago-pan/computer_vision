#!/usr/bin/env bash
# AdaIN weights (MIT, https://github.com/naoto0804/pytorch-AdaIN). Stable Diffusion 1.4 and
# the Keras VGG-19 weights download automatically on first use.
set -e
cd "$(dirname "$0")"
mkdir -p weights
base=https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0
curl -L -o weights/decoder.pth $base/decoder.pth
curl -L -o weights/vgg_normalised.pth $base/vgg_normalised.pth

#!/usr/bin/env bash
# Download the demo clip and the UFLDv2 weights used by compare.py.
set -euo pipefail
cd "$(dirname "$0")"

# Tonkin Highway, Perth: CC0 public domain, by Evad37 on Wikimedia Commons
# https://commons.wikimedia.org/wiki/File:Tonkin_Highway,_Redcliffe_Bridge_to_Great_Eastern_Highway.ogv
if [ ! -d assets/tonkin ]; then
  mkdir -p assets/tonkin
  curl -L -o assets/tonkin.ogv \
    "https://commons.wikimedia.org/wiki/Special:FilePath/Tonkin_Highway,_Redcliffe_Bridge_to_Great_Eastern_Highway.ogv"
  ffmpeg -loglevel error -i assets/tonkin.ogv -vf fps=10 -start_number 0 assets/tonkin/f%05d.png
  rm assets/tonkin.ogv
fi

# UFLDv2 CULane ResNet-18 weights (787 MB), from the official repository's README
# https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2
if [ ! -f weights/culane_res18.pth ]; then
  mkdir -p weights
  curl -L -o weights/culane_res18.pth \
    "https://drive.usercontent.google.com/download?id=1oEjJraFr-3lxhX_OXduAGFWalWa6Xh3W&export=download&confirm=t"
fi

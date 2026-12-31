#!/usr/bin/env bash
# Download the pretrained model used by raster_modern.py into external/ (1.2 GB with its packages).
# Open-ECG-Digitizer, CC BY-SA 4.0: https://github.com/Ahus-AIM/Open-ECG-Digitizer
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=345f44e3f94769be6c7eef43d30ec71a887d5fca
REPO=Ahus-AIM/Open-ECG-Digitizer
PYTHON=${PYTHON:-python3.12}
mkdir -p external/weights

if [ ! -d external/Open-ECG-Digitizer ]; then
  git init -q external/Open-ECG-Digitizer
  git -C external/Open-ECG-Digitizer fetch -q --depth 1 "https://github.com/$REPO" "$COMMIT"
  GIT_LFS_SKIP_SMUDGE=1 git -C external/Open-ECG-Digitizer checkout -q FETCH_HEAD
fi

# Two weight files (90 MB and 23 MB), checked against the checksums in the repository
weights() {
  if [ ! -f "external/weights/$1" ]; then
    curl -fL -o "external/weights/$1" "https://media.githubusercontent.com/media/$REPO/$COMMIT/weights/$1"
  fi
  echo "$2  external/weights/$1" | shasum -a 256 -c -
}
weights unet_weights_07072025.pt 17fe7071ef270102631306127262fc08c250d79d4e3aeb572ab1719dd34d320b
weights lead_name_unet_weights_07072025.pt 840bd6bf2433ee6c22db67f57c861d9d427f29e10a32eeb334f0bcf061b175a2

# Its own environment, because it needs Python 3.12
if [ ! -d external/venv ]; then
  "$PYTHON" -m venv external/venv
  external/venv/bin/pip install -q torch==2.16.0 torchvision==0.29.2 numpy==2.6.0 scipy==1.18.1 \
    scikit-image==0.26.0 scikit-learn==1.10.0 networkx==3.7 PyYAML==6.0.5 yacs==0.1.8 tqdm==4.70.2 \
    matplotlib==3.11.2 pillow==13.0.0 opencv-python-headless==5.1.0.95 torch-tps==1.2.3
fi
echo "Ready"

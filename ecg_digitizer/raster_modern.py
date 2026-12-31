"""Route B, modern: run the pretrained Open-ECG-Digitizer on a folder of images.

    external/venv/bin/python raster_modern.py IMAGES OUTPUT [--device cpu]

Runs in its own Python 3.12 environment, so it imports nothing from this project.
The model (CC BY-SA 4.0, github.com/Ahus-AIM/Open-ECG-Digitizer) is used as published;
only the device and the list of page layouts are set here. For each image it saves an
.npz with `lines` (12 leads x samples, mV, NaN where lost) and what it worked out.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "external" / "Open-ECG-Digitizer"
WEIGHTS = HERE / "external" / "weights"


def load(device):
    os.chdir(MODEL)                  # its settings use relative paths
    sys.path.insert(0, str(MODEL))
    from src.config.default import get_cfg
    from src.model.inference_wrapper import InferenceWrapper

    settings = dict(get_cfg("src/config/inference_wrapper.yml").MODEL.KWARGS)
    config = settings["config"]
    config.defrost()
    config.SEGMENTATION_MODEL.weight_path = str(WEIGHTS / "unet_weights_07072025.pt")
    config.LAYOUT_IDENTIFIER.unet_weight_path = str(WEIGHTS / "lead_name_unet_weights_07072025.pt")
    config.LAYOUT_IDENTIFIER.config_path = "src/config/lead_layouts_all.yml"
    settings["device"] = device
    return InferenceWrapper(**settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    images, output = sorted(args.images.resolve().glob("*.png")), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    import numpy as np
    from torchvision.io import decode_image
    model = load(args.device)
    for path in images:
        start = time.time()
        try:
            found = model(decode_image(str(path), mode="RGB").unsqueeze(0), layout_should_include_substring=None)
            signal, spacing = found["signal"], found["pixel_spacing_mm"]
            np.savez(output / f"{path.stem}.npz",
                     lines=signal["canonical_lines"].cpu().numpy() / 1000,
                     rows=signal["lines"].cpu().numpy() / 1000,
                     raw=signal["raw_lines"].cpu().numpy(),
                     layout=found["layout_name"], mm_x=float(spacing["x"]), mm_y=float(spacing["y"]),
                     seconds=time.time() - start, error="")
            print(f"{path.stem}: {found['layout_name']}, {len(signal['lines'])} rows, {time.time() - start:.1f} s", flush=True)
        except Exception as problem:     # one bad page shouldn't stop the rest
            np.savez(output / f"{path.stem}.npz", error=f"{type(problem).__name__}: {problem}")
            print(f"{path.stem}: failed, {type(problem).__name__}: {problem}", flush=True)


if __name__ == "__main__":
    main()

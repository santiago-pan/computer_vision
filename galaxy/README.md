# Galaxy Flythrough

Procedurally generated 3D starfield rendered over a nebula background.

<p align="center">
  <img src="./preview.gif" alt="Galaxy flythrough" width="80%">
</p>

## How it works

1. **Generate** 20,000 stars with random positions in a flattened 3D volume,
   random sizes and a palette of warm/cool star colours.
2. **Animate** the field each frame by rotating it around the galactic axis
   and moving the camera forward.
3. **Project** every star onto the image plane with a pinhole camera model
   (`x' = f · x / z`), scaling its size with depth.
4. **Render** the stars as OpenCV keypoints over `nebula.jpeg` and write the
   frames to a 4K video.

## Usage

```bash
python galaxy.py          # renders output3.avi (3840×2160, 24 fps)
python frames2video.py    # optional: assemble exported PNG frames into a video
```

Tweak the constants at the top of `galaxy.py` (`NUM_STARS`, `ANGULAR_SPEED`,
`SPEED`, `FOCAL_LENGTH`, …) to change the look of the galaxy.

# Products Detector

Detects every instance of a product on a supermarket shelf from a single
reference image, using AKAZE feature extraction.

| Product | Scene |
| :---: | :---: |
| <img src="./products/producto15.jpg" height="160"> | <img src="./products/estante3.jpg" height="300"> |

## Results

| Keypoints and bounding boxes | Detections |
| :---: | :---: |
| <img src="./results/color_map_producto15_estante3.jpg" height="360"> | <img src="./results/detection_map_producto15_estante3.jpg" height="360"> |

## Usage

```bash
python product_detector.py products/producto15.jpg products/estante3.jpg
```

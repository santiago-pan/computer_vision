# Image Classification: Cats vs. Dogs

A convolutional neural network that classifies images as **cat** or **dog**,
implemented twice: with TensorFlow 1 and with Keras on TensorFlow 2.

<p align="center">
  <img src="./tensorflow2/train.py_plot.png" alt="Training curves" width="60%">
</p>

## Model

- Three VGG-style blocks of `Conv2D (3×3, ReLU, He init)` → `MaxPooling2D` → `Dropout`
- Dense classifier (128 units + dropout) with a sigmoid output (binary cross-entropy)
- Data augmentation with `ImageDataGenerator`: shifts and horizontal flips

## Dataset

Download the [Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
dataset and arrange it as:

```
dataset_dogs_vs_cats/
├── train/{cats,dogs}/
└── test/{cats,dogs}/
```

## Usage

```bash
pip install tensorflow keras pillow

# TensorFlow 2 / Keras
cd tensorflow2 && python train.py

# TensorFlow 1
cd tensorflow && python train.py
python predict.py <image>
```

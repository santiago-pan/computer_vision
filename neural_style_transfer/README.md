# Neural Style Transfer

Repaints a content photo in the style of an artwork by optimising the image
so that its VGG-19 features match the **content** of one image and the
**style** (Gram matrices) of another.

<p align="center">
  <img src="./infograph_4.png" alt="Neural style transfer: content + Guernica style" width="90%">
</p>

There are two implementations:

- [`tensorflow1/`](./tensorflow1): the classic graph-based version
- [`tensorflow2/`](./tensorflow2): eager execution with Keras and `tf.GradientTape`

## Results

| Style | Content | TensorFlow 1 | TensorFlow 2 |
| :---: | :---: | :---: | :---: |
| <img src="./tensorflow1/images/pattern_5.png" height="80"><br>Van Gogh | <img src="./tensorflow1/images/content_1.jpg" height="80"> | <img src="./tensorflow1/results/generated_image_1.jpg" height="200"> | <img src="./tensorflow2/results/generated_image_1.jpg" height="200"> |
| <img src="./tensorflow1/images/pattern_1.jpg" height="80"><br>Picasso, *Guernica* | <img src="./tensorflow1/images/content_4.jpg" height="80"> | <img src="./tensorflow1/results/generated_image_2.png" height="200"> | <img src="./tensorflow2/results/generated_image_2.jpg" height="200"> |
| <img src="./tensorflow1/images/pattern_3.jpg" height="80"><br>Yayoi Kusama | <img src="./tensorflow1/images/content_3.jpg" height="80"> | <img src="./tensorflow1/results/generated_image_3.png" height="200"> | <img src="./tensorflow2/results/generated_image_3.jpg" height="200"> |

## Usage

```bash
cd tensorflow2
# set content_path and style_path in neural_style_transfer.py
python neural_style_transfer.py   # intermediate results are written to output/
```

## References

- [Coursera: Art Generation with Neural Style Transfer](https://www.coursera.org/learn/convolutional-neural-networks)
- [TensorFlow: Neural style transfer tutorial](https://www.tensorflow.org/tutorials/generative/style_transfer)
- Gatys et al., [*A Neural Algorithm of Artistic Style*](https://arxiv.org/abs/1508.06576) (2015)

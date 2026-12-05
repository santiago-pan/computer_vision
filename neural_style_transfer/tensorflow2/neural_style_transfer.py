"""Neural style transfer by optimisation (Gatys et al., 2015), TensorFlow 2.

The output image starts as the content photo and is optimised with Adam so
that its VGG-19 features match the content photo (block5_conv2) and the Gram
matrices of the style image (block1-5_conv1), with a total-variation penalty.

Usage:
    python neural_style_transfer.py images/content_3.jpg ../styles/great_wave.jpg out.jpg
"""
import argparse
import time

import numpy as np
import tensorflow as tf

from nst_utils import load_img, tensor_to_image

CONTENT_LAYERS = ['block5_conv2']
STYLE_LAYERS = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']
STYLE_WEIGHT = 1e-2
CONTENT_WEIGHT = 1e4
TOTAL_VARIATION_WEIGHT = 30


def vgg_layers(layer_names):
    """A VGG-19 (ImageNet weights) that returns the given intermediate layers."""
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in layer_names]
    return tf.keras.Model([vgg.input], outputs)


def gram_matrix(input_tensor):
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations


class StyleContentModel(tf.keras.models.Model):
    def __init__(self, style_layers, content_layers):
        super().__init__()
        self.vgg = vgg_layers(style_layers + content_layers)
        self.style_layers = style_layers
        self.content_layers = content_layers
        self.num_style_layers = len(style_layers)
        self.vgg.trainable = False

    def call(self, inputs):
        """Expects float input in [0, 1]."""
        preprocessed_input = tf.keras.applications.vgg19.preprocess_input(inputs * 255.0)
        outputs = self.vgg(preprocessed_input)
        style_outputs, content_outputs = outputs[:self.num_style_layers], outputs[self.num_style_layers:]
        style_outputs = [gram_matrix(s) for s in style_outputs]
        return {'content': dict(zip(self.content_layers, content_outputs)),
                'style': dict(zip(self.style_layers, style_outputs))}


def clip_0_1(image):
    return tf.clip_by_value(image, clip_value_min=0.0, clip_value_max=1.0)


def stylize(content_path, style_path, epochs=10, steps_per_epoch=100, verbose=True):
    """Return the stylised image (PIL) after epochs * steps_per_epoch Adam steps."""
    content_image = load_img(content_path)
    style_image = load_img(style_path)
    extractor = StyleContentModel(STYLE_LAYERS, CONTENT_LAYERS)
    style_targets = extractor(style_image)['style']
    content_targets = extractor(content_image)['content']
    opt = tf.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)
    image = tf.Variable(content_image)

    def style_content_loss(outputs):
        style_loss = tf.add_n([tf.reduce_mean((outputs['style'][n] - style_targets[n]) ** 2)
                               for n in outputs['style']])
        content_loss = tf.add_n([tf.reduce_mean((outputs['content'][n] - content_targets[n]) ** 2)
                                 for n in outputs['content']])
        return (style_loss * STYLE_WEIGHT / len(STYLE_LAYERS) +
                content_loss * CONTENT_WEIGHT / len(CONTENT_LAYERS))

    @tf.function()
    def train_step(image):
        with tf.GradientTape() as tape:
            loss = style_content_loss(extractor(image))
            loss += TOTAL_VARIATION_WEIGHT * tf.image.total_variation(image)
        grad = tape.gradient(loss, image)
        opt.apply_gradients([(grad, image)])
        image.assign(clip_0_1(image))

    start = time.time()
    for n in range(epochs):
        for _ in range(steps_per_epoch):
            train_step(image)
        if verbose:
            print(f'epoch {n + 1}/{epochs}  {time.time() - start:.0f} s')
    return tensor_to_image(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('content')
    parser.add_argument('style')
    parser.add_argument('output')
    parser.add_argument('--epochs', type=int, default=10, help='100 Adam steps each')
    args = parser.parse_args()
    stylize(args.content, args.style, epochs=args.epochs).save(args.output)


if __name__ == '__main__':
    main()

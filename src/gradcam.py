import numpy as np
import tensorflow as tf

from PIL import Image

from src.prediction import preprocess_image


def generate_gradcam(model, image, class_index):
    """
    Generate a Grad-CAM heatmap for a predicted tomato leaf class.
    Returns an overlay image and the raw heatmap.
    """

    base_model = model.get_layer("mobilenetv2_1.00_224")

    feature_layer = base_model.get_layer("out_relu")

    processed_image = preprocess_image(image)

    gap_layer = model.get_layer("global_average_pooling2d")
    dropout_layer = model.get_layer("dropout")
    classifier_layer = model.get_layer("dense")

    with tf.GradientTape() as tape:
        model_input = tf.keras.applications.mobilenet_v2.preprocess_input(
            processed_image
        )

        features = base_model(
            model_input,
            training=False
        )

        tape.watch(features)

        pooled = gap_layer(features)
        dropped = dropout_layer(pooled, training=False)
        predictions = classifier_layer(dropped)

        class_score = predictions[:, class_index]

    gradients = tape.gradient(class_score, features)

    if gradients is None:
        raise RuntimeError("Could not calculate Grad-CAM gradients.")

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2),
        keepdims=True
    )

    heatmap = tf.reduce_sum(
        weights * features,
        axis=-1
    )[0]

    heatmap = tf.maximum(heatmap, 0)

    maximum = tf.reduce_max(heatmap)

    heatmap = tf.math.divide_no_nan(heatmap, maximum)

    heatmap_array = heatmap.numpy()

    heatmap_image = Image.fromarray(
        np.uint8(heatmap_array * 255)
    )

    heatmap_image = heatmap_image.resize(
        image.size,
        Image.Resampling.BILINEAR
    )

    heatmap_array = np.asarray(
        heatmap_image,
        dtype=np.float32
    ) / 255.0

    # Red-yellow heatmap overlay
    colored_heatmap = np.zeros(
        (*heatmap_array.shape, 3),
        dtype=np.uint8
    )

    colored_heatmap[..., 0] = 255
    colored_heatmap[..., 1] = np.uint8(
        heatmap_array * 220
    )

    original = np.asarray(
        image.convert("RGB"),
        dtype=np.float32
    )

    overlay_array = (
        0.55 * original
        + 0.45 * colored_heatmap.astype(np.float32)
    )

    overlay_array = np.clip(
        overlay_array,
        0,
        255
    ).astype(np.uint8)

    overlay = Image.fromarray(overlay_array)

    return overlay, heatmap_array

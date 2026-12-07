
import tensorflow as tf
from tensorflow.keras import layers, models


def build_mobilenet_model(num_classes, image_size=(224, 224)):
    """Build a transfer-learning model using MobileNetV2."""

    base_model = tf.keras.applications.MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*image_size, 3),
    )

    # Freeze pretrained layers initially
    base_model.trainable = False

    inputs = layers.Input(shape=(*image_size, 3))

    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        num_classes,
        activation="softmax",
    )(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="mobilenetv2_tomato",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model

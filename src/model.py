
import tensorflow as tf
from tensorflow.keras import layers, models


def build_baseline_cnn(num_classes, image_size=(224, 224)):
    """Build a basic CNN for tomato leaf classification."""

    model = models.Sequential([
        layers.Input(shape=(*image_size, 3)),

        # Normalize image pixel values
        layers.Rescaling(1.0 / 255),

        # First convolution block
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Second convolution block
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Third convolution block
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.MaxPooling2D((2, 2)),

        # Classification layers
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation="softmax"),
    ], name="baseline_cnn")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


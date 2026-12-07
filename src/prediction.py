
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image


IMAGE_SIZE = (224, 224)

CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def load_trained_model(model_path):
    """Load the trained Keras model."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    return tf.keras.models.load_model(model_path)


def preprocess_image(image):
    """Convert an image into the model's expected input format."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL image.")

    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    return np.expand_dims(image_array, axis=0)


def predict_image(model, image):
    """Predict the tomato leaf category and return its score."""
    processed_image = preprocess_image(image)

    predictions = model.predict(
        processed_image,
        verbose=0
    )

    if predictions.shape != (1, len(CLASS_NAMES)):
        raise ValueError(
            "Unexpected model output shape."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Model produced invalid prediction values."
        )

    predicted_index = int(np.argmax(predictions[0]))

    confidence = float(
        predictions[0][predicted_index]
    )

    predicted_class = CLASS_NAMES[predicted_index]

    return predicted_class, confidence



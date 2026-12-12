
import numpy as np
import pytest
from PIL import Image

from src.prediction import (
    CLASS_NAMES,
    IMAGE_SIZE,
    preprocess_image,
    predict_image,
)


def test_class_names():
    """Check that the model supports exactly 10 categories."""
    assert len(CLASS_NAMES) == 10
    assert len(set(CLASS_NAMES)) == 10


def test_preprocess_image_shape():
    """Check that an image is resized to the expected input shape."""
    image = Image.new("RGB", (400, 300), color="green")

    processed = preprocess_image(image)

    assert processed.shape == (1, 224, 224, 3)


def test_preprocess_image_dtype():
    """Check that the processed image uses float32."""
    image = Image.new("RGB", (300, 300), color="green")

    processed = preprocess_image(image)

    assert processed.dtype == np.float32


def test_preprocess_image_rgb():
    """Check that grayscale images are converted to RGB."""
    image = Image.new("L", (200, 200), color=120)

    processed = preprocess_image(image)

    assert processed.shape == (1, 224, 224, 3)


def test_preprocess_image_pixel_range():
    """Check that pixel values remain in the 0-255 range."""
    image = Image.new("RGB", (100, 100), color=(100, 150, 200))

    processed = preprocess_image(image)

    assert processed.min() >= 0
    assert processed.max() <= 255


def test_preprocess_rejects_invalid_input():
    """Check that non-image input raises a TypeError."""
    with pytest.raises(TypeError):
        preprocess_image("not an image")


def test_prediction_returns_valid_category():
    """Check prediction output using a controlled test model."""

    class FakeModel:
        def predict(self, image, verbose=0):
            return np.array([
                [0.01, 0.02, 0.03, 0.04, 0.05,
                 0.06, 0.07, 0.08, 0.09, 0.55]
            ])

    image = Image.new("RGB", (224, 224), color="green")

    predicted_class, confidence = predict_image(
        FakeModel(),
        image
    )

    assert predicted_class in CLASS_NAMES
    assert predicted_class == "Tomato___healthy"
    assert 0 <= confidence <= 1

def test_prediction_rejects_wrong_output_shape():
    """Fault injection: reject model output with an invalid shape."""

    class FaultyModel:
        def predict(self, image, verbose=0):
            return np.array([[0.5, 0.5]])

    image = Image.new("RGB", (224, 224), color="green")

    with pytest.raises(ValueError):
        predict_image(FaultyModel(), image)


def test_prediction_rejects_non_finite_output():
    """Fault injection: reject model output containing NaN."""

    class FaultyModel:
        def predict(self, image, verbose=0):
            output = np.zeros((1, 10), dtype=np.float32)
            output[0, 0] = np.nan
            return output

    image = Image.new("RGB", (224, 224), color="green")

    with pytest.raises(ValueError):
        predict_image(FaultyModel(), image)

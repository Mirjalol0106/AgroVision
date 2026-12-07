
import tensorflow as tf
from pathlib import Path

# Dataset configuration
DATASET_DIR = Path("data/tomato_dataset")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42


def load_datasets():
    """Load training, validation, and testing images."""

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_DIR}"
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        seed=RANDOM_SEED,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "val",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names

    # Check that all datasets use the same class order
    if class_names != val_ds.class_names:
        raise ValueError("Training and validation classes do not match.")

    if class_names != test_ds.class_names:
        raise ValueError("Training and testing classes do not match.")

    # Improve loading efficiency without caching the entire dataset
    autotune = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    print("\nDataset loading completed!")
    print(f"Number of classes: {len(class_names)}")
    print(f"Classes: {class_names}")

    return train_ds, val_ds, test_ds, class_names

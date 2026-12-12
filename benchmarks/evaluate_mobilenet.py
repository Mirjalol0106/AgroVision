
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# Add project root to Python import path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.prediction import (
    CLASS_NAMES,
    IMAGE_SIZE,
    load_trained_model,
)


# Project paths
TEST_DIR = PROJECT_DIR / "data" / "tomato_dataset" / "test"
MODEL_PATH = (
    PROJECT_DIR
    / "models"
    / "mobilenet"
    / "mobilenetv2_best.keras"
)

RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

BATCH_SIZE = 32


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DIR}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("Loading test dataset...")

    test_dataset = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print("\nLoading MobileNetV2 model...")

    model = load_trained_model(MODEL_PATH)

    true_labels = []
    predicted_labels = []

    print("\nEvaluating model...")

    for batch_number, (images, labels) in enumerate(test_dataset, start=1):

        predictions = model.predict(images, verbose=0)

        true_labels.extend(labels.numpy().tolist())

        predicted_labels.extend(
            np.argmax(predictions, axis=1).tolist()
        )

        print(f"Processed batch {batch_number}")

    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    # Calculate overall accuracy
    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    # Calculate classification metrics
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    print("\n========== MOBILENETV2 TEST RESULTS ==========")
    print(f"Total test images: {len(true_labels)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(
        f"Macro Precision: "
        f"{report['macro avg']['precision']:.4f}"
    )
    print(
        f"Macro Recall: "
        f"{report['macro avg']['recall']:.4f}"
    )
    print(
        f"Macro F1-score: "
        f"{report['macro avg']['f1-score']:.4f}"
    )
    print(
        f"Weighted F1-score: "
        f"{report['weighted avg']['f1-score']:.4f}"
    )

    print("\nPer-class classification report:")

    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=list(range(len(CLASS_NAMES))),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    # Save overall metrics
    metrics = {
        "model": "MobileNetV2",
        "test_images": int(len(true_labels)),
        "accuracy": float(accuracy),
        "macro_precision": float(
            report["macro avg"]["precision"]
        ),
        "macro_recall": float(
            report["macro avg"]["recall"]
        ),
        "macro_f1_score": float(
            report["macro avg"]["f1-score"]
        ),
        "weighted_f1_score": float(
            report["weighted avg"]["f1-score"]
        ),
    }

    metrics_path = RESULTS_DIR / "mobilenet_metrics.json"

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    # Save per-class classification report
    report_path = (
        RESULTS_DIR / "mobilenet_classification_report.csv"
    )

    report_dataframe = pd.DataFrame(report).transpose()
    report_dataframe.to_csv(report_path)

    # Generate confusion matrix
    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(CLASS_NAMES))),
    )

    display_names = [
        name.replace("Tomato___", "").replace("_", " ")
        for name in CLASS_NAMES
    ]

    figure, axis = plt.subplots(figsize=(14, 12))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=display_names,
    )

    display.plot(
        ax=axis,
        xticks_rotation=90,
        cmap="Greens",
        colorbar=False,
    )

    axis.set_title(
        "MobileNetV2 - Test Dataset Confusion Matrix"
    )
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")

    figure.tight_layout()

    confusion_path = (
        FIGURES_DIR / "mobilenetv2_test_confusion_matrix.png"
    )

    figure.savefig(
        confusion_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    print("\n==============================================")
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print("==============================================")
    print(f"Metrics: {metrics_path}")
    print(f"Classification report: {report_path}")
    print(f"Confusion matrix: {confusion_path}")


if __name__ == "__main__":
    main()

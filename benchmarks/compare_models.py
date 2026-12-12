
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MODELS = [
    RESULTS_DIR / "baseline_metrics.json",
    RESULTS_DIR / "mobilenet_metrics.json",
]


def main():
    rows = []

    for path in MODELS:
        if not path.exists():
            raise FileNotFoundError(f"Missing evaluation results: {path}")

        with open(path, "r") as file:
            metrics = json.load(file)

        rows.append({
            "Model": metrics["model"],
            "Test_images": metrics["test_images"],
            "Accuracy": metrics["accuracy"],
            "Precision_macro": metrics["macro_precision"],
            "Recall_macro": metrics["macro_recall"],
            "F1_macro": metrics["macro_f1_score"],
            "F1_weighted": metrics["weighted_f1_score"],
        })

    dataframe = pd.DataFrame(rows)

    csv_path = RESULTS_DIR / "verified_model_comparison.csv"
    dataframe.to_csv(csv_path, index=False)

    # Create comparison chart
    metric_columns = [
        "Accuracy",
        "Precision_macro",
        "Recall_macro",
        "F1_macro",
        "F1_weighted",
    ]

    display_names = [
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "Weighted F1",
    ]

    x = range(len(metric_columns))
    width = 0.35

    figure, axis = plt.subplots(figsize=(12, 7))

    for index, (_, row) in enumerate(dataframe.iterrows()):
        values = [row[column] * 100 for column in metric_columns]

        positions = [
            value + (index - 0.5) * width
            for value in x
        ]

        bars = axis.bar(
            positions,
            values,
            width,
            label=row["Model"],
        )

        axis.bar_label(
            bars,
            fmt="%.2f%%",
            padding=3,
            fontsize=8,
        )

    axis.set_title("Baseline CNN vs MobileNetV2 - Test Performance")
    axis.set_ylabel("Score (%)")
    axis.set_xticks(list(x))
    axis.set_xticklabels(display_names)
    axis.set_ylim(0, 108)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)

    figure.tight_layout()

    graph_path = FIGURES_DIR / "verified_model_comparison.png"
    figure.savefig(graph_path, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print("\nVERIFIED MODEL COMPARISON")
    print(dataframe.to_string(index=False))

    print("\nFiles generated:")
    print(csv_path)
    print(graph_path)


if __name__ == "__main__":
    main()

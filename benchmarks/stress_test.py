import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import csv
import time
from datetime import datetime
from pathlib import Path

import psutil
from PIL import Image

from src.prediction import load_trained_model, predict_image

MODEL_PATH = Path("models/mobilenet/mobilenetv2_best.keras")
OUTPUT_PATH = Path("results/stress_test_detailed.csv")

TEST_LEVELS = [10, 25, 50, 100]
REPEATS = 3
WARMUP_RUNS = 5


def main():
    print("Loading AgroVision model...")
    model = load_trained_model(MODEL_PATH)

    image = Image.new("RGB", (224, 224), color=(100, 150, 100))
    process = psutil.Process()

    print(f"\nRunning {WARMUP_RUNS} warm-up predictions...")
    for _ in range(WARMUP_RUNS):
        predict_image(model, image)

    print("Warm-up completed.")

    rows = []

    for level in TEST_LEVELS:
        for repeat in range(1, REPEATS + 1):
            print(f"\nWorkload: {level} predictions | Repeat: {repeat}/{REPEATS}")

            successful = 0
            errors = 0
            memory_before = process.memory_info().rss / (1024 ** 2)

            for prediction_number in range(1, level + 1):
                start = time.perf_counter()
                success = True

                try:
                    predict_image(model, image)
                    successful += 1
                except Exception as error:
                    success = False
                    errors += 1
                    print(f"Prediction error: {error}")

                latency_ms = (time.perf_counter() - start) * 1000
                memory_after = process.memory_info().rss / (1024 ** 2)

                rows.append([
                    datetime.now().isoformat(timespec="seconds"),
                    level,
                    repeat,
                    prediction_number,
                    success,
                    round(latency_ms, 3),
                    round(memory_after, 2),
                ])

            print(f"Successful: {successful}/{level}")
            print(f"Errors: {errors}")
            print(f"Memory change: {memory_after - memory_before:.2f} MB")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "timestamp",
            "requested_predictions",
            "repeat",
            "prediction_number",
            "success",
            "latency_ms",
            "memory_after_mb",
        ])
        writer.writerows(rows)

    print("\n===== STRESS TEST COMPLETED =====")
    print(f"Total prediction attempts: {len(rows)}")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

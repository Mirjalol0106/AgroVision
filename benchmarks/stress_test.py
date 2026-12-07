import csv
import time
from pathlib import Path

import psutil
from PIL import Image

from src.prediction import load_trained_model, predict_image

MODEL_PATH = Path("models/mobilenet/mobilenetv2_best.keras")
OUTPUT_PATH = Path("results/stress_test.csv")

TEST_LEVELS = [10, 25, 50, 100]


def main():
    print("Loading AgroVision model...")
    model = load_trained_model(MODEL_PATH)

    image = Image.new("RGB", (224, 224), color=(100, 150, 100))
    process = psutil.Process()

    rows = []

    print("\nStarting controlled stress test...")

    for level in TEST_LEVELS:
        print(f"\nTest level: {level} predictions")

        memory_before = process.memory_info().rss / (1024 ** 2)
        start = time.perf_counter()

        successful = 0
        errors = 0

        for _ in range(level):
            try:
                predict_image(model, image)
                successful += 1
            except Exception as error:
                errors += 1
                print(f"Prediction error: {error}")

        elapsed = time.perf_counter() - start
        memory_after = process.memory_info().rss / (1024 ** 2)

        average_latency = (elapsed / level) * 1000
        throughput = successful / elapsed if elapsed > 0 else 0

        rows.append([
            level,
            successful,
            errors,
            round(elapsed, 3),
            round(average_latency, 2),
            round(throughput, 2),
            round(memory_before, 2),
            round(memory_after, 2),
        ])

        print(f"Successful predictions: {successful}")
        print(f"Errors: {errors}")
        print(f"Total time: {elapsed:.2f} seconds")
        print(f"Average latency: {average_latency:.2f} ms")
        print(f"Throughput: {throughput:.2f} images/second")
        print(f"Memory change: {memory_after - memory_before:.2f} MB")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "requested_predictions",
            "successful_predictions",
            "errors",
            "total_time_seconds",
            "average_latency_ms",
            "throughput_images_per_second",
            "memory_before_mb",
            "memory_after_mb",
        ])
        writer.writerows(rows)

    print("\n===== STRESS TEST COMPLETED =====")
    print(f"Results saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

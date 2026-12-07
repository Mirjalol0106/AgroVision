import csv
import statistics
import time
from pathlib import Path

import psutil
import tensorflow as tf
from PIL import Image

from src.prediction import load_trained_model, predict_image


MODEL_PATH = Path("models/mobilenet/mobilenetv2_best.keras")
OUTPUT_PATH = Path("results/inference_benchmark.csv")

RUNS = 30
WARMUP_RUNS = 5


def main():
    print("Loading AgroVision model...")
    model = load_trained_model(MODEL_PATH)

    image = Image.new("RGB", (224, 224), color=(100, 150, 100))
    process = psutil.Process()

    print("Warming up model...")
    for _ in range(WARMUP_RUNS):
        predict_image(model, image)

    print(f"Running {RUNS} benchmark predictions...")

    latencies = []
    memory_before = process.memory_info().rss / (1024 ** 2)

    for i in range(RUNS):
        start = time.perf_counter()
        predict_image(model, image)
        end = time.perf_counter()

        latency = (end - start) * 1000
        latencies.append(latency)

        print(f"Run {i + 1}/{RUNS}: {latency:.2f} ms")

    memory_after = process.memory_info().rss / (1024 ** 2)

    average = statistics.mean(latencies)
    median = statistics.median(latencies)
    minimum = min(latencies)
    maximum = max(latencies)
    std_dev = statistics.stdev(latencies)
    throughput = 1000 / average

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["run", "latency_ms"])

        for i, latency in enumerate(latencies, start=1):
            writer.writerow([i, round(latency, 3)])

    print("\n===== AGROVISION BENCHMARK RESULTS =====")
    print(f"Runs: {RUNS}")
    print(f"Average latency: {average:.2f} ms")
    print(f"Median latency: {median:.2f} ms")
    print(f"Minimum latency: {minimum:.2f} ms")
    print(f"Maximum latency: {maximum:.2f} ms")
    print(f"Standard deviation: {std_dev:.2f} ms")
    print(f"Throughput: {throughput:.2f} images/second")
    print(f"Memory before: {memory_before:.2f} MB")
    print(f"Memory after: {memory_after:.2f} MB")
    print(f"Memory change: {memory_after - memory_before:.2f} MB")
    print(f"\nCSV saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

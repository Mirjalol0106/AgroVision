
# AgroVision: AI-Based Tomato Leaf Disease Detection

## 1. Project Overview

AgroVision is an educational research prototype that uses deep learning to classify tomato leaf images into healthy and diseased categories.

The project investigates whether transfer learning can improve image classification performance compared with a basic Convolutional Neural Network (CNN).

Users can upload a tomato leaf image through a web application and receive a predicted category and model score.

**Project scope:** Tomato leaf classification using 10 categories.

## 2. Research Objectives

- Prepare and organize a tomato leaf image dataset.
- Develop a baseline CNN classification model.
- Develop a transfer learning model using MobileNetV2.
- Compare both models using standard classification metrics.
- Build a working image-upload application.
- Evaluate prediction speed, memory usage and basic workload performance.

## 3. Technologies Used

- Python 3.12
- TensorFlow / Keras
- MobileNetV2
- Streamlit
- NumPy
- Pillow
- Scikit-learn
- Matplotlib
- Pandas
- Pytest
- psutil

## 4. Dataset

The project uses the tomato subset of the PlantVillage dataset.

- Total images: 18,160
- Training images: 12,707
- Validation images: 2,725
- Test images: 2,728
- Number of classes: 10

The dataset contains images representing nine tomato disease categories and healthy tomato leaves.

The test set was kept separate from model training and validation.

## 5. Models

### Baseline CNN

A custom convolutional neural network developed as the baseline model.

### MobileNetV2

A transfer learning model initialized with ImageNet weights. Its pretrained feature extraction base was frozen during the training experiment.

Both models were trained and evaluated using the same dataset split.

## 6. Experimental Results

The following results were obtained on the held-out test set.

| Metric | Baseline CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 88.78% | 91.68% |
| Macro Precision | 85.88% | 89.57% |
| Macro Recall | 89.22% | 89.55% |
| Macro F1-score | 87.27% | 89.51% |

MobileNetV2 achieved higher accuracy, macro precision and macro F1-score. The baseline CNN achieved slightly higher macro recall.

### Evaluation Figures

The `results/figures/` directory contains:

- Baseline CNN confusion matrix
- MobileNetV2 confusion matrix
- Model comparison chart

## 7. Performance Benchmarking

Inference benchmarking was performed on a MacBook Air with an Apple M1 processor.

The model was warmed up before 30 sequential prediction measurements.

| Metric | Result |
|---|---:|
| Average latency | 46.16 ms |
| Median latency | 44.92 ms |
| Minimum latency | 44.00 ms |
| Maximum latency | 63.19 ms |
| Standard deviation | 3.68 ms |
| Throughput | 21.67 images/second |

A separate sequential workload test evaluated 10, 25, 50 and 100 predictions.

All 185 predictions completed without errors. After warm-up, average latency remained around 44 ms.

Raw measurements are stored in:

- `results/inference_benchmark.csv`
- `results/stress_test.csv`

These tests do not represent simultaneous users or establish a production breaking point.

## 8. Application

AgroVision provides a Streamlit web interface.

Main features:

- Upload JPG, JPEG and PNG images.
- Preview the uploaded image.
- Analyze the image using MobileNetV2.
- Display the predicted tomato leaf category.
- Display the model score.
- Show educational and diagnostic limitations.

## 9. Installation and Execution

### Requirements

Python 3.12 is recommended.

### Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AgroVision
```

Create a virtual environment:

```bash
python3.12 -m venv venv
```

Activate it on macOS or Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Ensure the trained model is located at:

```text
models/mobilenet/mobilenetv2_best.keras
```

Run the application:

```bash
streamlit run app.py
```

## 10. Automated Testing

The project includes automated tests for:

- Class definitions
- Image dimensions
- Image data type
- RGB conversion
- Pixel value range
- Invalid image input
- Prediction output

Run the tests:

```bash
python -m pytest -v
```

Current test result: **7 passed**.

## 11. Project Structure

```text
AgroVision/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│
├── models/
│   └── mobilenet/
│       └── mobilenetv2_best.keras
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── mobilenet_model.py
│   ├── prediction.py
│   ├── preprocessing.py
│   └── prepare_dataset.py
│
├── tests/
│   └── test_prediction.py
│
├── benchmarks/
│   ├── benchmark_inference.py
│   └── stress_test.py
│
└── results/
    ├── figures/
    ├── inference_benchmark.csv
    └── stress_test.csv
```

## 12. Limitations

- The model was trained using the PlantVillage dataset.
- Performance on real-world field images has not been independently validated.
- Predictions may be incorrect.
- The displayed model score is not a calibrated probability.
- The application is an educational research prototype, not a replacement for professional agricultural diagnosis.
- The current project focuses only on tomato leaves.

## 13. Future Improvements

- Evaluate performance using real-world tomato leaf images.
- Improve classification of visually similar disease categories.
- Expand the system to additional crops.
- Explore mobile application deployment.
- Conduct concurrent-user and larger-scale load testing.

## 14. Academic Project

**Project:** AgroVision: AI-Based Tomato Leaf Disease Detection

**Course:** Scientific Research and Communication

**Project type:** AI / Deep Learning Research Prototype


# AgroVision: AI-Based Tomato Leaf Disease Detection

## 1. Project Overview

AgroVision is an AI-assisted crop disease classification research prototype designed to explore how deep learning can support agricultural disease identification in Uzbekistan.

The original project concept considered crop disease classification across multiple crop types. For this implementation, the scope was narrowed to tomato leaf disease classification as a focused Minimum Viable Product (MVP). This allowed the development and evaluation of a complete classification workflow using a manageable dataset and measurable performance indicators.

The application uses deep learning to classify tomato leaf images into ten categories: nine disease categories and one healthy category.

Users can upload a leaf image through a Streamlit web application and receive a predicted category, model score, and related educational information.

## 2. Research Objectives

- Prepare and organize a tomato leaf image dataset.
- Develop a baseline Convolutional Neural Network (CNN).
- Develop a transfer learning model using MobileNetV2.
- Compare both models using standard classification metrics.
- Build a functional image classification application.
- Evaluate inference latency and workload performance.
- Test prediction reliability through automated tests and fault injection.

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

The dataset contains nine tomato disease categories and healthy tomato leaves.

The test set was kept separate from model training and validation.

The dataset itself is not included in this GitHub repository because of its size.

## 5. Models

### Baseline CNN

A custom Convolutional Neural Network developed as the baseline model.

### MobileNetV2

A transfer learning model initialized with ImageNet weights. Its pretrained feature extraction base was frozen during the training experiment.

Both models were evaluated using the same held-out test set.

## 6. Model Evaluation Results

The following results were obtained on the 2,728-image test set.

| Metric | Baseline CNN | MobileNetV2 |
|---|---:|---:|
| Accuracy | 88.78% | 91.68% |
| Macro Precision | 85.88% | 89.57% |
| Macro Recall | 89.22% | 89.55% |
| Macro F1-score | 87.27% | 89.51% |

MobileNetV2 achieved higher accuracy, macro precision, and macro F1-score. The baseline CNN achieved slightly higher macro recall.

MobileNetV2 improved accuracy by approximately 2.90 percentage points compared with the baseline CNN.

Evaluation reports, confusion matrices, and model comparison figures are available in `results/` and `results/figures/`.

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

### Repeated Workload Experiment

A separate experiment evaluated four sequential prediction workloads. Each workload was repeated three times after five warm-up predictions.

| Workload | Mean latency | SD | Success rate |
|---:|---:|---:|---:|
| 10 predictions | 44.777 ms | 0.919 ms | 100% |
| 25 predictions | 43.868 ms | 0.313 ms | 100% |
| 50 predictions | 43.995 ms | 0.316 ms | 100% |
| 100 predictions | 44.570 ms | 0.087 ms | 100% |

A total of 555 measured prediction attempts completed successfully, with zero errors.

No breaking point was observed within the tested sequential workloads. This experiment does not represent concurrent-user testing or establish production-scale capacity.

Raw measurements are stored in:

- `results/inference_benchmark.csv`
- `results/stress_test.csv`
- `results/stress_test_detailed.csv`

## 8. Fault-Injection Experiment and Automated Testing

Fault injection was used to evaluate the prediction module's handling of invalid model outputs.

Two failure conditions were introduced using controlled test models:

1. Incorrect prediction output shape.
2. Non-finite prediction values containing NaN.

Both conditions were correctly rejected by the prediction module.

The automated test suite currently contains nine tests covering:

- Classification category definitions.
- Image resizing and input dimensions.
- Image data type.
- RGB conversion.
- Pixel value range.
- Invalid image input.
- Valid prediction output.
- Rejection of incorrect model output shape.
- Rejection of non-finite model output.

Latest verified test result: **9 passed**.

Run the tests using:

```bash
python -m pytest -v
```

## 9. Application Features

AgroVision provides a Streamlit web interface with:

- JPG, JPEG, and PNG image upload.
- Uploaded image preview.
- Tomato leaf classification using MobileNetV2.
- Predicted category and model score.
- Healthy and diseased classification status.
- Educational disease information.
- Grad-CAM visualization to help inspect image regions influencing a prediction.
- Session-based prediction history.

Grad-CAM is an explanatory visualization and should not be interpreted as proof of disease location or a clinical diagnosis.

## 10. Installation and Execution

### Requirements

Python 3.12 is recommended.

### Clone the repository

```bash
git clone https://github.com/Mirjalol0106/AgroVision.git
cd AgroVision
```

### Create a virtual environment

```bash
python3.12 -m venv venv
```

### Activate the environment on macOS or Linux

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

The trained MobileNetV2 model must be available at:

```text
models/mobilenet/mobilenetv2_best.keras
```

Run the application:

```bash
streamlit run app.py
```

Run automated tests:

```bash
python -m pytest -v
```

The PlantVillage dataset is required for reproducing model training and evaluation. It is not required to run the application with the supplied trained model.

## 11. Project Structure

```text
AgroVision/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   └── agrovision_background.png
│
├── static/
│   └── agrovision_background.png
│
├── benchmarks/
│   ├── benchmark_inference.py
│   ├── compare_models.py
│   ├── evaluate_baseline.py
│   ├── evaluate_mobilenet.py
│   └── stress_test.py
│
├── models/
│   ├── baseline_cnn_best.keras
│   └── mobilenet/
│       └── mobilenetv2_best.keras
│
├── src/
│   ├── __init__.py
│   ├── disease_info.py
│   ├── gradcam.py
│   ├── mobilenet_model.py
│   ├── model.py
│   ├── prediction.py
│   ├── prepare_dataset.py
│   └── preprocessing.py
│
├── tests/
│   └── test_prediction.py
│
└── results/
    ├── baseline_classification_report.csv
    ├── baseline_metrics.json
    ├── mobilenet_classification_report.csv
    ├── mobilenet_metrics.json
    ├── inference_benchmark.csv
    ├── stress_test.csv
    ├── stress_test_detailed.csv
    ├── verified_model_comparison.csv
    └── figures/
        ├── baseline_cnn_confusion_matrix.png
        ├── baseline_test_confusion_matrix.png
        ├── gradcam_test_overlay.png
        ├── mobilenetv2_confusion_matrix.png
        ├── mobilenetv2_test_confusion_matrix.png
        ├── model_comparison.png
        └── verified_model_comparison.png
```

## 12. Limitations

- The models were trained using the PlantVillage dataset.
- Performance on independent real-world field images has not been established.
- Predictions may be incorrect.
- The displayed model score is not a calibrated probability.
- The application is an educational research prototype, not a replacement for professional agricultural diagnosis.
- The current implementation focuses only on tomato leaves.
- The workload experiment evaluated sequential predictions, not concurrent users.

## 13. Future Work

- Evaluate performance using independent real-world tomato leaf images.
- Improve classification of visually similar disease categories.
- Expand the system to additional crops.
- Explore mobile application deployment.
- Conduct concurrent-user and larger-scale load testing.

## 14. Academic Project

**Project:** AgroVision: AI-Based Crop Disease Classification for Agricultural Support in Uzbekistan

**Implementation:** AI-Based Tomato Leaf Disease Detection MVP

**Course:** Scientific Research and Communication

**Project type:** AI / Deep Learning Research Prototype

**GitHub:** https://github.com/Mirjalol0106/AgroVision


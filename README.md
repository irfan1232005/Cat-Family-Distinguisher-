# Seven-Class Felid Image Classification

A Computer Vision and Machine Learning project for classifying seven felid species using traditional machine learning, a custom Convolutional Neural Network (CNN), and MobileNetV2 transfer learning.

## Overview

This project explores automated classification of seven felid species:

- Cheetah
- Cougar
- Jaguar
- Leopard
- Lion
- Snow Leopard
- Tiger

The project compares handcrafted feature-based machine learning algorithms with deep learning approaches. It includes dataset exploration, image preprocessing, feature extraction, model training, transfer learning, fine-tuning, and performance evaluation.

The final fine-tuned MobileNetV2 model achieved **91.71% test accuracy** and **91.77% macro F1-score**.

## Dataset

**Source:** [Big-cat-data — Hugging Face](https://huggingface.co/datasets/Wajinimi/Big-cat-data)

The locally prepared dataset contains 6,510 images across seven classes.

| Species      |    Images |
| ------------ | --------: |
| Cheetah      |       805 |
| Cougar       |     1,001 |
| Jaguar       |       934 |
| Leopard      |       938 |
| Lion         |       942 |
| Snow Leopard |       946 |
| Tiger        |       944 |
| **Total**    | **6,510** |

### Dataset Split

The dataset was divided using stratified sampling to preserve class proportions.

| Subset     | Percentage |    Images |
| ---------- | ---------: | --------: |
| Training   |        70% |     4,557 |
| Validation |        15% |       976 |
| Testing    |        15% |       977 |
| **Total**  |   **100%** | **6,510** |

- Random state: `42`
- Training set: model learning.
- Validation set: model selection, hyperparameter tuning, and early stopping.
- Test set: final independent evaluation.

The validation set is separate from k-fold cross-validation. Any cross-validation used during hyperparameter tuning is a separate procedure.

## Project Workflow

1. Dataset exploration and class distribution analysis.
2. Image format inspection and preprocessing.
3. Stratified dataset splitting.
4. Handcrafted feature extraction.
5. Traditional machine learning experiments.
6. CNN development from scratch.
7. MobileNetV2 transfer learning.
8. Fine-tuning and model selection.
9. Final test-set evaluation.
10. Saving the trained model for inference.

## Image Preprocessing

The preprocessing pipeline includes:

- Conversion of unsupported image formats into JPEG.
- Resizing images to `128 × 128`.
- RGB conversion.
- Training, validation, and test dataset preparation.
- Data augmentation during CNN training.

Original images and processed images are maintained separately.

## Traditional Machine Learning

Three handcrafted feature extraction techniques were combined:

| Feature                               | Number of Features |
| ------------------------------------- | -----------------: |
| RGB Color Histogram                   |                 24 |
| Histogram of Oriented Gradients (HOG) |              8,100 |
| Local Binary Patterns (LBP)           |                 10 |
| **Total**                             |          **8,134** |

The extracted features were used to train:

- Support Vector Machine (SVM)
- Random Forest
- K-Nearest Neighbors (KNN)
- Decision Tree

## Deep Learning

### CNN From Scratch

A custom CNN was developed using:

- Convolutional layers with 32, 64, and 128 filters.
- Batch normalization.
- Max pooling.
- Global average pooling.
- Dense layer with 128 neurons.
- Dropout.
- Seven-class softmax output.

Data augmentation included random horizontal flipping, rotation, and zoom.

### MobileNetV2 Transfer Learning

MobileNetV2 pretrained on ImageNet was used as the backbone.

The training process consisted of:

1. Freezing the pretrained backbone and training the classification head.
2. Fine-tuning the last 30 backbone layers.
3. Keeping batch normalization layers frozen.
4. Using a lower learning rate during fine-tuning.
5. Applying early stopping and model checkpointing.

## Experimental Results

### Validation Performance

| Model                  | Validation Accuracy | Macro F1 |
| ---------------------- | ------------------: | -------: |
| RBF SVM (Baseline)     |              39.86% |   0.3984 |
| Tuned RBF SVM          |              39.55% |   0.3961 |
| Linear SVM             |              32.58% |   0.3253 |
| Random Forest          |              38.22% |   0.3825 |
| KNN                    |              22.23% |   0.1932 |
| Tuned Decision Tree    |              24.90% |   0.2482 |
| CNN From Scratch       |              51.64% |   0.5003 |
| Fine-tuned MobileNetV2 |              91.60% |   0.9157 |

### Final Test Performance

\<details> \<summary>\<strong>Fine-tuned MobileNetV2 test results\</strong>\</summary>

| Metric         |      Score |
| -------------- | ---------: |
| Accuracy       | **91.71%** |
| Macro F1-score | **91.77%** |

#### Class-wise Results

| Species      | Precision | Recall | F1-score |
| ------------ | --------: | -----: | -------: |
| Cheetah      |      0.95 |   0.95 |     0.95 |
| Cougar       |      0.95 |   0.93 |     0.94 |
| Jaguar       |      0.90 |   0.89 |     0.89 |
| Leopard      |      0.79 |   0.81 |     0.80 |
| Lion         |      0.97 |   0.96 |     0.96 |
| Snow Leopard |      0.90 |   0.92 |     0.91 |
| Tiger        |      0.97 |   0.97 |     0.97 |

\</details>

Leopard was the most challenging class, with an F1-score of 0.80.

## Model Artifacts

The final trained model and class mapping are saved as:

```text
models/
├── final_mobilenetv2.keras
└── class_names.json
```

The saved model can be loaded for inference without retraining.

## Repository Structure

```text
Felid-Classification/
│
├── dataset/
│   ├── raw/
│   ├── processed/
│   └── splits/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── notebooks/
│   ├── 01_Dataset_Exploration.ipynb
│   └── 02_MobileNetV2_Transfer_Learning.ipynb
│
├── features/
├── models/
│   ├── final_mobilenetv2.keras
│   └── class_names.json
│
├── reports/
│   └── project_report.md
│
├── requirements.txt
├── .gitignore
└── README.md
```

*This structure describes the intended organization; adjust it to match the files actually present in the repository.*

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd Felid-Classification
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Register the Jupyter kernel if needed:

```bash
python -m ipykernel install --user \
  --name felid-ml \
  --display-name "Python (Felid ML)"
```

Launch Jupyter:

```bash
jupyter notebook
```

## Reproducibility

For reproducible experiments:

- Use the same dataset version.
- Preserve the original class labels.
- Use the same stratified split and random state (`42`).
- Maintain the same image preprocessing configuration.
- Use the documented model architecture and training settings.

The dataset can be obtained from the Hugging Face source linked above. It is not included in this repository.

## Limitations

- Performance may vary on images from different sources.
- Visually similar species can be difficult to distinguish.
- Leopard classification remains a challenging area.
- The five additional external predictions are illustrative, not a statistically representative evaluation.
- Independent external dataset evaluation is still needed.

## Future Work

- Grad-CAM-based model explainability.
- Analysis of confusion between visually similar species.
- Robustness testing under different lighting and backgrounds.
- Comparison with additional pretrained architectures.
- Evaluation using independently collected images.

## Technologies

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- OpenCV
- Matplotlib
- Seaborn
- Jupyter Notebook

## References

1. Wajinimi. [Big-cat-data — Hugging Face Datasets](https://huggingface.co/datasets/Wajinimi/Big-cat-data).
2. Sandler et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
3. Dalal and Triggs (2005). *Histograms of Oriented Gradients for Human Detection*.
4. Ojala et al. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*.

---

**Author:** Md. Irfanur Rahman
**Project:** Seven-Class Felid Image Classification
**Focus:** Machine Learning | Computer Vision | Deep Learning


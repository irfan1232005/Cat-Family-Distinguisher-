# Felid Classification

A computer vision and machine learning project focused on classifying seven visually similar members of the Felidae family.

## Project Overview

The goal is to develop a machine learning system that can distinguish between different wild cat species using image classification techniques.

## Dataset

The dataset contains approximately 6,500 images across seven classes:

| Species | Images |
|---|---:|
| Tiger | 944 |
| Snow Leopard | 945 |
| Cougar | 1,001 |
| Cheetah | 805 |
| Jaguar | 932 |
| Leopard | 938 |
| Lion | 942 |

The original dataset is stored locally and is not included in this repository. Refer to the dataset source and its license before downloading or redistributing it.

## Project Structure

```text
Felid-Classification/
├── dataset/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── notebooks/
│   └── 01_Dataset_Exploration.ipynb
├── src/
├── models/
├── results/
│   ├── image_dimensions.csv
│   └── invalid_images.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Current Progress

- [x] Dataset collection and organization
- [x] Class distribution analysis
- [x] Sample image visualization
- [x] RGB and grayscale image exploration
- [x] Pixel intensity analysis
- [x] Image dimension analysis
- [x] Image format analysis
- [x] Corrupted image inspection
- [x] Image preprocessing
- [ ] Feature extraction
- [ ] Traditional machine learning models
- [ ] CNN implementation
- [ ] Transfer learning
- [ ] Model evaluation

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Pillow
- OpenCV
- Scikit-learn
- Jupyter Notebook

## Setup

Clone the repository:

```bash
git clone git@github.com:irfan1232005/Cat-Family-Distinguisher-.git
cd Cat-Family-Distinguisher-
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

## Learning Objectives

This project explores image processing, computer vision, traditional machine learning, deep learning, and fine-grained animal species classification.

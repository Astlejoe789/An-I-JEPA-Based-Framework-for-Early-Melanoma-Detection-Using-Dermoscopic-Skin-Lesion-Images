# An I-JEPA-Based Framework for Early Melanoma Detection Using Dermoscopic Skin Lesion Images

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/Astlejoe789/An-I-JEPA-Based-Framework-for-Early-Melanoma-Detection-Using-Dermoscopic-Skin-Lesion-Images/blob/main/notebooks/03_ijepa_melanoma_classification.ipynb)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-92.93%25-success)](results/ijepa_test_metrics.json)
[![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.9804-blue)](results/ijepa_roc_curve.png)
[![Dataset](https://img.shields.io/badge/Dataset-24%2C462%20Images-orange)](manifests/)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-yellow)](#project-overview)

## Project Overview

Melanoma is a serious form of skin cancer that makes accurate
identification of malignant skin lesions an important research problem.

This project investigates the application of **Image-based Joint-Embedding
Predictive Architecture (I-JEPA)**, a self-supervised visual representation
learning framework, for binary classification of dermoscopic skin lesion
images.

The proposed framework leverages a pretrained I-JEPA Vision Transformer
(ViT-H/14) as a frozen feature extractor, combined with a logistic
regression classifier to distinguish benign and malignant skin lesions.

The framework achieved **92.93% test accuracy and a ROC-AUC of 0.9804**
on a held-out test dataset containing 2,999 images.

---

## Key Features

- Self-supervised visual representation learning using I-JEPA.
- Pretrained Vision Transformer (ViT-H/14) encoder.
- Frozen feature extraction approach.
- 1,280-dimensional image feature representations.
- Binary benign and malignant image classification.
- SHA-256-based dataset auditing.
- Separate training, validation and testing datasets.
- Validation-based classification threshold selection.
- Comprehensive classification performance evaluation.

---

## Problem Statement

Conventional deep learning approaches for medical image
classification often require substantial labeled training data,
computational resources and task-specific model training.

This project explores whether pretrained self-supervised
visual representations can support melanoma classification
using a comparatively lightweight downstream machine learning classifier.

## Proposed Solution

The proposed approach uses a pretrained I-JEPA encoder to
extract meaningful visual features from dermoscopic images.

Instead of training a large Vision Transformer entirely from
scratch, the encoder remains frozen, and a logistic regression
classifier is trained using the extracted feature representations.

---

## System Architecture

```mermaid
flowchart TD
    A[Dermoscopy Image Datasets] --> B[Dataset Auditing]
    B --> C[Image Hashing and Dataset Cleaning]
    C --> D[Train Validation Test Split]
    D --> E[Image Preprocessing]
    E --> F[Frozen I-JEPA ViT-H/14 Encoder]
    F --> G[1280-Dimensional Feature Extraction]
    G --> H[Logistic Regression Classifier]
    H --> I[Validation-Based Threshold Selection]
    I --> J[Benign Classification]
    I --> K[Malignant Classification]
    J --> L[Performance Evaluation]
    K --> L
```

## Research Methodology

### 1. Dataset Auditing and Preparation

- Combine the dermoscopic image datasets.
- Inspect dataset structure and image labels.
- Generate SHA-256 image hashes.
- Identify duplicate image records.
- Prepare dataset manifests for subsequent experiments.

### 2. Dataset Splitting

Prepare separate training, validation and testing datasets
for classifier training, threshold selection and final evaluation.

### 3. Image Preprocessing

Apply image preprocessing techniques compatible with
the pretrained I-JEPA Vision Transformer.

### 4. I-JEPA Feature Extraction

- Architecture: Vision Transformer Huge (ViT-H/14)
- Patch size: 14
- Feature dimensionality: 1,280
- Encoder strategy: Frozen pretrained encoder

### 5. Classification

Train a logistic regression classifier using the
extracted visual feature representations.

The classification threshold is selected using the
validation dataset.

### 6. Model Evaluation

Evaluate the framework on the held-out test dataset using
accuracy, balanced accuracy, precision, sensitivity,
specificity, F1-score, ROC-AUC and average precision.

---

## Dataset Information

The initial dataset inventory contained 24,484 dermoscopic
image records. The final dataset contains 24,462 images
distributed across training, validation and testing subsets.

| Dataset Split | Number of Images | Percentage |
|---------------|-----------------:|-----------:|
| Training | 17,170 | 70.19% |
| Validation | 4,293 | 17.55% |
| Testing | 2,999 | 12.26% |
| **Total** | **24,462** | **100%** |

### Classification Classes

- Benign
- Malignant

### Dataset Availability

The original dermoscopic image datasets are not distributed
with this repository.

Selected dataset manifests are provided for documenting
the experimental splits. These contain dataset identifiers,
class labels, split information and SHA-256 hashes.

The original datasets must be obtained from their authorized
sources, subject to their respective licenses.

---

## Experimental Results

The following results were obtained on the held-out test
dataset of 2,999 dermoscopic images.

| Evaluation Metric | Performance |
|-------------------|------------:|
| Test Accuracy | **92.93%** |
| Balanced Accuracy | 92.93% |
| Malignant Precision | 94.60% |
| Malignant Sensitivity (Recall) | 91.07% |
| Benign Specificity | 94.80% |
| Malignant F1-Score | 92.80% |
| ROC-AUC | **0.9804** |
| Average Precision | 0.9809 |
| Validation-Selected Threshold | 0.5353 |

### Confusion Matrix

![I-JEPA Confusion Matrix](results/ijepa_confusion_matrix.png)

### Receiver Operating Characteristic (ROC) Curve

![I-JEPA ROC Curve](results/ijepa_roc_curve.png)

The complete numerical evaluation results are available in
[ijepa_test_metrics.json](results/ijepa_test_metrics.json).

---

## Technology Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Feature Extraction | I-JEPA ViT-H/14 |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Image Processing | Pillow |
| Development Environment | Google Colab |
| Version Control | Git, GitHub |

---

## Repository Structure

```text
.
├── notebooks/
│   ├── 01_dataset_audit_preparation.ipynb
│   ├── 02_dataset_preparation.ipynb
│   └── 03_ijepa_melanoma_classification.ipynb
│
├── manifests/
│   ├── train_manifest.csv
│   ├── val_manifest.csv
│   └── test_manifest.csv
│
├── results/
│   ├── ijepa_confusion_matrix.png
│   ├── ijepa_roc_curve.png
│   └── ijepa_test_metrics.json
│
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Getting Started

### 1. Clone this repository

```bash
git clone https://github.com/Astlejoe789/An-I-JEPA-Based-Framework-for-Early-Melanoma-Detection-Using-Dermoscopic-Skin-Lesion-Images.git

cd An-I-JEPA-Based-Framework-for-Early-Melanoma-Detection-Using-Dermoscopic-Skin-Lesion-Images
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Obtain the original I-JEPA source code

Clone the official I-JEPA repository separately.

```bash
git clone https://github.com/facebookresearch/ijepa.git ../ijepa
```

Add the I-JEPA repository directory to the Python search path.

For example, in Google Colab, if the repository is located
at `/content/ijepa`:

```python
import sys

sys.path.insert(0, "/content/ijepa")

from src.models.vision_transformer import vit_huge
```

Official I-JEPA repository:

https://github.com/facebookresearch/ijepa

### 4. Obtain the pretrained checkpoint

The original experiment uses the pretrained I-JEPA
ViT-H/14 checkpoint:

```text
IN1K-vit.h.14-300e.pth.tar
```

Obtain the checkpoint from the authorized I-JEPA source
and configure its location in the classification notebook.

Large model checkpoints are intentionally excluded from
this repository.

### 5. Prepare the datasets

Obtain the original dermoscopic image datasets and configure
their locations in the notebooks.

### 6. Run the notebooks

Execute the notebooks in the following order:

| Notebook | Purpose |
|----------|---------|
| 01_dataset_audit_preparation.ipynb | Dataset auditing and cleaning |
| 02_dataset_preparation.ipynb | Dataset preparation and splitting |
| 03_ijepa_melanoma_classification.ipynb | Feature extraction, classification and evaluation |

A GPU-enabled environment is recommended for I-JEPA
feature extraction.

---

## Reproducibility Notes

To reproduce the original experiment:

- Obtain the same source datasets.
- Use a compatible I-JEPA source revision and pretrained checkpoint.
- Configure the dataset and checkpoint paths.
- Regenerate the original training manifests containing image paths.
- Use the same dataset splitting and preprocessing procedures.
- Match the original software environment and dependency versions.
- Follow the notebooks in numerical order.

The public manifests are sanitized metadata files and are
not direct replacements for the original path-based training manifests.

Exact dependency versions and upstream source revision
should be recorded for fully reproducible execution.

---

## Research Contributions

- Investigates pretrained I-JEPA visual representations
  for dermoscopic image classification.
- Combines self-supervised feature extraction with
  a lightweight downstream classifier.
- Documents the dataset preparation and evaluation workflow.
- Provides experimental results and evaluation visualizations.

---

## Limitations

- The experiment is based on the selected dermoscopic
  image datasets.
- External clinical validation has not been established.
- Performance on unseen institutions, devices and
  populations requires further investigation.
- Image-level duplicate checking alone cannot establish
  patient-level independence.
- The model performs binary lesion classification;
  early-stage melanoma detection has not been separately
  clinically validated.

---

## Future Work

- External dataset validation.
- Patient-level evaluation.
- Comparison with additional self-supervised learning models.
- Explainable AI and feature visualization.
- Fine-tuning strategies for domain-specific representations.
- Model optimization for resource-constrained environments.

---

## Research References

### I-JEPA

Assran et al., *Self-Supervised Learning from Images with a
Joint-Embedding Predictive Architecture*, CVPR, 2023.

- [Research Paper](https://arxiv.org/abs/2301.08243)
- [Official Implementation](https://github.com/facebookresearch/ijepa)

---

## Author

**ASTLE JOE A S**

B.Tech - Artificial Intelligence and Machine Learning  
Saveetha Engineering College, Chennai, India

GitHub: [Astlejoe789](https://github.com/Astlejoe789)

---

## Disclaimer

This project is developed for academic research and
educational purposes only.

The proposed framework has not been clinically validated
and must not be used as a substitute for professional
medical diagnosis, screening or treatment decisions.

---

## License

This project's own source code is provided under the
[MIT License](LICENSE).

External datasets, pretrained weights and third-party
source code remain subject to their respective licenses.

---

If you find this research project useful, consider
giving the repository a star.

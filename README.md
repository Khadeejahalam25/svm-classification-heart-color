# SVM Classification: Heart Disease Prediction & Image Color Classification

A two-part machine learning project applying **Support Vector Machines (SVM)** to a structured tabular dataset and an image-based classification task, with hyperparameter tuning and full performance evaluation.

## Overview

This project explores how SVMs perform across two very different data types:

1. **Heart Disease Prediction** — a binary classification task using patient health metrics (age, sex, blood pressure, cholesterol) to predict the presence of heart disease.
2. **Image Color Classification** — a multi-class classification task that identifies the dominant color in an image using raw pixel data, across 8 color categories.

For each task, a baseline SVM model is trained, evaluated, and then improved through hyperparameter experimentation (kernel type, `C`, `gamma`).

## Dataset

- **Heart Disease dataset** (`data/heart_v2.csv`) — 270 records, 4 features (`age`, `sex`, `BP`, `cholesterol`) and a binary target (`heart disease`). Included in this repo.
- **Color Classification dataset** — RGB images across 8 categories (Orange, Violet, Red, Blue, Green, Black, Brown, White). Not included due to size; download it from [Kaggle](https://www.kaggle.com/datasets/ayanzadeh93/color-classification) and place it in `data/ColorClassification/`.

## Approach

**Task 1 — Heart Disease Prediction**
- Preprocessed features using `StandardScaler` for zero mean and unit variance
- Split data 80/20 into train/test sets
- Trained a baseline `SVC()` classifier
- Tuned hyperparameters (kernel, `C`, `gamma`) and compared performance

**Task 2 — Image Color Classification**
- Loaded and resized images, converted them into pixel-value feature vectors
- Normalized pixel values to a 0–1 range
- Trained a linear-kernel SVM classifier
- Evaluated with a full classification report across all 8 color classes

## Results

| Task | Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|---|
| Heart Disease (baseline) | SVC (default) | 64.8% | 55.6% | 47.6% | 51.3% |
| Heart Disease (tuned) | SVC (`kernel='rbf'`, `C=5`, `gamma=0.01`) | 68.5% | 62.5% | 47.6% | 54.1% |
| Color Classification | SVC (`kernel='linear'`) | 74.1% | — | — | 0.75 (weighted avg) |

Tuning the RBF kernel's `C` and `gamma` improved heart disease classification accuracy by ~4 points over the default configuration. The color classifier performed reasonably well given the small sample size (107 training images across 8 classes), though categories with fewer examples (e.g. Black, Brown) showed lower precision/recall than better-represented ones.

**Baseline vs Tuned Model Performance**

![Model Comparison](assets/model_comparison.png)

**Confusion Matrix (Tuned Model)**

![Confusion Matrix](assets/confusion_matrix.png)

**Feature Correlation with Target**

![Feature Correlation](assets/feature_correlation.png)

The correlation chart shows `sex` and `age` have the strongest positive relationship with heart disease presence in this dataset, which lines up with known clinical risk factors.

## Tech Stack

- **Python 3**
- **scikit-learn** — SVM implementation, preprocessing, evaluation metrics
- **pandas / numpy** — data handling
- **OpenCV** — image loading and resizing
- **matplotlib** — visualization

## Project Structure

```
├── data/
│   └── heart_v2.csv           # Heart disease dataset
├── docs/
│   └── assignment_brief.pdf   # Original task specification
├── notebooks/
│   └── svm_classification.ipynb
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repo and install dependencies:
   ```bash
   git clone <your-repo-url>
   cd svm-classification-heart-color
   pip install -r requirements.txt
   ```
2. For Task 2, download the [color classification dataset](https://www.kaggle.com/datasets/ayanzadeh93/color-classification) and place it in `data/ColorClassification/`.
3. Open and run the notebook:
   ```bash
   jupyter notebook notebooks/svm_classification.ipynb
   ```

## Key Learnings

- How feature scaling affects SVM decision boundaries and performance
- The effect of kernel choice (`linear` vs `rbf`) and hyperparameters (`C`, `gamma`) on the bias-variance tradeoff
- Applying the same algorithm across structured tabular data and raw image data, and how feature representation changes the modeling approach

## Future Improvements

- Cross-validation and grid search for more robust hyperparameter tuning
- Feature engineering on the heart disease dataset (e.g. adding more clinical features)
- Using HOG or CNN-based feature extraction instead of raw pixels for the image classification task

# Day 2 – Logistic Regression: Predicting Breast Cancer Diagnosis

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

Part of a daily **AI Research & Evaluation Portfolio** series documenting a structured
journey from AI fundamentals into Machine Learning and AI Evaluation.

---

## 📋 Project Overview

This project implements **Logistic Regression**, the foundational algorithm for binary
classification, to predict whether a breast tumor is **malignant** or **benign** based
on 30 numeric features extracted from digitized images of a cell nucleus.

The project uses the classic **Breast Cancer Wisconsin (Diagnostic)** dataset (built
into scikit-learn) and follows a complete, professional machine learning workflow:
data loading → preprocessing → training → evaluation → visualization → error analysis.

---

## 🎯 Learning Objectives

- Understand the mathematical foundation of Logistic Regression (the sigmoid function).
- Learn why classification requires different preprocessing and evaluation than regression.
- Train and evaluate a binary classifier using scikit-learn.
- Interpret a confusion matrix, ROC curve, and feature importance chart.
- Connect classification evaluation techniques to real-world **AI Evaluation** work.

---

## 🧠 Concepts Covered

- Binary classification
- The sigmoid (logistic) function
- Log loss / binary cross-entropy
- Feature scaling (StandardScaler)
- Train/test splitting with stratification
- Confusion matrix (TP, TN, FP, FN)
- Precision, Recall, F1-score
- ROC curve and AUC score
- Feature importance via model coefficients

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.10 | Core programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| scikit-learn | Model training and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization (heatmaps) |
| Jupyter Notebook | Interactive documentation and analysis |

---

## 📁 Folder Structure

```
day2-logistic-regression/
│
├── implementation.py          # Fully commented Python script
├── implementation.ipynb       # Textbook-style Jupyter Notebook
├── README.md                  # This file
├── notes.md                   # Study notes for revision/interview prep
├── journal.md                 # Personal learning journal
├── references.md              # Documentation and course references
├── requirements.txt           # Python dependencies
├── research_note.md           # Academic-style research writeup
├── linkedin_posts.md          # LinkedIn post drafts
├── interview_questions.md     # 20 interview Q&A pairs
├── predictions.csv            # Model predictions on the test set
└── images/
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

---

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | 98.25% |
| Precision | 98.61% |
| Recall | 98.61% |
| F1 Score | 98.61% |
| ROC-AUC | 99.54% |

The model correctly classified **112 out of 114** test samples, demonstrating that
Logistic Regression — despite being a simple linear model — performs extremely well
on this well-structured, clinically-derived dataset.

---

## 🖼️ Screenshots

**Confusion Matrix**
`images/confusion_matrix.png`

**ROC Curve**
`images/roc_curve.png`

**Feature Importance**
`images/feature_importance.png`

---

## 🔑 Key Takeaways

- Logistic Regression converts a linear equation into a probability using the sigmoid function.
- Feature scaling is essential for gradient-based optimization to converge well.
- A single accuracy score can hide important weaknesses — precision, recall, and
  ROC-AUC provide a fuller picture, especially on imbalanced datasets.
- The confusion matrix is the most important diagnostic tool for understanding
  *how* a classifier fails, not just *how often*.

---

## 🪞 Reflection

Building this project reinforced how much of machine learning evaluation is about
asking the right question of the data, not just running `.fit()` and `.predict()`.
The jump from Linear Regression (Day 1) to Logistic Regression required rethinking
both the model's output (probability vs. raw number) and the evaluation approach
(classification metrics vs. regression error metrics).

---

## 🚀 Future Improvements

- Experiment with different classification thresholds instead of the default 0.5.
- Add cross-validation to get a more robust performance estimate.
- Compare Logistic Regression against other classifiers (Decision Tree, Random Forest, SVM).
- Perform feature selection to see if a smaller feature subset maintains performance.
- Add SHAP values for more rigorous feature importance / explainability analysis.

---

## 📌 Series Navigation

- **Day 1:** Linear Regression
- **Day 2:** Logistic Regression *(this project)*
- **Day 3:** Classification Metrics *(next)*

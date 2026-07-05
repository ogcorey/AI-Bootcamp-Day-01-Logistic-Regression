"""
==============================================================================
DAY 2 - LOGISTIC REGRESSION
AI Bootcamp Portfolio Project
==============================================================================

PROJECT: Predicting Breast Cancer Diagnosis using Logistic Regression

GOAL:
Build a binary classification model that predicts whether a tumor is
malignant (cancerous) or benign (non-cancerous) based on measurements
taken from digitized images of a breast mass.

WHY THIS PROJECT:
Logistic Regression is the foundational algorithm for binary classification
problems in machine learning. Understanding it deeply is essential because:
1. It introduces the concept of probability-based predictions
2. It is the mathematical basis for more complex models (neural networks
   use a similar "sigmoid" activation in their output layers)
3. It is heavily used in real-world AI Evaluation tasks such as spam
   detection, fraud detection, and content moderation (safe/unsafe)

DATASET:
We use the Breast Cancer Wisconsin (Diagnostic) dataset, which comes
built into scikit-learn. This keeps the project fully reproducible
without requiring external downloads.
==============================================================================
"""

# SECTION 1: IMPORTING LIBRARIES


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)

# SECTION 2: SETUP - CREATE OUTPUT FOLDERS
os.makedirs("images", exist_ok=True)


# SECTION 3: LOADING THE DATASET
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df["target"] = data.target

print("=" * 70)
print("SECTION 3: DATASET OVERVIEW")
print("=" * 70)
print(f"Dataset shape: {df.shape}")
print(f"Features: {len(data.feature_names)}")
print(f"Classes: {list(data.target_names)}  (0 = malignant, 1 = benign)")
print(df["target"].value_counts())
print()

# SECTION 4: SPLITTING FEATURES AND TARGET
X = df.drop(columns=["target"])
y = df["target"]

# SECTION 5: TRAIN-TEST SPLIT


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("=" * 70)
print("SECTION 5: TRAIN-TEST SPLIT")
print("=" * 70)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples:  {X_test.shape[0]}")
print()

# SECTION 6: FEATURE SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SECTION 7: TRAINING THE LOGISTIC REGRESSION MODEL

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

print("=" * 70)
print("SECTION 7: MODEL TRAINING COMPLETE")
print("=" * 70)
print("Model learned coefficients for each of the 30 features.")
print()

# SECTION 8: MAKING PREDICTIONS

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]  # probability of class 1 (benign)

# SECTION 9: EVALUATION METRICS

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print("=" * 70)
print("SECTION 9: EVALUATION METRICS")
print("=" * 70)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")
print()
print("Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# SECTION 10: CONFUSION MATRIX VISUALIZATION

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names
)
plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig("images/confusion_matrix.png", dpi=150)
plt.close()

# SECTION 11: ROC CURVE VISUALIZATION

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
plt.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("images/roc_curve.png", dpi=150)
plt.close()

# SECTION 12: FEATURE IMPORTANCE VISUALIZATION

coefficients = pd.Series(model.coef_[0], index=X.columns)
top_features = coefficients.abs().sort_values(ascending=False).head(10)
top_features_signed = coefficients[top_features.index]

plt.figure(figsize=(8, 6))
colors = ["crimson" if v < 0 else "seagreen" for v in top_features_signed]
plt.barh(top_features_signed.index[::-1], top_features_signed.values[::-1], color=colors[::-1])
plt.xlabel("Coefficient Value (impact on predicting 'benign')")
plt.title("Top 10 Most Influential Features - Logistic Regression")
plt.tight_layout()
plt.savefig("images/feature_importance.png", dpi=150)
plt.close()

print("=" * 70)
print("SECTION 12: VISUALIZATIONS SAVED")
print("=" * 70)
print("Saved: images/confusion_matrix.png")
print("Saved: images/roc_curve.png")
print("Saved: images/feature_importance.png")
print()

# SECTION 13: SAVING PREDICTIONS TO CSV
results_df = X_test.copy()
results_df["true_label"] = y_test.values
results_df["predicted_label"] = y_pred
results_df["predicted_probability_benign"] = y_pred_proba
results_df["correct_prediction"] = results_df["true_label"] == results_df["predicted_label"]

results_df.to_csv("predictions.csv", index=False)

print("=" * 70)
print("SECTION 13: PREDICTIONS SAVED")
print("=" * 70)
print(f"Saved {len(results_df)} predictions to predictions.csv")
print(f"Correct predictions: {results_df['correct_prediction'].sum()} / {len(results_df)}")
print()

print("=" * 70)
print("PROJECT COMPLETE")
print("=" * 70)

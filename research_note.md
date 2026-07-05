# Research Note: Logistic Regression as a Foundational Binary Classifier

---

## Abstract

This note examines Logistic Regression, a foundational supervised learning algorithm
used for binary classification. We present its mathematical formulation via the
sigmoid function, describe its training objective (log loss minimization), and
demonstrate a practical implementation on the Breast Cancer Wisconsin (Diagnostic)
dataset. The resulting model achieved 98.25% accuracy and a 99.54% ROC-AUC score on
held-out test data. We further discuss how the evaluation methodology used for this
classical model directly parallels evaluation practices used in modern AI systems,
including content moderation classifiers and LLM output evaluation pipelines.

---

## Introduction

Binary classification — the task of assigning an input to one of two categories — is
among the most common problems in applied machine learning. Logistic Regression is
often the first algorithm introduced for this task due to its interpretability,
computational efficiency, and strong theoretical grounding in statistics. Despite
being decades old, it remains widely used both as a standalone model in low-latency
production systems and as a conceptual building block for understanding more complex
models, including the output layers of neural networks.

---

## Main Concepts

### 1. The Sigmoid Function

Logistic Regression transforms a linear combination of input features into a bounded
probability using the sigmoid function:

$$ \sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = w^Tx + b $$

This transformation ensures the model's output can be interpreted as `P(y=1|x)`,
a proper probability between 0 and 1.

### 2. Training Objective

The model parameters (weights `w` and bias `b`) are learned by minimizing the
**log loss** (binary cross-entropy) function via gradient-based optimization. Unlike
Mean Squared Error, log loss produces a convex optimization landscape for this model,
which guarantees convergence to a global minimum under standard gradient descent.

### 3. Decision Boundary and Threshold Selection

Classification decisions are made by comparing the predicted probability to a
threshold (commonly 0.5). This threshold is not fixed by the algorithm — it can be
tuned based on the relative cost of false positives versus false negatives, a
decision that is domain-specific rather than purely mathematical.

---

## Practical Implementation

We applied Logistic Regression to the Breast Cancer Wisconsin (Diagnostic) dataset
(569 samples, 30 numeric features per sample). After an 80/20 stratified train-test
split and standardization of features (zero mean, unit variance), a Logistic
Regression classifier was trained using scikit-learn.

**Results on the held-out test set (n=114):**

| Metric | Value |
|---|---|
| Accuracy | 0.9825 |
| Precision | 0.9861 |
| Recall | 0.9861 |
| F1 Score | 0.9861 |
| ROC-AUC | 0.9954 |

These results indicate strong class separability in the underlying feature space,
consistent with prior literature on this dataset.

---

## AI Evaluation Connection

The evaluation methodology demonstrated here — computing precision, recall, F1, and
ROC-AUC rather than relying solely on accuracy — is directly transferable to modern
AI Evaluation contexts:

- **Content moderation and safety classifiers** are frequently implemented as
  logistic-regression-style binary classifiers or use a sigmoid output layer,
  making the same probability-threshold reasoning directly applicable.
- **RLHF reward models** often produce scalar preference scores that are evaluated
  using classification-style metrics when framed as pairwise comparison tasks.
- **Data annotation quality assurance** frequently reduces to binary judgments
  (acceptable/unacceptable output), where precision-recall trade-offs determine
  how aggressively a QA process should flag borderline cases for human review.
- **Error analysis via confusion matrices** generalizes directly to auditing
  disagreement patterns between human annotators or between a model and a
  gold-standard label set.

---

## Conclusion

Logistic Regression remains a highly relevant algorithm not only for its practical
utility in binary classification tasks but also as a pedagogical anchor for
understanding probability-based model outputs and rigorous classification evaluation.
The evaluation discipline required to properly assess a Logistic Regression model —
looking beyond a single aggregate metric — is foundational preparation for the more
complex evaluation challenges present in modern AI and LLM systems.

---

## References

See `references.md` for the complete citation list, including Google Machine
Learning Crash Course, scikit-learn documentation, and the original dataset source.

# Study Notes: Logistic Regression

*Comprehensive revision notes — suitable for interview preparation.*

---

## 1. Definition

**Logistic Regression** is a supervised machine learning algorithm used for
**classification** tasks (predicting a category), most commonly **binary
classification** (two possible outcomes). Despite its name, it is not a regression
algorithm in the traditional sense — it estimates the **probability** that a given
input belongs to a particular class.

---

## 2. Why Logistic Regression Exists

Linear Regression outputs unbounded continuous values (-∞ to +∞), which makes no
sense when the target is a category like "spam" or "not spam." Logistic Regression
solves this by:

1. Computing a linear combination of inputs (just like Linear Regression): `z = w·x + b`
2. Passing `z` through the **sigmoid function** to squash it into the range (0, 1)
3. Interpreting the output as `P(y=1 | x)` — the probability of the positive class

This makes it the natural next step after Linear Regression and the conceptual
bridge to more complex models, including neural network output layers.

---

## 3. Mathematical Intuition

### The Sigmoid Function

$$ \sigma(z) = \frac{1}{1 + e^{-z}} $$

Properties:
- As `z → +∞`, `σ(z) → 1`
- As `z → -∞`, `σ(z) → 0`
- At `z = 0`, `σ(z) = 0.5`
- The output is always between 0 and 1, making it interpretable as a probability.

### The Full Model

$$ \hat{y} = \sigma(w_1x_1 + w_2x_2 + ... + w_nx_n + b) $$

### The Cost Function: Log Loss / Binary Cross-Entropy

$$ J(w) = -\frac{1}{m}\sum_{i=1}^{m}\Big[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\Big] $$

**Why not Mean Squared Error?** MSE with a sigmoid produces a non-convex cost surface,
making gradient descent prone to getting stuck in local minima. Log Loss is convex
for Logistic Regression, guaranteeing gradient descent converges to the global minimum.

### Decision Boundary

The line (or hyperplane in higher dimensions) where `P(y=1|x) = 0.5`, i.e. where `z = 0`.
Points on one side are classified as class 1, the other side as class 0.

---

## 4. Practical Example (From This Project)

- **Input:** 30 numeric features from a breast tumor scan (radius, texture, smoothness, etc.)
- **Output:** Probability the tumor is benign
- **Threshold:** If probability ≥ 0.5 → classify as benign, else malignant
- **Result:** 98.25% accuracy, 99.54% ROC-AUC on held-out test data

---

## 5. Key Formulas Cheat Sheet

| Concept | Formula |
|---|---|
| Sigmoid | `σ(z) = 1 / (1 + e^-z)` |
| Log Loss | `-1/m Σ [y·log(ŷ) + (1-y)·log(1-ŷ)]` |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` |
| Precision | `TP / (TP + FP)` |
| Recall (Sensitivity) | `TP / (TP + FN)` |
| F1 Score | `2 × (Precision × Recall) / (Precision + Recall)` |
| Specificity | `TN / (TN + FP)` |

---

## 6. Common Mistakes

1. **Forgetting to scale features** — Logistic Regression's gradient descent converges
   poorly (or gives misleading coefficients) on unscaled data.
2. **Using accuracy as the only metric** — especially dangerous on imbalanced datasets,
   where predicting the majority class always can yield deceptively high accuracy.
3. **Data leakage** — fitting the scaler (or any preprocessing step) on the full dataset
   instead of only the training set before splitting.
4. **Confusing Logistic Regression with Linear Regression** — thinking it predicts a
   continuous value rather than a class probability.
5. **Ignoring class imbalance** — not checking the class distribution before evaluating
   the model, which can hide poor performance on the minority class.
6. **Misinterpreting coefficients** — treating them as directly interpretable without
   accounting for the fact that they represent changes in **log-odds**, not raw probability.

---

## 7. Interview Notes

- **Q: Is Logistic Regression a classification or regression algorithm?**
  It's a classification algorithm. The name comes from its use of a linear regression
  equation internally, followed by a logistic (sigmoid) transformation.

- **Q: Can Logistic Regression be used for multi-class problems?**
  Yes, via extensions like **One-vs-Rest (OvR)** or **Softmax Regression** (Multinomial
  Logistic Regression).

- **Q: What assumptions does Logistic Regression make?**
  It assumes a linear relationship between the input features and the log-odds of the
  outcome, and that observations are independent of each other.

- **Q: How do you handle imbalanced classes in Logistic Regression?**
  Options include: class weighting (`class_weight='balanced'` in scikit-learn),
  resampling (oversampling minority / undersampling majority), or adjusting the
  decision threshold.

- **Q: What's the difference between precision and recall, and when do you prioritize one?**
  Precision matters more when false positives are costly (e.g., spam filters blocking
  real emails). Recall matters more when false negatives are costly (e.g., missing a
  cancer diagnosis).

---

## 8. Summary

Logistic Regression is the simplest and most interpretable binary classifier, built on
the sigmoid function and trained via log loss minimization. It's a critical stepping
stone toward understanding classification metrics, probability calibration, and — by
extension — the evaluation methodology used throughout modern AI/LLM systems.

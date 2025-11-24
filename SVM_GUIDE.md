# Support Vector Machines (SVM) - Theory & Implementation Guide

## Table of Contents
1. [SVM Fundamentals](#svm-fundamentals)
2. [Mathematical Background](#mathematical-background)
3. [Kernel Types](#kernel-types)
4. [Hyperparameter Tuning](#hyperparameter-tuning)
5. [Practical Implementation](#practical-implementation)

## SVM Fundamentals

### What is SVM?
Support Vector Machines are powerful supervised learning algorithms for classification and regression. They find the optimal hyperplane that maximizes the margin between classes while minimizing classification error.

### Key Concepts

#### 1. **Hyperplane**
- A (d-1)-dimensional separating surface in d-dimensional space
- In 2D: a line; In 3D: a plane; In nD: a hyperplane

#### 2. **Margin**
- Distance between hyperplane and nearest data points from each class
- SVM maximizes this margin for better generalization
- Support vectors: Points exactly on the margin

#### 3. **Support Vectors**
- Critical data points closest to decision boundary
- Determine final decision boundary
- Discarding them changes the model
- Computational efficiency depends on number of SVs

#### 4. **Slack Variables (ξ)**
- Allow soft margin (tolerate some misclassifications)
- Controlled by regularization parameter C
- Enable better generalization in real-world noisy data

## Mathematical Background

### Linear SVM Optimization Problem

**Primal Form:**
```
minimize: (1/2)||w||² + C∑ᵢξᵢ

subject to:
  yᵢ(wᵀxᵢ + b) ≥ 1 - ξᵢ  for all i
  ξᵢ ≥ 0
```

Where:
- **w**: Weight vector (defines hyperplane orientation)
- **b**: Bias term
- **C**: Regularization parameter
- **ξᵢ**: Slack variable for i-th sample
- **yᵢ**: Class label (-1 or 1)
- **xᵢ**: Feature vector

**Dual Form (Solved by SVM):**
```
maximize: ∑ᵢαᵢ - (1/2)∑ᵢ∑ⱼαᵢαⱼyᵢyⱼ(xᵢᵀxⱼ)

subject to:
  0 ≤ αᵢ ≤ C
  ∑ᵢαᵢyᵢ = 0
```

Where αᵢ are Lagrange multipliers (found through quadratic programming)

### Decision Function
```
f(x) = sign(∑ᵢαᵢyᵢ(xᵢᵀx) + b)
```

## Kernel Types

### 1. Linear Kernel
```
K(x, y) = xᵀy
```

**Characteristics:**
- Simplest kernel
- For linearly separable data
- Fast computation
- Interpretable decision boundaries

**When to use:**
- Small, simple datasets
- Linear relationships expected
- Need interpretability
- Limited computational resources

### 2. RBF (Radial Basis Function) Kernel
```
K(x, y) = exp(-γ||x - y||²)
```

**Characteristics:**
- Non-linear transformation
- Maps data to infinite-dimensional space
- Flexible, can fit complex patterns
- Controlled by gamma parameter

**When to use:**
- Non-linear relationships
- Complex decision boundaries needed
- Medium-sized datasets
- Computational power available

### 3. Polynomial Kernel
```
K(x, y) = (xᵀy + r)ᵈ
```

**Characteristics:**
- Maps to d-dimensional polynomial space
- Parameters: degree (d) and coefficient (r)
- Between linear and RBF in complexity

### 4. Sigmoid Kernel
```
K(x, y) = tanh(κxᵀy + θ)
```

**Characteristics:**
- Resembles neural network activation
- Not positive semi-definite (use cautiously)
- Similar to RBF but sometimes needs tuning

## Hyperparameter Tuning

### C Parameter (Regularization)

| Aspect | Small C | Large C |
|--------|---------|---------|
| **Margin** | Large | Small |
| **Tolerance** | High error tolerance | Low error tolerance |
| **Overfitting** | Low risk | High risk |
| **Underfitting** | High risk | Low risk |
| **Decision Boundary** | Smooth | Wiggly |
| **Support Vectors** | Many | Few |

**Recommended approach:**
```python
C_values = [0.01, 0.1, 1, 10, 100]
# Use GridSearchCV to find optimal C
```

### Gamma Parameter (RBF Kernel)

| Aspect | Small γ | Large γ |
|--------|---------|----------|
| **Reach** | Far-reaching | Localized |
| **Smoothness** | Smooth boundary | Wiggly boundary |
| **Training Error** | May increase | May decrease |
| **Generalization** | Better | Worse (overfitting) |
| **Influence** | Many points matter | Only nearby points |

**Interpretation:**
```
γ = 1 / (2σ²)
```
Where σ is the spread of the RBF.

### Tuning Strategy

```python
# Step 1: Coarse grid search
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01],
    'kernel': ['linear', 'rbf']
}

# Step 2: Fine grid search around best parameters
param_grid_fine = {
    'C': [0.05, 0.1, 0.15, 0.2],
    'gamma': [0.0005, 0.001, 0.002, 0.005]
}

# Step 3: Use cross-validation
GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy')
```

## Practical Implementation

### Step-by-Step Example

```python
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_val_score

# 1. DATA PREPARATION
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 2. BASELINE MODEL
svm_baseline = SVC(kernel='rbf', C=1.0, gamma='scale')
svm_baseline.fit(X_train_scaled, y_train)
print(f"Baseline Accuracy: {svm_baseline.score(X_test_scaled, y_test):.4f}")

# 3. HYPERPARAMETER TUNING
param_grid = {
    'C': [0.1, 1, 10],
    'gamma': ['scale', 'auto', 0.001]
}

grid_search = GridSearchCV(
    SVC(), param_grid, cv=5, scoring='accuracy', n_jobs=-1
)
grid_search.fit(X_train_scaled, y_train)

print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV Score: {grid_search.best_score_:.4f}")

# 4. EVALUATE ON TEST SET
best_svm = grid_search.best_estimator_
test_accuracy = best_svm.score(X_test_scaled, y_test)
print(f"Test Accuracy: {test_accuracy:.4f}")

# 5. CROSS-VALIDATION
cv_scores = cross_val_score(
    best_svm, X_train_scaled, y_train, cv=5
)
print(f"CV Scores: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
```

### Feature Importance from SVM

**Linear Kernel:**
```python
# Coefficients of linear hyperplane
coefficients = svm_linear.coef_[0]
feature_importance = np.abs(coefficients)
```

**RBF Kernel:**
```python
# For RBF, use permutation importance
from sklearn.inspection import permutation_importance

importance = permutation_importance(
    svm_rbf, X_test, y_test, n_repeats=10
)
```

### Handling Class Imbalance

```python
# Option 1: class_weight parameter
svm_balanced = SVC(kernel='rbf', C=1.0, class_weight='balanced')

# Option 2: SMOTE (Synthetic Minority Over-sampling)
from imblearn.over_sampling import SMOTE
smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
svm = SVC(kernel='rbf', C=1.0)
svm.fit(X_resampled, y_resampled)
```

## Performance Metrics

### For Binary Classification
- **Accuracy**: (TP + TN) / Total
- **Precision**: TP / (TP + FP) - "Of predicted positive, how many are correct?"
- **Recall**: TP / (TP + FN) - "Of actual positive, how many detected?"
- **F1-Score**: 2 × (Precision × Recall) / (Precision + Recall)
- **ROC-AUC**: Area under ROC curve

### Which Metric to Use?
```
Balanced data → Accuracy
Imbalanced data → F1-Score, ROC-AUC
Type I errors costly → Precision
Type II errors costly → Recall
```

## Common Issues & Solutions

### Issue 1: Poor Generalization (Overfitting)
**Symptoms**: High training accuracy, low test accuracy
**Solutions**:
- Decrease C parameter
- Increase gamma (for RBF)
- Use simpler kernel (linear instead of RBF)
- Collect more data

### Issue 2: Underfitting
**Symptoms**: Low training and test accuracy
**Solutions**:
- Increase C parameter
- Decrease gamma (for RBF)
- Use more complex kernel
- Feature engineering

### Issue 3: Slow Training
**Symptoms**: Long training time on large datasets
**Solutions**:
- Use linear kernel instead of RBF
- Reduce dataset size (sampling)
- Use SGDClassifier for large datasets
- Parallel processing (n_jobs=-1)

### Issue 4: Memory Issues
**Symptoms**: Out of memory with large datasets
**Solutions**:
- Use SGDClassifier (online learning)
- Reduce number of features
- Use data sampling
- Consider different algorithm

## Advantages & Disadvantages

### Advantages ✓
- Effective in high-dimensional spaces
- Memory efficient (only store support vectors)
- Versatile through different kernels
- Well-suited for binary classification
- Solid theoretical foundation

### Disadvantages ✗
- Slow on very large datasets (n > 100K)
- Requires careful feature scaling
- Difficult interpretation for RBF kernel
- Hard to predict probability (approximated)
- Sensitive to hyperparameter choices

## When to Use SVM

**Good choice for:**
- Binary classification problems
- High-dimensional data
- Small to medium-sized datasets
- Clear margin of separation
- Need for robustness

**Consider alternatives for:**
- Multi-class problems (though possible)
- Very large datasets (>1M samples)
- Need for probabilistic outputs
- Feature importance required
- Need for online learning

## References & Further Reading

1. **Books:**
   - "Support Vector Machines" by Cristianini & Shawe-Taylor
   - "The Elements of Statistical Learning" by Hastie, Tibshirani, Friedman

2. **Papers:**
   - Vapnik (1995) - Original SVM paper
   - Schölkopf & Smola (2002) - Learning with Kernels

3. **Online Resources:**
   - Scikit-learn SVM Documentation
   - Kernel Methods Overview
   - SVM Theory & Practice Tutorial

---

**Practice Tip**: Experiment with different kernels and hyperparameters on your dataset. SVM performance is highly dependent on proper tuning!

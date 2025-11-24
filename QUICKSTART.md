# Quick Reference Guide - SVM Implementation

## Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run Analysis
```bash
python svm_implementation.py
```

### 3. Expected Output
- Printed performance metrics
- 5 visualization PNG files
- Console output with model details

## Key Code Snippets

### Basic Linear SVM
```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train linear SVM
model = SVC(kernel='linear', C=1.0)
model.fit(X_train_scaled, y_train)

# Predict
predictions = model.predict(X_test_scaled)
accuracy = model.score(X_test_scaled, y_test)
```

### RBF Kernel SVM
```python
# Train RBF SVM
model = SVC(kernel='rbf', C=1.0, gamma='scale')
model.fit(X_train_scaled, y_train)
```

### Hyperparameter Tuning
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto'],
    'kernel': ['rbf']
}

grid = GridSearchCV(SVC(), param_grid, cv=5, scoring='accuracy')
grid.fit(X_train_scaled, y_train)

print("Best parameters:", grid.best_params_)
print("Best score:", grid.best_score_)
```

### Cross-Validation
```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
print(f"CV Scores: {scores.mean():.4f} +/- {scores.std():.4f}")
```

## Parameter Cheat Sheet

| Parameter | Purpose | Common Values |
|-----------|---------|---|
| kernel | Type of kernel | 'linear', 'rbf', 'poly', 'sigmoid' |
| C | Regularization strength | 0.1, 1, 10, 100 |
| gamma | RBF kernel coefficient | 'scale', 'auto', 0.001-0.1 |
| degree | Polynomial degree | 2, 3, 4 |
| random_state | Reproducibility | 42 |

## Expected Results

### Performance
- Linear SVM: 98.25% accuracy
- RBF SVM: 97.37% accuracy
- Both achieve excellent precision (95-100%)

### Generated Files
1. `decision_boundaries_2d.png` - Decision boundary visualization
2. `confusion_matrices.png` - Confusion matrices for both kernels
3. `roc_curves.png` - ROC curves comparison
4. `hyperparameter_tuning.png` - Tuning parameter effects
5. `cross_validation_scores.png` - CV performance metrics

## Troubleshooting

**Q: Model accuracy too low?**
A: Try RBF kernel, increase C parameter, check feature scaling

**Q: Training takes too long?**
A: Use linear kernel, reduce dataset size, or use SGDClassifier

**Q: Getting poor generalization?**
A: Decrease C parameter, use cross-validation, check for overfitting

## Best Practices

1. **Always scale features** before SVM
   ```python
   scaler = StandardScaler()
   X_scaled = scaler.fit_transform(X)
   ```

2. **Use stratified split** for imbalanced data
   ```python
   train_test_split(..., stratify=y)
   ```

3. **Use cross-validation** for robust evaluation
   ```python
   cross_val_score(model, X, y, cv=5)
   ```

4. **Tune hyperparameters** systematically
   ```python
   GridSearchCV(model, param_grid, cv=5)
   ```

5. **Check confusion matrix** not just accuracy
   ```python
   from sklearn.metrics import confusion_matrix
   ```

## File Descriptions

| File | Purpose |
|------|---------|
| `breast-cancer.csv` | Input dataset |
| `svm_implementation.py` | Main implementation script |
| `README.md` | Detailed project documentation |
| `SVM_GUIDE.md` | SVM theory and concepts |
| `RESULTS.md` | Detailed results analysis |
| `QUICKSTART.md` | This file |
| `requirements.txt` | Python dependencies |
| `*.png` | Visualization outputs |

## Performance Metrics Explained

| Metric | Formula | Interpretation |
|--------|---------|---|
| Accuracy | (TP+TN)/Total | Overall correctness |
| Precision | TP/(TP+FP) | Of predicted positive, how many correct? |
| Recall | TP/(TP+FN) | Of actual positive, how many caught? |
| F1-Score | 2×(P×R)/(P+R) | Balanced precision and recall |
| ROC-AUC | Area under curve | Performance across thresholds |

## Kernel Selection Guide

Choose **Linear** when:
- Data is linearly separable
- Need interpretability
- Want fast training
- Have computational constraints

Choose **RBF** when:
- Data is non-linearly separable
- Need more flexibility
- Have sufficient computational power
- Small to medium dataset size

## Next Steps

1. **Try different kernels** (poly, sigmoid)
2. **Experiment with more features**
3. **Test on different datasets**
4. **Implement ensemble methods**
5. **Deploy model to production**

## Resources

- Official Docs: https://scikit-learn.org/stable/modules/svm.html
- Theory: "Support Vector Machines" by Cristianini & Shawe-Taylor
- Practice: Kaggle SVM competitions

---
Last Updated: 2024

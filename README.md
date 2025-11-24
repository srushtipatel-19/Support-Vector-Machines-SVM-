# Support Vector Machines (SVM) for Binary Classification

## Overview
This project demonstrates a complete machine learning workflow using Support Vector Machines (SVMs) for binary classification on the Breast Cancer Wisconsin (Diagnostic) dataset. The implementation covers linear and non-linear (RBF) kernels, hyperparameter tuning, and comprehensive model evaluation.

## Dataset
- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Samples**: 569 instances
- **Features**: 30 numeric features
- **Target**: Binary classification (Benign: 357 samples, Malignant: 212 samples)
- **Features Include**: Radius, texture, perimeter, area, smoothness, compactness, concavity, etc.

## Project Objectives
1. ✅ Load and prepare dataset for binary classification
2. ✅ Train SVM with linear and RBF kernels
3. ✅ Visualize decision boundaries using 2D data
4. ✅ Tune hyperparameters (C and gamma) using GridSearchCV
5. ✅ Evaluate performance using cross-validation

## Project Structure
```
svm-cancer-classification/
├── breast-cancer.csv                 # Dataset
├── svm_implementation.py              # Main implementation script
├── README.md                          # This file
├── decision_boundaries_2d.png         # Decision boundary visualization
├── confusion_matrices.png             # Confusion matrices for both kernels
├── roc_curves.png                     # ROC curves comparison
├── hyperparameter_tuning.png          # Hyperparameter tuning results
├── cross_validation_scores.png        # CV performance metrics
└── requirements.txt                   # Python dependencies
```

## Implementation Details

### 1. Data Preparation
```python
# Load dataset
df = pd.read_csv('breast-cancer.csv')

# Separate features and target
X = df.drop(['id', 'diagnosis'], axis=1)
y = df['diagnosis'].map({'M': 1, 'B': 0})

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Feature scaling (essential for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Why Scaling?** SVMs are distance-based algorithms and perform better with normalized features.

### 2. SVM Models

#### Linear Kernel SVM
- **Kernel**: Linear hyperplane
- **Best Parameters**: C=0.1
- **Use Case**: Linearly separable data
- **Test Accuracy**: 98.25%

```python
svm_linear = SVC(kernel='linear', C=0.1, random_state=42)
svm_linear.fit(X_train_scaled, y_train)
```

#### RBF (Radial Basis Function) Kernel SVM
- **Kernel**: Non-linear transformation
- **Best Parameters**: C=1, gamma='scale'
- **Use Case**: Non-linearly separable data
- **Test Accuracy**: 97.37%

```python
svm_rbf = SVC(kernel='rbf', C=1, gamma='scale', random_state=42)
svm_rbf.fit(X_train_scaled, y_train)
```

### 3. Hyperparameter Tuning

**GridSearchCV Results:**

| Kernel | Parameter Grid | Best Params | CV Score |
|--------|---|---|---|
| Linear | C: [0.1, 1, 10, 100] | C=0.1 | 0.9692 |
| RBF | C: [0.1, 1, 10, 100]<br>gamma: ['scale', 'auto', 0.001, 0.01, 0.1] | C=1<br>gamma='scale' | 0.9758 |

**Hyperparameters Explained:**
- **C (Regularization)**: Controls trade-off between maximizing margin and minimizing training error
  - Small C: Larger margin, more tolerance to errors (underfitting risk)
  - Large C: Smaller margin, less tolerance (overfitting risk)
  
- **gamma (Kernel Coefficient)**: Defines influence of single training examples
  - Small gamma: Far-reaching influence (smoother decision boundary)
  - Large gamma: Localized influence (wiggly decision boundary)

### 4. Cross-Validation Results (5-Fold)

**Linear SVM (C=0.1):**
- Accuracy: 0.9692 ± 0.0162
- Precision: 0.9822 ± 0.0236
- Recall: 0.9353 ± 0.0390
- F1-Score: 0.9575 ± 0.0223

**RBF SVM (C=1, gamma='scale'):**
- Accuracy: 0.9758 ± 0.0128
- Precision: 0.9827 ± 0.0229
- Recall: 0.9529 ± 0.0353
- F1-Score: 0.9670 ± 0.0177

**Observation**: RBF kernel shows better cross-validation performance with lower variance.

### 5. Model Performance

**Test Set Results:**

| Metric | Linear SVM | RBF SVM |
|--------|---|---|
| Accuracy | 98.25% | 97.37% |
| Precision | 95%/100% | 96%/100% |
| Recall | 100%/90% | 100%/93% |
| ROC-AUC | 0.9979 | 0.9965 |

**Confusion Matrix (Linear SVM - Best):**
- True Negatives: 72 (correctly identified benign)
- True Positives: 38 (correctly identified malignant)
- False Positives: 0 (no false alarms)
- False Negatives: 4 (missed 4 malignant cases)

### 6. Decision Boundary Visualization

**Features Used**: Radius Mean vs Texture Mean (2D projection)

**Key Observations**:
1. **Linear Kernel**: Creates straight-line boundaries, simpler model
2. **RBF Kernel**: Creates curved boundaries, adapts to non-linear patterns
3. Both kernels separate classes effectively in 2D space
4. RBF kernel follows data contours more closely

## Visualizations Generated

### 1. Decision Boundaries (decision_boundaries_2d.png)
- Side-by-side comparison of linear vs RBF kernels
- Training and test samples plotted
- Decision boundary and margin visualization

### 2. Confusion Matrices (confusion_matrices.png)
- Shows True Positives, True Negatives, False Positives, False Negatives
- Linear SVM achieves perfect precision

### 3. ROC Curves (roc_curves.png)
- Plots True Positive Rate vs False Positive Rate
- Linear SVM: AUC = 0.9979
- RBF SVM: AUC = 0.9965

### 4. Hyperparameter Tuning (hyperparameter_tuning.png)
- Effect of C parameter on model performance
- RBF kernel C vs gamma heatmap

### 5. Cross-Validation Scores (cross_validation_scores.png)
- Comparison of accuracy, precision, recall, F1
- Performance stability across folds

## Installation & Setup

### Requirements
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
```

### Installation
```bash
pip install -r requirements.txt
```

## Usage

### Run the Complete Analysis
```bash
python svm_implementation.py
```

### Output
- Printed performance metrics and cross-validation results
- Generated visualizations:
  - decision_boundaries_2d.png
  - confusion_matrices.png
  - roc_curves.png
  - hyperparameter_tuning.png
  - cross_validation_scores.png

## Key Findings

### Performance Comparison
1. **Linear SVM** achieves highest accuracy (98.25%) with C=0.1
2. **RBF SVM** provides better generalization (CV score: 0.9758 vs 0.9692)
3. Both models achieve excellent performance (>96% accuracy)

### Insights
- Feature scaling is essential for SVM performance
- Smaller C value (0.1) for linear kernel prevents overfitting
- RBF kernel's non-linear nature captures complex patterns
- Low variance in CV scores indicates stable, robust models

### Recommendations
1. **For Production**: Use Linear SVM with C=0.1 (best accuracy)
2. **For Interpretability**: Linear kernel provides clearer decision boundaries
3. **For Complex Data**: RBF kernel with proper C and gamma tuning
4. **Class Imbalance**: Consider using class_weight='balanced' if needed

## SVM Theory

### Support Vectors
- Data points closest to decision boundary
- Determine the position and orientation of separating hyperplane
- Fewer support vectors → simpler, more generalizable model

### Kernel Trick
- Maps data to higher-dimensional space without explicit transformation
- Linear kernel: No transformation (fast)
- RBF kernel: Infinite-dimensional transformation (flexible)

### Optimization
SVMs solve convex optimization problem:
```
minimize: (1/2)||w||² + C∑ξᵢ
subject to: yᵢ(wᵀφ(xᵢ) + b) ≥ 1 - ξᵢ
```

Where:
- w: Weight vector
- C: Regularization parameter
- ξ: Slack variables (allow misclassification)
- φ: Kernel function

## Model Selection Guidelines

| Aspect | Linear | RBF |
|--------|--------|-----|
| Training Speed | Fast | Slow |
| Interpretability | High | Low |
| Flexibility | Low | High |
| Risk of Overfitting | Low | Medium |
| Best For | Simple patterns | Complex patterns |

## Troubleshooting

### Poor Performance
1. Check feature scaling is applied
2. Try different C values
3. For RBF, experiment with gamma values
4. Ensure sufficient training data

### Overfitting
1. Reduce C parameter
2. Increase gamma (for RBF)
3. Check for redundant features
4. Increase regularization

### Underfitting
1. Increase C parameter
2. Decrease gamma (for RBF)
3. Try RBF kernel instead of linear
4. Check feature engineering

## References

1. Vapnik, V. (1995). "The Nature of Statistical Learning Theory"
2. Platt, J. (1999). "Probabilistic Outputs for Support Vector Machines"
3. Scikit-learn Documentation: https://scikit-learn.org/stable/modules/svm.html
4. Breast Cancer Dataset: https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+(diagnostic)

## Author
Machine Learning Implementation | 2024

## License
MIT License - Feel free to use for educational and research purposes.

---

**Questions or Issues?** Please refer to the code comments or scikit-learn documentation for detailed explanations of each parameter and function.

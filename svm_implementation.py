"""
Support Vector Machines (SVM) for Binary Classification
========================================================
This script demonstrates:
1. Loading and preparing breast cancer dataset for binary classification
2. Training SVM with linear and RBF kernels
3. Visualizing decision boundaries using 2D data
4. Hyperparameter tuning (C and gamma)
5. Cross-validation evaluation

Dataset: Breast Cancer Wisconsin (Diagnostic)
- 569 samples with 30 features
- Binary classification: Benign (0) vs Malignant (1)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                            roc_auc_score, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
print("="*70)
print("1. LOADING AND PREPARING DATA")
print("="*70)

# Load dataset
df = pd.read_csv('breast-cancer.csv')
print(f"\nDataset shape: {df.shape}")
print(f"Features: {df.shape[1] - 2} (excluding ID and diagnosis)")
print(f"\nTarget distribution:\n{df['diagnosis'].value_counts()}")

# Prepare features and target
X = df.drop(['id', 'diagnosis'], axis=1)
y = df['diagnosis'].map({'M': 1, 'B': 0})

print(f"\nClass distribution:")
print(f"  Benign (0): {(y==0).sum()} samples")
print(f"  Malignant (1): {(y==1).sum()} samples")

# Split data: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Feature scaling (crucial for SVM)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures standardized (mean=0, std=1)")

# ============================================================================
# 2. TRAIN SVM WITH LINEAR AND RBF KERNELS
# ============================================================================
print("\n" + "="*70)
print("2. TRAINING SVM MODELS")
print("="*70)

# Linear Kernel SVM
print("\nLinear Kernel SVM (C=1.0):")
svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
svm_linear.fit(X_train_scaled, y_train)

y_pred_linear = svm_linear.predict(X_test_scaled)
acc_linear = accuracy_score(y_test, y_pred_linear)
print(f"  Accuracy: {acc_linear:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_linear, target_names=['Benign', 'Malignant']))

# RBF Kernel SVM
print("\nRBF Kernel SVM (C=1.0, gamma='scale'):")
svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
svm_rbf.fit(X_train_scaled, y_train)

y_pred_rbf = svm_rbf.predict(X_test_scaled)
acc_rbf = accuracy_score(y_test, y_pred_rbf)
print(f"  Accuracy: {acc_rbf:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred_rbf, target_names=['Benign', 'Malignant']))

# ============================================================================
# 3. HYPERPARAMETER TUNING WITH GRIDSEARCHCV
# ============================================================================
print("\n" + "="*70)
print("3. HYPERPARAMETER TUNING (GridSearchCV)")
print("="*70)

# Linear SVM tuning
print("\nLinear SVM - Parameter Grid:")
print("  C: [0.1, 1, 10, 100]")

param_grid_linear = {'C': [0.1, 1, 10, 100], 'kernel': ['linear']}
grid_linear = GridSearchCV(SVC(random_state=42), param_grid_linear, cv=5, 
                           scoring='accuracy', n_jobs=-1, verbose=0)
grid_linear.fit(X_train_scaled, y_train)

print(f"\n  Best Parameters: {grid_linear.best_params_}")
print(f"  Best CV Score: {grid_linear.best_score_:.4f}")

# RBF SVM tuning
print("\n\nRBF SVM - Parameter Grid:")
print("  C: [0.1, 1, 10, 100]")
print("  gamma: ['scale', 'auto', 0.001, 0.01, 0.1]")

param_grid_rbf = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'kernel': ['rbf']
}
grid_rbf = GridSearchCV(SVC(random_state=42), param_grid_rbf, cv=5,
                        scoring='accuracy', n_jobs=-1, verbose=0)
grid_rbf.fit(X_train_scaled, y_train)

print(f"\n  Best Parameters: {grid_rbf.best_params_}")
print(f"  Best CV Score: {grid_rbf.best_score_:.4f}")

# Evaluate tuned models on test set
y_pred_grid_linear = grid_linear.predict(X_test_scaled)
y_pred_grid_rbf = grid_rbf.predict(X_test_scaled)

acc_grid_linear = accuracy_score(y_test, y_pred_grid_linear)
acc_grid_rbf = accuracy_score(y_test, y_pred_grid_rbf)

print(f"\n\nTest Set Performance (Tuned Models):")
print(f"  Linear SVM: {acc_grid_linear:.4f}")
print(f"  RBF SVM: {acc_grid_rbf:.4f}")

# ============================================================================
# 4. CROSS-VALIDATION EVALUATION
# ============================================================================
print("\n" + "="*70)
print("4. CROSS-VALIDATION EVALUATION (5-Fold)")
print("="*70)

# Linear SVM cross-validation
cv_results_linear = cross_validate(
    SVC(kernel='linear', C=grid_linear.best_params_['C'], random_state=42),
    X_train_scaled, y_train, cv=5,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    return_train_score=False
)

print("\nLinear SVM CV Results:")
for metric in ['accuracy', 'precision', 'recall', 'f1']:
    scores = cv_results_linear[f'test_{metric}']
    print(f"  {metric.capitalize():10s}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# RBF SVM cross-validation
cv_results_rbf = cross_validate(
    SVC(kernel='rbf', C=grid_rbf.best_params_['C'], 
        gamma=grid_rbf.best_params_['gamma'], random_state=42),
    X_train_scaled, y_train, cv=5,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    return_train_score=False
)

print("\nRBF SVM CV Results:")
for metric in ['accuracy', 'precision', 'recall', 'f1']:
    scores = cv_results_rbf[f'test_{metric}']
    print(f"  {metric.capitalize():10s}: {scores.mean():.4f} (+/- {scores.std():.4f})")

# ============================================================================
# 5. VISUALIZE DECISION BOUNDARIES (2D)
# ============================================================================
print("\n" + "="*70)
print("5. VISUALIZING DECISION BOUNDARIES (2D)")
print("="*70)

# Use first two features for 2D visualization
X_2d_train = X_train_scaled[:, :2]
X_2d_test = X_test_scaled[:, :2]

# Train 2D models
svm_2d_linear = SVC(kernel='linear', C=grid_linear.best_params_['C'], random_state=42)
svm_2d_linear.fit(X_2d_train, y_train)

svm_2d_rbf = SVC(kernel='rbf', C=grid_rbf.best_params_['C'], 
                 gamma=grid_rbf.best_params_['gamma'], random_state=42)
svm_2d_rbf.fit(X_2d_train, y_train)

# Create mesh for decision boundary
h = 0.02
x_min, x_max = X_2d_train[:, 0].min() - 0.5, X_2d_train[:, 0].max() + 0.5
y_min, y_max = X_2d_train[:, 1].min() - 0.5, X_2d_train[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Get decision functions
Z_linear = svm_2d_linear.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z_linear = Z_linear.reshape(xx.shape)

Z_rbf = svm_2d_rbf.decision_function(np.c_[xx.ravel(), yy.ravel()])
Z_rbf = Z_rbf.reshape(xx.shape)

# Plot decision boundaries
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Linear kernel
ax1 = axes[0]
ax1.contourf(xx, yy, Z_linear, levels=20, cmap='RdBu', alpha=0.6)
ax1.contour(xx, yy, Z_linear, levels=[0], linewidths=2, colors='black')
ax1.scatter(X_2d_train[y_train == 0, 0], X_2d_train[y_train == 0, 1], 
           c='blue', marker='o', edgecolors='k', s=50, label='Benign (Train)', alpha=0.7)
ax1.scatter(X_2d_train[y_train == 1, 0], X_2d_train[y_train == 1, 1], 
           c='red', marker='^', edgecolors='k', s=50, label='Malignant (Train)', alpha=0.7)
ax1.scatter(X_2d_test[y_test == 0, 0], X_2d_test[y_test == 0, 1], 
           c='cyan', marker='s', edgecolors='k', s=70, label='Benign (Test)', alpha=0.9)
ax1.scatter(X_2d_test[y_test == 1, 0], X_2d_test[y_test == 1, 1], 
           c='orange', marker='D', edgecolors='k', s=70, label='Malignant (Test)', alpha=0.9)
ax1.set_xlabel('Radius Mean (scaled)', fontsize=11, fontweight='bold')
ax1.set_ylabel('Texture Mean (scaled)', fontsize=11, fontweight='bold')
ax1.set_title('Decision Boundary - Linear Kernel', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=9)
ax1.grid(True, alpha=0.3)

# RBF kernel
ax2 = axes[1]
ax2.contourf(xx, yy, Z_rbf, levels=20, cmap='RdBu', alpha=0.6)
ax2.contour(xx, yy, Z_rbf, levels=[0], linewidths=2, colors='black')
ax2.scatter(X_2d_train[y_train == 0, 0], X_2d_train[y_train == 0, 1], 
           c='blue', marker='o', edgecolors='k', s=50, label='Benign (Train)', alpha=0.7)
ax2.scatter(X_2d_train[y_train == 1, 0], X_2d_train[y_train == 1, 1], 
           c='red', marker='^', edgecolors='k', s=50, label='Malignant (Train)', alpha=0.7)
ax2.scatter(X_2d_test[y_test == 0, 0], X_2d_test[y_test == 0, 1], 
           c='cyan', marker='s', edgecolors='k', s=70, label='Benign (Test)', alpha=0.9)
ax2.scatter(X_2d_test[y_test == 1, 0], X_2d_test[y_test == 1, 1], 
           c='orange', marker='D', edgecolors='k', s=70, label='Malignant (Test)', alpha=0.9)
ax2.set_xlabel('Radius Mean (scaled)', fontsize=11, fontweight='bold')
ax2.set_ylabel('Texture Mean (scaled)', fontsize=11, fontweight='bold')
ax2.set_title('Decision Boundary - RBF Kernel', fontsize=12, fontweight='bold')
ax2.legend(loc='best', fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('decision_boundaries_2d.png', dpi=300, bbox_inches='tight')
print("Saved: decision_boundaries_2d.png")
plt.show()

# ============================================================================
# 6. ADDITIONAL VISUALIZATIONS
# ============================================================================
print("\nGenerating additional visualizations...")

# Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

cm_linear = confusion_matrix(y_test, y_pred_grid_linear)
sns.heatmap(cm_linear, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
axes[0].set_title(f'Confusion Matrix - Linear SVM\nAccuracy: {acc_grid_linear:.4f}', 
                 fontsize=12, fontweight='bold')
axes[0].set_ylabel('True Label', fontweight='bold')
axes[0].set_xlabel('Predicted Label', fontweight='bold')

cm_rbf = confusion_matrix(y_test, y_pred_grid_rbf)
sns.heatmap(cm_rbf, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
            xticklabels=['Benign', 'Malignant'], yticklabels=['Benign', 'Malignant'])
axes[1].set_title(f'Confusion Matrix - RBF SVM\nAccuracy: {acc_grid_rbf:.4f}', 
                 fontsize=12, fontweight='bold')
axes[1].set_ylabel('True Label', fontweight='bold')
axes[1].set_xlabel('Predicted Label', fontweight='bold')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrices.png")
plt.show()

# ROC Curves
y_pred_proba_linear = grid_linear.best_estimator_.decision_function(X_test_scaled)
y_pred_proba_rbf = grid_rbf.best_estimator_.decision_function(X_test_scaled)

fpr_linear, tpr_linear, _ = roc_curve(y_test, y_pred_proba_linear)
roc_auc_linear = auc(fpr_linear, tpr_linear)

fpr_rbf, tpr_rbf, _ = roc_curve(y_test, y_pred_proba_rbf)
roc_auc_rbf = auc(fpr_rbf, tpr_rbf)

fig, ax = plt.subplots(figsize=(10, 7))
ax.plot(fpr_linear, tpr_linear, color='blue', lw=2.5, 
       label=f'Linear SVM (AUC = {roc_auc_linear:.4f})')
ax.plot(fpr_rbf, tpr_rbf, color='red', lw=2.5, 
       label=f'RBF SVM (AUC = {roc_auc_rbf:.4f})')
ax.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('False Positive Rate', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=12, fontweight='bold')
ax.set_title('ROC Curves - SVM Classifiers', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
print("Saved: roc_curves.png")
plt.show()

print("\n" + "="*70)
print("SVM Classification Complete!")
print("="*70)

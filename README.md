
# =============================================================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# Author : venkatarathanampaladugu674
# Build a model to predict outcomes based on given data.
# Covers: Logistic Regression, Decision Trees, Random Forest,
#         Model Training/Testing, Confusion Matrix, ROC Curve
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_curve, auc,
    ConfusionMatrixDisplay
)
import os
import warnings
warnings.filterwarnings("ignore")

os.makedirs("outputs", exist_ok=True)

# =============================================================================
# STEP 1: LOAD & EXPLORE DATASET
# =============================================================================
print("=" * 60)
print("STEP 1: LOADING DATASET")
print("=" * 60)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0=malignant, 1=benign

print(f"\nDataset  : Breast Cancer Wisconsin")
print(f"Samples  : {X.shape[0]}")
print(f"Features : {X.shape[1]}")
print(f"Classes  : {list(data.target_names)}")
print(f"\nClass Distribution:\n{y.value_counts().rename({0:'Malignant', 1:'Benign'})}")
print(f"\nFirst 5 rows:\n{X.head()}")
print(f"\nBasic Stats:\n{X.describe().T[['mean','std','min','max']].round(2)}")

# =============================================================================
# STEP 2: PREPROCESSING — SPLIT & SCALE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: PREPROCESSING")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\nTrain size : {X_train.shape[0]} samples")
print(f"Test  size : {X_test.shape[0]} samples")
print("Features scaled with StandardScaler.")

# =============================================================================
# STEP 3: TRAIN MODELS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: TRAINING MODELS")
print("=" * 60)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

trained_models = {}
predictions    = {}
probabilities  = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    trained_models[name] = model
    predictions[name]    = y_pred
    probabilities[name]  = y_prob

    acc = accuracy_score(y_test, y_pred)
    print(f"\n[{name}]")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  Classification Report:\n")
    report = classification_report(y_test, y_pred, target_names=data.target_names)
    for line in report.splitlines():
        print("    " + line)

# =============================================================================
# STEP 4: CONFUSION MATRICES
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: CONFUSION MATRICES")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices", fontsize=16, fontweight="bold")
for ax, (name, y_pred) in zip(axes, predictions.items()):
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(confusion_matrix=cm,
                           display_labels=data.target_names).plot(
                           ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved → outputs/confusion_matrices.png")

# =============================================================================
# STEP 5: ROC CURVES
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: ROC CURVES")
print("=" * 60)

colors = ["#2196F3", "#4CAF50", "#FF5722"]
plt.figure(figsize=(9, 6))
for (name, y_prob), color in zip(probabilities.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc     = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=color, lw=2,
             label=f"{name}  (AUC = {roc_auc:.4f})")
    print(f"  {name:25s} → AUC = {roc_auc:.4f}")
plt.plot([0,1],[0,1],"k--",lw=1,label="Random Classifier")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate", fontsize=12)
plt.title("ROC Curves — All Models", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved → outputs/roc_curves.png")

# =============================================================================
# STEP 6: FEATURE IMPORTANCE (Random Forest)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: FEATURE IMPORTANCE")
print("=" * 60)

rf      = trained_models["Random Forest"]
top10   = pd.Series(rf.feature_importances_,
                    index=data.feature_names).sort_values().tail(10)

print("\nTop 10 Most Important Features:")
for feat, imp in top10.sort_values(ascending=False).items():
    print(f"  {feat:40s} {imp:.4f}  {'█' * int(imp * 200)}")

plt.figure(figsize=(9, 6))
top10.plot(kind="barh", color="#1565C0", edgecolor="white")
plt.xlabel("Importance Score", fontsize=11)
plt.title("Top 10 Feature Importances — Random Forest",
          fontsize=13, fontweight="bold")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved → outputs/feature_importance.png")

# =============================================================================
# STEP 7: MODEL COMPARISON SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: MODEL COMPARISON SUMMARY")
print("=" * 60)

rows = []
for name in models:
    fpr, tpr, _ = roc_curve(y_test, probabilities[name])
    rows.append({"Model": name,
                 "Accuracy": f"{accuracy_score(y_test, predictions[name]):.4f}",
                 "AUC":      f"{auc(fpr, tpr):.4f}"})

summary = pd.DataFrame(rows)
summary.index += 1
print(f"\n{summary.to_string()}")
print(f"\n✅ Best Model: {summary.iloc[0]['Model']}")

# =============================================================================
# STEP 8: PREDICT ON NEW SAMPLE
# =============================================================================
print("\n" + "=" * 60)
print("STEP 8: PREDICT ON A NEW SAMPLE")
print("=" * 60)

sample        = X_test.iloc[[0]]
sample_scaled = scaler.transform(sample)
true_label    = y_test.iloc[0]

print(f"\nTrue Label : {data.target_names[true_label]}")
print("\nPredictions per model:")
for name, model in trained_models.items():
    pred = model.predict(sample_scaled)[0]
    prob = model.predict_proba(sample_scaled)[0]
    print(f"  {name:25s} → {data.target_names[pred]}"
          f"  (Malignant: {prob[0]:.2%}, Benign: {prob[1]:.2%})")

print("\n" + "=" * 60)
print("ALL STEPS COMPLETE")
print("Outputs: outputs/confusion_matrices.png")
print("         outputs/roc_curves.png")
print("         outputs/feature_importance.png")
print("=" * 60)

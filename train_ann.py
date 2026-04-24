"""
train_ann.py
============
Tasks covered: 1 (Understand Dataset), 3 (Preprocessing),
               4 (Build ANN), 5 (Train), 6 (Evaluate), 8 (Save Model)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report)

# ─────────────────────────────────────────────
# TASK 1 — Understand the Dataset
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 1 — Dataset Overview")
print("=" * 60)

df = pd.read_excel("dataset.xlsx")

print("\n📋 First 5 rows:")
print(df.head())

print("\n📐 Shape:", df.shape)
print("   → 600 student records, 6 columns\n")

print("🏷️  Column names:", df.columns.tolist())

print("""
📖 Column descriptions:
   attendance   – % of classes attended (0–100)
   assignment   – assignment score (0–100)
   quiz         – quiz score (0–100)
   mid          – mid-term exam score (0–100)
   study_hours  – weekly study hours
   result       – 0 = Fail, 1 = Pass  ← TARGET variable

🔍 Problem type: CLASSIFICATION
   Reason: result is a discrete binary label (0 or 1),
   not a continuous numeric value, so we predict a class.

📊 Class distribution:
""")
print(df["result"].value_counts().rename({0: "Fail (0)", 1: "Pass (1)"}))

print("\n📊 Basic statistics:")
print(df.describe().round(2))

# ─────────────────────────────────────────────
# TASK 3 — Data Preprocessing
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 3 — Data Preprocessing")
print("=" * 60)

X = df.drop(columns=["result"])
y = df["result"]

print(f"\n✅ Features (X): {X.columns.tolist()}")
print(f"✅ Target  (y): result  |  unique values: {y.unique()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n📂 Train size: {X_train.shape[0]} rows")
print(f"📂 Test  size: {X_test.shape[0]} rows")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("""
⚖️  Why scaling matters in ANN:
   Neural networks use gradient descent to update weights.
   If features have very different ranges (e.g., study_hours 1–15
   vs attendance 0–100), the gradient updates become unbalanced —
   large-scale features dominate and the network trains slowly or
   diverges. StandardScaler brings every feature to mean=0, std=1
   so all neurons receive equally-scaled inputs.
""")

# ─────────────────────────────────────────────
# TASK 4 — Build ANN
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 4 — Build ANN Model")
print("=" * 60)

print("""
🧠 ANN Concepts:
   • Neurons      – Basic units that compute a weighted sum of
                    inputs and pass it through an activation function.
   • Activation   – Non-linear function (e.g., ReLU) that lets the
     functions      network learn complex patterns. Without it the
                    network is just a linear model.
   • Hidden layers– Intermediate layers between input and output.
                    They extract progressively abstract features.
                    More layers = more complex decision boundaries.

Architecture chosen:
   Input  layer  → 5 neurons (one per feature)
   Hidden layer1 → 64 neurons, ReLU activation
   Hidden layer2 → 32 neurons, ReLU activation
   Output layer  → 1 neuron, Sigmoid → P(Pass)
""")

ann = MLPClassifier(
    hidden_layer_sizes=(64, 32),   # 2 hidden layers
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42,
    verbose=True,
    early_stopping=True,
    n_iter_no_change=20,
    validation_fraction=0.1,
)

# ─────────────────────────────────────────────
# TASK 5 — Train
# ─────────────────────────────────────────────
print("=" * 60)
print("TASK 5 — Training the ANN")
print("=" * 60)

ann.fit(X_train_sc, y_train)
print(f"\n✅ Training complete in {ann.n_iter_} iterations")
print(f"   Best validation score: {ann.best_validation_score_:.4f}")

# ─────────────────────────────────────────────
# TASK 6 — Evaluate
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 6 — Model Evaluation")
print("=" * 60)

y_pred = ann.predict(X_test_sc)
acc = accuracy_score(y_test, y_pred)

print(f"\n🎯 Accuracy: {acc * 100:.2f}%")
print("""
   Accuracy = (correct predictions) / (total predictions)
   e.g. 93% means the model correctly classifies 93 out of
   every 100 students.
""")

cm = confusion_matrix(y_test, y_pred)
print("📊 Confusion Matrix:")
print(cm)
print("""
   Rows = Actual class  |  Columns = Predicted class
   [TN  FP]   TN = correctly predicted Fail
   [FN  TP]   TP = correctly predicted Pass
              FP = predicted Pass but actually Fail  (Type I)
              FN = predicted Fail but actually Pass  (Type II)
""")

print("📄 Classification Report:")
print(classification_report(y_test, y_pred,
                             target_names=["Fail (0)", "Pass (1)"]))

# Confusion matrix heatmap (Bonus)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"],
            yticklabels=["Fail", "Pass"], ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Confusion Matrix — ANN Student Evaluator")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
print("💾 Saved confusion_matrix.png")

# Loss curve
fig2, ax2 = plt.subplots(figsize=(6, 3))
ax2.plot(ann.loss_curve_, label="Training loss")
if hasattr(ann, "validation_scores_"):
    ax2.plot(ann.validation_scores_, label="Validation score")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Loss / Score")
ax2.set_title("ANN Training Curve")
ax2.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=120)
print("💾 Saved training_curve.png")

# ─────────────────────────────────────────────
# TASK 8 — Save Model
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("TASK 8 — Save Model & Scaler")
print("=" * 60)

joblib.dump(ann,    "model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("""
✅ Saved:  model.joblib   — the trained ANN weights & architecture
✅ Saved:  scaler.joblib  — the fitted StandardScaler

⚠️  Why BOTH must be saved:
   The scaler was fitted on training data. Any new input MUST be
   transformed with the SAME scaler before feeding to the model.
   If we only saved the model and re-fit a new scaler on new data,
   the inputs would be on a different scale → wrong predictions.
""")

print("=" * 60)
print("Training pipeline complete ✅")
print("=" * 60)

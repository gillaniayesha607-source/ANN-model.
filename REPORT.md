# ANN-Based Student Performance Evaluator — Final Report

---

## 1. What is an ANN in your own words?

An Artificial Neural Network (ANN) is a program that learns from examples the same way a human brain learns from experience. It is built from layers of small mathematical units called **neurons**. Each neuron takes some numbers as input, multiplies each by a learned weight, adds them up, and passes the result through a non-linear function (the *activation function*) before sending it to the next layer.

During training, the network is shown thousands of labelled examples (student records + known results). Every time it makes a wrong prediction, it adjusts its internal weights slightly via **backpropagation** so that the next prediction is a little better. After enough iterations (epochs), the weights stabilise and the network has effectively memorised the underlying pattern.

---

## 2. What function did your model learn?

The model learned the function:

```
f(attendance, assignment, quiz, mid, study_hours) → {0 = Fail, 1 = Pass}
```

Concretely, the two hidden layers extract non-linear combinations of the five input features — for example, a student with high attendance but low quiz scores may behave differently from one with the opposite profile. The output layer condenses all that into a single probability, and a threshold of 0.5 converts it to a binary label.

---

## 3. How does your system evaluate a new student?

1. **Input collection** — the user provides five values (attendance, assignment, quiz, mid, study_hours).
2. **Scaling** — the same `StandardScaler` fitted on training data transforms the inputs to mean=0, std=1.
3. **Forward pass** — the scaled input travels through the two hidden layers (64 → 32 neurons, ReLU activation) to the output neuron.
4. **Decision** — `predict_proba()` returns P(Pass). If ≥ 0.5, the student is predicted to **Pass**; otherwise **Fail**.
5. **Interpretation** — the confidence level (probability) is mapped to a human-readable recommendation.

---

## 4. Why is scaling important?

The five features sit on very different numerical scales:

| Feature      | Typical range |
|--------------|---------------|
| attendance   | 30 – 100      |
| study_hours  | 1 – 15        |

Without scaling, a weight change that improves `study_hours` predictions would barely affect `attendance` predictions and vice versa — gradient descent would oscillate or converge very slowly. `StandardScaler` maps every feature to the same scale (mean 0, standard deviation 1), so all neurons receive equally-weighted gradients and the network trains efficiently.

**Crucially**, the scaler must be **fitted only on training data** and then applied identically to test and production data. Fitting on all data would constitute data leakage.

---

## 5. What are the limitations of your model?

| Limitation | Explanation |
|---|---|
| **Dataset size** | Only 600 synthetic records. A real school would have thousands of students; more data generally means better generalisation. |
| **Synthetic data** | The dataset was generated artificially and may not reflect real-world noise, missing values, or socioeconomic factors. |
| **Binary output** | The model predicts only Pass/Fail. A regression output (predicted score) or three-class output (Low/Medium/High) would be more informative. |
| **No temporal features** | Week-by-week trends (e.g., a student improving over the semester) are not captured. |
| **Interpretability** | ANNs are "black boxes". A teacher cannot easily explain *why* a student was predicted to fail, which limits actionability. |
| **Overfitting risk** | With only 480 training samples and 96 parameters, the model may over-fit if regularisation is relaxed. |

---

## 6. Model Performance Summary

| Metric | Value |
|--------|-------|
| Test Accuracy | **82.5%** |
| Precision (Pass) | 86% |
| Recall (Pass) | 80% |
| F1-Score | 0.83 |
| Architecture | 5 → 64 → 32 → 1 |
| Activation | ReLU (hidden), Sigmoid (output) |
| Optimizer | Adam |
| Training epochs | 35 (early stopping) |

---

## 7. Project Structure

```
student_ann_project/
│
├── dataset.xlsx          ← original data (600 rows, 6 columns)
├── train_ann.py          ← Tasks 1, 3, 4, 5, 6, 8
├── predict.py            ← Task 7 — evaluate_student() function
├── app.py                ← Task 9 — Streamlit UI
├── model.joblib          ← saved trained ANN
├── scaler.joblib         ← saved StandardScaler
├── confusion_matrix.png  ← evaluation visualisation
├── training_curve.png    ← loss curve over epochs
├── requirements.txt      ← pip dependencies
└── REPORT.md             ← this document
```

---

## 8. How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (generates model.joblib, scaler.joblib, plots)
python train_ann.py

# 3. Test the evaluation function
python predict.py

# 4. Launch the web UI
streamlit run app.py
```

---

*Report prepared for ANN-Based Student Performance Evaluator assignment.*

"""
predict.py
==========
Task 7 — Reusable evaluation function for new students.
"""

import joblib
import pandas as pd

_model  = joblib.load("model.joblib")
_scaler = joblib.load("scaler.joblib")
_COLS   = ["attendance", "assignment", "quiz", "mid", "study_hours"]


def evaluate_student(attendance, assignment, quiz, mid, study_hours):
    """
    Predict Pass/Fail for a new student not in the training dataset.

    This function represents the learned ANN model f(x) → y.
    It applies the same scaling used during training, then queries
    the trained network for a binary classification.

    Returns dict: result, label, probability, interpretation
    """
    features = pd.DataFrame([[attendance, assignment, quiz, mid, study_hours]], columns=_COLS)
    scaled   = _scaler.transform(features)
    result   = int(_model.predict(scaled)[0])
    prob     = float(_model.predict_proba(scaled)[0][result])
    label    = "Pass ✅" if result == 1 else "Fail ❌"

    if result == 1:
        interp = ("Excellent! Very likely to pass." if prob >= .90 else
                  "Good performance. Should pass." if prob >= .75 else
                  "Borderline pass — more study recommended.")
    else:
        interp = ("High risk of failing. Academic support needed." if prob >= .90 else
                  "Likely to fail. Improve attendance & study hours." if prob >= .75 else
                  "Borderline fail — slight improvement could change the outcome.")

    return {"result": result, "label": label,
            "probability": round(prob, 4), "interpretation": interp}


if __name__ == "__main__":
    cases = [
        (90, 85, 80, 75, 10),
        (40, 30, 25, 30,  2),
        (65, 60, 55, 50,  5),
    ]
    print("\n🎓 Student Evaluation Demo\n" + "=" * 50)
    for i, c in enumerate(cases, 1):
        r = evaluate_student(*c)
        print(f"\nStudent {i} → {r['label']}  ({r['probability']*100:.1f}%)")
        print(f"  {r['interpretation']}")

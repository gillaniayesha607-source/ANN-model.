"""
app.py
======
Task 9 — Streamlit User Interface for Student Performance Evaluator

Run with:
    streamlit run app.py
"""

import streamlit as st
from predict import evaluate_student

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Evaluator",
    page_icon="🎓",
    layout="centered",
)

# ── Header ───────────────────────────────────────────────
st.markdown("""
# 🎓 Student Performance Evaluator
### Powered by an Artificial Neural Network (ANN)

Enter a student's details below to predict whether they will **Pass** or **Fail**.
""")

st.divider()

# ── Input form ───────────────────────────────────────────
st.subheader("📋 Student Details")

col1, col2 = st.columns(2)

with col1:
    attendance  = st.slider("🏫 Attendance (%)",   0, 100, 75)
    assignment  = st.slider("📝 Assignment Score", 0, 100, 70)
    quiz        = st.slider("📊 Quiz Score",       0, 100, 65)

with col2:
    mid         = st.slider("📖 Mid-Term Score",   0, 100, 60)
    study_hours = st.slider("⏰ Study Hours / Week", 0, 20, 6)

st.divider()

# ── Predict button ───────────────────────────────────────
if st.button("🔍 Evaluate Student", use_container_width=True, type="primary"):
    result = evaluate_student(attendance, assignment, quiz, mid, study_hours)

    st.subheader("📈 Prediction Result")

    if result["result"] == 1:
        st.success(f"## {result['label']}")
    else:
        st.error(f"## {result['label']}")

    col_a, col_b = st.columns(2)
    col_a.metric("Prediction",   result["label"].replace("✅","").replace("❌","").strip())
    col_b.metric("Confidence",   f"{result['probability']*100:.1f}%")

    st.info(f"💡 **Interpretation:** {result['interpretation']}")

    # Input summary
    with st.expander("📊 Input Summary"):
        import pandas as pd
        summary = pd.DataFrame({
            "Feature":   ["Attendance (%)", "Assignment", "Quiz", "Mid-Term", "Study Hours/Week"],
            "Value":     [attendance, assignment, quiz, mid, study_hours],
        })
        st.table(summary.set_index("Feature"))

st.divider()
st.caption("ANN trained on 600 synthetic student records · scikit-learn MLPClassifier")

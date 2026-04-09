import streamlit as st
st.set_page_config(page_title="Cute Cancer AI", layout="wide")

import numpy as np
import pickle
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# =========================
# 🎀 CUTE CSS
# =========================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #ffe6f0, #ffffff);
}
h1 {
    color: #ff4da6;
    text-align: center;
}
.stButton>button {
    background-color: #ff66b2;
    color: white;
    border-radius: 25px;
    height: 3em;
    font-size: 18px;
}
.stButton>button:hover {
    background-color: #ff3385;
}
.center {
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# =========================
# SESSION STATE (FOR NAVIGATION)
# =========================
if "page" not in st.session_state:
    st.session_state.page = "home"

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_all():
    model = pickle.load(open("model.pkl", "rb"))
    results = pickle.load(open("results.pkl", "rb"))
    return model, results

model, results = load_all()

data = load_breast_cancer()
features = list(data.feature_names)

# =========================
# 🏠 LANDING PAGE
# =========================
if st.session_state.page == "home":

    st.markdown("# 🎗️ Welcome to Cute Cancer AI 💖")
    st.markdown("### 🏥 *Your friendly AI doctor is here!*")

    st.markdown("""
    💡 This system helps in:
    - Early detection of breast cancer  
    - AI-based prediction  
    - Understanding medical data  
    """)

    st.markdown("## 💖 Ready for your checkup?")

    if st.button("🚀 Start Diagnosis"):
        st.session_state.page = "app"
        st.rerun()

# =========================
# 🧠 MAIN APP
# =========================
elif st.session_state.page == "app":

    st.title("🩺 AI Diagnosis Dashboard")

    # Dashboard cards
    col1, col2, col3 = st.columns(3)
    col1.metric("🧠 Models", len(results))
    col2.metric("🏆 Best Accuracy", f"{max(results.values()):.2f}")
    col3.metric("📊 Data Size", len(data.data))

    st.markdown("---")

    # =========================
    # INPUT SECTIONS
    # =========================
    st.subheader("🧾 Patient Checkup")

    full_input = [0.0]*30

    st.markdown("### 🩺 Tumor Size")
    r = st.text_input("Mean Radius", "14")
    p = st.text_input("Mean Perimeter", "90")
    a = st.text_input("Mean Area", "600")

    st.markdown("### 🧪 Texture")
    t = st.text_input("Mean Texture", "20")
    s = st.text_input("Mean Smoothness", "0.1")

    st.markdown("### 🔬 Advanced")
    wr = st.text_input("Worst Radius", "16")
    wt = st.text_input("Worst Texture", "25")
    wa = st.text_input("Worst Area", "800")

    def to_float(x):
        try:
            return float(x)
        except:
            return 0.0

    # Map inputs
    full_input[0] = to_float(r)
    full_input[2] = to_float(p)
    full_input[3] = to_float(a)
    full_input[1] = to_float(t)
    full_input[4] = to_float(s)
    full_input[20] = to_float(wr)
    full_input[21] = to_float(wt)
    full_input[23] = to_float(wa)

    input_array = np.array([full_input])

    st.markdown("---")

    # =========================
    # PREDICTION (WITH LOADING)
    # =========================
    if st.button("💖 Analyze Patient"):

        with st.spinner("🧠 AI Doctor is thinking..."):
            import time
            time.sleep(2)

            pred = model.predict(input_array)
            prob = model.predict_proba(input_array)

        if pred[0] == 1:
            st.success(f"🎉 BENIGN 💖 (Confidence: {prob[0][1]*100:.2f}%)")
        else:
            st.error(f"⚠️ MALIGNANT 😢 (Confidence: {prob[0][0]*100:.2f}%)")

    st.markdown("---")

    # =========================
    # 📊 MODEL METRICS
    # =========================
    st.subheader("📊 Model Comparison")

    df = pd.DataFrame(list(results.items()), columns=["Model","Accuracy"])
    fig = px.bar(df, x="Model", y="Accuracy", color="Accuracy",
                 color_continuous_scale="PuRd")
    st.plotly_chart(fig, use_container_width=True)

    # =========================
    # CONFUSION MATRIX
    # =========================
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    fig2 = px.imshow(cm, text_auto=True, color_continuous_scale="PuRd")
    st.plotly_chart(fig2)

    # =========================
    # FEATURE IMPORTANCE
    # =========================
    st.subheader("🔥 Important Features")

    try:
        importances = model.named_steps["rf"].feature_importances_

        feat_df = pd.DataFrame({
            "Feature": features,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False).head(10)

        fig3 = px.bar(feat_df, x="Importance", y="Feature",
                      orientation="h", color="Importance",
                      color_continuous_scale="PuRd")

        st.plotly_chart(fig3)

    except:
        st.warning("Only available for Random Forest")

    # =========================
    # BACK BUTTON
    # =========================
    if st.button("🏠 Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.markdown("---")
    st.caption("💖 Built with love | AI Healthcare Project")
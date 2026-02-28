import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "model.joblib"

st.set_page_config(page_title="Titanic Survivor Predictor", page_icon="🚢", layout="centered")
st.title("Titanic Survivor Predictor (Professional Setup)")
st.write("Model is trained offline and loaded here for fast predictions.")

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)

artifact = load_artifact()
model = artifact["model"]
age_median = artifact["age_median"]
metrics = artifact.get("metrics", {})
feature_names = artifact.get("feature_names", ["age", "pclass", "sex"])

with st.expander("Saved Model Metrics", expanded=True):
    if metrics:
        st.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        st.metric("F1 Score", f"{metrics['f1']:.3f}")
    else:
        st.info("No metrics found in artifact.")

st.divider()
st.subheader("Passenger Info")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=0.0, max_value=120.0, value=25.0, step=1.0)
    pclass = st.selectbox("Passenger Class (pclass)", options=[1, 2, 3], index=2)

with col2:
    sex_str = st.selectbox("Sex", options=["male", "female"], index=0)
    sex = 0 if sex_str == "male" else 1

age_clean = age if age is not None else age_median

input_df = pd.DataFrame([{
    "age": age_clean,
    "pclass": pclass,
    "sex": sex
}])[feature_names]

st.divider()

pred = int(model.predict(input_df)[0])
proba = model.predict_proba(input_df)[0]
survival_prob = float(proba[1])

if pred == 1:
    st.success(f"Prediction: Survived (Probability: {survival_prob:.2%})")
else:
    st.error(f"Prediction: Not Survived (Survival Probability: {survival_prob:.2%})")

st.caption("This is an educational demo. Predictions are based on a simple model and limited features.")
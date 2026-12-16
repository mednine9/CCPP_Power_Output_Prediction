import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="CCPP Power Output Demo", layout="centered")
st.title("Combined Cycle Power Plant — Live Decision Demo")
st.caption("MGSI AI Project 13 | Offline Inference Using Saved Scikit-Learn Pipelines")

@st.cache_resource
def load_artifacts():
    reg_model = joblib.load("models/reg_pipeline.joblib")
    clf_model = joblib.load("models/clf_pipeline.joblib")
    test_df = pd.read_csv("data/test.csv")
    return reg_model, clf_model, test_df

reg_model, clf_model, test_df = load_artifacts()
POWER_THRESHOLD = 439.91  # 25th percentile of PE on train.csv (see member3_classification/summary.json)

# Sidebar: Jury Scenario Presets
st.sidebar.header("Jury Demonstration Presets")
scenario = st.sidebar.radio(
    "Choose Input Mode:",
    [
        "Manual Sliders (Free Exploration)",
        "1. Real Test Case (Accurate Prediction)",
        "2. Real Test Case (Explained Model Error)",
        "3. Out-of-Range Extreme Temperature Test"
    ]
)

if scenario == "1. Real Test Case (Accurate Prediction)":
    row = test_df.iloc[0]  # Update row index during final merge
    def_at, def_v, def_ap, def_rh = float(row.AT), float(row.V), float(row.AP), float(row.RH)
    actual_pe = float(row.PE)
elif scenario == "2. Real Test Case (Explained Model Error)":
    row = test_df.iloc[10]  # Update row index to a high-error row from Member 2/3
    def_at, def_v, def_ap, def_rh = float(row.AT), float(row.V), float(row.AP), float(row.RH)
    actual_pe = float(row.PE)
elif scenario == "3. Out-of-Range Extreme Temperature Test":
    def_at, def_v, def_ap, def_rh = 41.0, 74.0, 1003.0, 45.0
    actual_pe = None
else:
    def_at, def_v, def_ap, def_rh = 20.0, 54.0, 1013.0, 73.0
    actual_pe = None

# 4 Input Sliders
st.subheader("Ambient Sensor Inputs")
c1, c2 = st.columns(2)
with c1:
    at = st.slider("Ambient Temperature AT (°C)", 0.0, 45.0, def_at, step=0.1)
    ap = st.slider("Ambient Pressure AP (mbar)", 990.0, 1035.0, def_ap, step=0.5)
with c2:
    v = st.slider("Exhaust Vacuum V (cm Hg)", 25.0, 85.0, def_v, step=0.5)
    rh = st.slider("Relative Humidity RH (%)", 25.0, 100.0, def_rh, step=1.0)

# Live Inference
input_df = pd.DataFrame([{"AT": at, "V": v, "AP": ap, "RH": rh}])
pred_mw = float(reg_model.predict(input_df)[0])
pred_class = int(clf_model.predict(input_df)[0])

st.divider()
st.subheader("Live Model Predictions")
m1, m2 = st.columns(2)
m1.metric("Mission A: Net Power Output", f"{pred_mw:.2f} MW")

if pred_class == 1:
    m2.metric("Mission B: Grid Dispatch Status", f"LOW POWER (< {POWER_THRESHOLD} MW)")
else:
    m2.metric("Mission B: Grid Dispatch Status", f"NORMAL (>= {POWER_THRESHOLD} MW)")

if actual_pe is not None:
    diff = pred_mw - actual_pe
    st.info(f"**Ground Truth (Test Set):** {actual_pe:.2f} MW | **Residual (Pred - Actual):** {diff:+.2f} MW")

if scenario == "2. Real Test Case (Explained Model Error)":
    st.warning(
        "**Why the Model Erred Here:** Near-threshold boundary cases (|PE - 439.91| <= 5 MW) are the hardest "
        "subgroup for classification (F1 = 0.785 vs. 0.888 overall), and high-temperature (AT >= 25.6 °C) / "
        "high-vacuum (V >= 66.5 cm Hg) regimes concentrate most false positives and false negatives."
    )
elif scenario == "3. Out-of-Range Extreme Temperature Test":
    st.warning(
        "**Extrapolation Study Note:** AT = 41.0°C is outside the training range (~1.8°C to 37.1°C). "
        "Tree models (Random Forest) flatline at training leaf boundaries, whereas Polynomial Regression continues the downward trend."
    )
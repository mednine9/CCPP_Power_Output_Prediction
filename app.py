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
    # Extrapolation study models: trained only on moderate temperatures (see notebooks/02_regression.ipynb, Section 6)
    extrap_models = {
        "Polynomial (deg=2)": joblib.load("models/extrap_poly2.joblib"),
        "Random Forest": joblib.load("models/extrap_rf.joblib"),
    }
    return reg_model, clf_model, test_df, extrap_models

reg_model, clf_model, test_df, extrap_models = load_artifacts()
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
    row = test_df.iloc[0]
    def_at, def_v, def_ap, def_rh = float(row.AT), float(row.V), float(row.AP), float(row.RH)
    actual_pe = float(row.PE)
elif scenario == "2. Real Test Case (Explained Model Error)":
    row = test_df.iloc[1218]  # Largest regression error on test.csv (02_regression.ipynb, Section 7)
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
        "**Why the Model Erred Here:** cold air (7.14 °C), low vacuum (41.22 cm Hg) and high pressure (1016.60 mbar) "
        "normally mean near-peak output, so the regressor predicts about 484 MW and the classifier says NORMAL. "
        "The plant actually produced 435.58 MW, which is a low-power hour: both missions miss it (a False Negative). "
        "The four sensors contain no plant-state information (partial load, maintenance, sensor fault), "
        "so the cause of the drop is not visible to any model using only these inputs."
    )
elif scenario == "3. Out-of-Range Extreme Temperature Test":
    st.subheader("Extrapolation Study: Random Forest vs. Polynomial")
    st.caption("Both models below were trained only on moderate temperatures (12.37 to 26.65 °C).")
    e1, e2 = st.columns(2)
    for col, (name, model) in zip((e1, e2), extrap_models.items()):
        col.metric(name, f"{float(model.predict(input_df)[0]):.2f} MW")

    # Sweep AT while holding the other three sliders fixed
    sweep = pd.DataFrame({"AT": [t / 2 for t in range(0, 91)], "V": v, "AP": ap, "RH": rh})
    curves = pd.DataFrame({name: model.predict(sweep) for name, model in extrap_models.items()})
    curves.insert(0, "AT (°C)", sweep["AT"])
    chart_min, chart_max = curves.iloc[:, 1:].min().min(), curves.iloc[:, 1:].max().max()
    st.vega_lite_chart(
        curves.melt("AT (°C)", var_name="Model", value_name="Predicted PE (MW)"),
        {
            "mark": "line",
            "encoding": {
                "x": {"field": "AT (°C)", "type": "quantitative"},
                "y": {
                    "field": "Predicted PE (MW)",
                    "type": "quantitative",
                    "scale": {"domain": [chart_min - 2, chart_max + 2]},
                },
                "color": {"field": "Model", "type": "nominal"},
            },
        },
    )
    st.warning(
        "**Extrapolation Study Note:** AT = 41.0°C is outside the full data range (1.81 to 37.11 °C), so there is no "
        "ground truth here. Outside its training band the Random Forest flatlines, while the polynomial continues the "
        "downward trend. On validation data the polynomial was much better in the cold (RMSE 5.55 vs. 10.30 MW), but the "
        "Random Forest was slightly better in the heat (5.01 vs. 5.29 MW): neither is reliable far outside its range."
    )

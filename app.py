from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CCPP Power Output Demo", layout="wide")

BASE_DIR = Path(__file__).resolve().parent  # so the demo starts from any folder
POWER_THRESHOLD = 439.91  # 25th percentile of PE on train.csv (see results/summary.json)
TEST_MAE = 2.48  # average regression error on test.csv (notebook, Part 2, Section 7)
SCALE_MIN, SCALE_MAX = 415.0, 500.0  # limits of the power scale (real PE: 420.26 to 495.76 MW)
UNITS = {"AT": "°C", "V": "cm Hg", "AP": "mbar", "RH": "%"}

# Page style (no external font or file, so the demo also works offline)
st.markdown(
    """
    <style>
    .block-container {max-width: 1200px; padding-top: 2.2rem; padding-bottom: 2rem;}
    .top {display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; flex-wrap: wrap;
          border-bottom: 2px solid #26282b; padding-bottom: .8rem; margin-bottom: 1.2rem; color: #26282b;}
    .top .title {font-size: 1.8rem; font-weight: 700; line-height: 1.2;}
    .top .sub {font-size: 1rem; color: #5c5f63; margin-top: .2rem;}
    .top .tag {font-size: .95rem; color: #5c5f63;}
    .section {font-size: 1.15rem; font-weight: 700; color: #26282b; margin: .2rem 0 .7rem;}
    .card {background: #fff; border: 1px solid #d9d6cf; border-radius: 4px; padding: 1rem 1.2rem;
           color: #26282b; margin-bottom: 1rem;}
    .label {font-size: .95rem; font-weight: 600; color: #5c5f63; display: flex; justify-content: space-between;}
    .label svg {width: 1.4rem; height: 1.4rem;}
    .mission {font-size: 1.6rem; font-weight: 700; line-height: 1.2; color: #26282b;}
    .value {font-size: clamp(1.5rem, 2.5vw, 2.3rem); font-weight: 700; line-height: 1.3; white-space: nowrap;}
    .st-key-inputs, .st-key-curves {background: #fff; border-color: #d9d6cf; border-radius: 4px;}
    .st-key-inputs [data-testid="stCaptionContainer"] {margin-top: -1.1rem; margin-bottom: .5rem; opacity: 1;}
    .st-key-inputs [data-testid="stCaptionContainer"] * {color: #5c5f63 !important; opacity: 1;}
    .note {font-size: .95rem; color: #5c5f63;}
    .card.normal .value, .card.normal svg {color: #2c6638;}
    .card.low {background: #fdf1ef; border-color: #dfa49c;}
    .card.low .value, .card.low svg {color: #a62b1f;}
    .names {display: flex; justify-content: space-between; font-size: .9rem; font-weight: 700; margin-top: .5rem;}
    .names .l {color: #a62b1f;} .names .n {color: #2c6638;}
    .scale {position: relative; margin: .7rem 0 .3rem; height: 26px;}
    .zones {display: flex; gap: 2px; height: 26px;}
    .zone-low {background: #ecb9b2;}
    .zone-normal {background: #c3d8c6;}
    .mark {position: absolute; top: -6px; width: 6px; height: 38px; margin-left: -3px; box-shadow: 0 0 0 2px #fff;}
    .mark.model, .key.model {background: #26282b;}
    .mark.real, .key.real {background: #c47f0a;}
    .ticks {position: relative; height: 1.4rem; font-size: .85rem; color: #5c5f63; margin-top: .6rem;}
    .ticks span {position: absolute; white-space: nowrap;}
    .legend {display: flex; gap: 1.6rem; flex-wrap: wrap; font-size: .95rem; margin-top: .3rem;}
    .key {display: inline-block; width: 6px; height: 16px; margin-right: .5rem; vertical-align: -2px;}
    .trio {display: flex; gap: 1.8rem; flex-wrap: wrap;}
    .trio .num {font-size: 1.5rem; font-weight: 700; line-height: 1.35;}
    section[data-testid="stSidebar"] {border-right: 1px solid #d3cfc6;}
    section[data-testid="stSidebar"] [role="radiogroup"] {gap: .5rem;}
    section[data-testid="stSidebar"] [role="radiogroup"] label {width: 16rem; max-width: 100%;
           box-sizing: border-box; padding: .4rem .6rem; margin: 0; border-left: 4px solid transparent;}
    section[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: rgba(255,255,255,.55);}
    section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
           background: #fff; border-left-color: #c47f0a;}
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color: #55585c !important; opacity: 1;}
    </style>
    """,
    unsafe_allow_html=True,
)


# Simple line icons for the status card
ICON_OK = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
           '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/></svg>')
ICON_LOW = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
            '<path d="M12 3.5L22 20.5H2z"/><path d="M12 10v5M12 17v1.2"/></svg>')


def html(target, content):
    target.markdown(content, unsafe_allow_html=True)


def show_card(target, label, value, note, style="", icon=""):
    html(target, f'<div class="card {style}"><div class="label"><span>{label}</span>{icon}</div>'
                 f'<div class="value">{value}</div><div class="note">{note}</div></div>')


def show_scale(target, predicted, real=None):
    """Horizontal power scale: low-power zone, normal zone, model prediction and real power."""
    def position(mw):
        return 100 * (min(max(mw, SCALE_MIN), SCALE_MAX) - SCALE_MIN) / (SCALE_MAX - SCALE_MIN)

    limit = position(POWER_THRESHOLD)
    marks = f'<div class="mark model" style="left:{position(predicted):.2f}%"></div>'
    legend = f'<span><span class="key model"></span>Model: <b>{predicted:.2f} MW</b></span>'
    if real is not None:
        marks += f'<div class="mark real" style="left:{position(real):.2f}%"></div>'
        legend += f'<span><span class="key real"></span>Real: <b>{real:.2f} MW</b></span>'
    html(target,
         f'<div class="card"><div class="label">Mission A on the power scale</div>'
         f'<div class="note">Shows how close the estimated power is to the low-power limit. '
         f'Left of the limit is low, right is normal.</div>'
         f'<div class="names"><span class="l">LOW POWER</span><span class="n">NORMAL</span></div>'
         f'<div class="scale"><div class="zones"><div class="zone-low" style="width:{limit:.2f}%"></div>'
         f'<div class="zone-normal" style="width:{100 - limit:.2f}%"></div></div>{marks}</div>'
         f'<div class="ticks"><span style="left:0">{SCALE_MIN:.0f}</span>'
         f'<span style="left:{limit:.2f}%;transform:translateX(-50%)"><b>Limit: {POWER_THRESHOLD} MW</b></span>'
         f'<span style="right:0">{SCALE_MAX:.0f} MW</span></div><div class="legend">{legend}</div></div>')


@st.cache_resource
def load_artifacts():
    reg_model = joblib.load(BASE_DIR / "models" / "reg_pipeline.joblib")
    clf_model = joblib.load(BASE_DIR / "models" / "clf_pipeline.joblib")
    test_df = pd.read_csv(BASE_DIR / "data" / "test.csv")
    # Extrapolation study models: trained only on moderate temperatures (see the notebook, Part 2, Section 6)
    extrap_models = {
        "Polynomial (deg=2)": joblib.load(BASE_DIR / "models" / "extrap_poly2.joblib"),
        "Random Forest": joblib.load(BASE_DIR / "models" / "extrap_rf.joblib"),
    }
    # Lowest and highest value of each input seen during training (used for the out-of-range warning)
    train_ranges = pd.read_csv(BASE_DIR / "data" / "train.csv")[["AT", "V", "AP", "RH"]].agg(["min", "max"])
    return reg_model, clf_model, test_df, extrap_models, train_ranges


reg_model, clf_model, test_df, extrap_models, train_ranges = load_artifacts()

# ---------- Sidebar: demo modes ----------
MANUAL, GOOD, ERROR, EXTREME, CHOOSE = (
    ":material/tune: Manual",
    ":material/check_circle: 1. Good prediction",
    ":material/error: 2. Big error, explained",
    ":material/device_thermostat: 3. Extreme temperature",
    ":material/search: 4. Choose a real hour",
)
MODES = {
    MANUAL: "Set the four conditions yourself",
    GOOD: "A real hour where the model is close",
    ERROR: "The model's worst hour, and why",
    EXTREME: "Hotter than anything it learned from",
    CHOOSE: "The jury picks one of 1,430 real hours",
}
st.sidebar.markdown("### Demo modes")
mode = st.sidebar.radio("Choose a mode", list(MODES), captions=list(MODES.values()), label_visibility="collapsed")

row = None
defaults = (20.0, 54.0, 1013.0, 73.0)
if mode == GOOD:
    row = test_df.iloc[0]
elif mode == ERROR:
    row = test_df.iloc[1218]  # Largest regression error on test.csv (notebook, Part 2, Section 7)
elif mode == EXTREME:
    defaults = (41.0, 74.0, 1003.0, 45.0)
elif mode == CHOOSE:
    last = len(test_df) - 1
    hour = st.sidebar.number_input(f"Hour number (0 to {last})", 0, last, 236, step=1)
    st.sidebar.caption("The models never trained on these hours. They receive only the four conditions.")
    row = test_df.iloc[hour]
if row is not None:
    defaults = (float(row.AT), float(row.V), float(row.AP), float(row.RH))

# ---------- Header ----------
html(st, '<div class="top"><div><div class="title">Power Plant Output Demo</div>'
         '<div class="sub">Estimated power and low-power alert from four operating conditions</div></div>'
         '<div class="tag">Project 13, Combined Cycle Power Plant</div></div>')

left, right = st.columns([2, 3], gap="medium")

# ---------- Left: the four inputs ----------
with left:
    html(st, '<div class="section">1. Conditions</div>')
    with st.container(border=True, key="inputs"):
        html(st, '<div class="note">Move a slider: both missions update.</div>')
        at = st.slider(":material/device_thermostat: **Temperature** (AT, °C)", 0.0, 45.0, defaults[0], step=0.1)
        st.caption("How hot the outside air is")
        v = st.slider(":material/air: **Exhaust vacuum** (V, cm Hg)", 25.0, 85.0, defaults[1], step=0.5)
        st.caption("Pressure of the steam leaving the steam turbine")
        ap = st.slider(":material/speed: **Air pressure** (AP, mbar)", 990.0, 1035.0, defaults[2], step=0.5)
        st.caption("Pressure of the outside air")
        rh = st.slider(":material/water_drop: **Humidity** (RH, %)", 25.0, 101.0, defaults[3], step=1.0)
        st.caption("How much water vapour the outside air holds")

# ---------- Predictions ----------
input_df = pd.DataFrame([{"AT": at, "V": v, "AP": ap, "RH": rh}])
pred_mw = float(reg_model.predict(input_df)[0])
is_low = int(clf_model.predict(input_df)[0]) == 1

# The real power only applies to the original conditions of the test hour
unchanged = (at, v, ap, rh) == defaults
actual_pe = float(row.PE) if row is not None and unchanged else None

# ---------- Right: the answers ----------
with right:
    html(st, '<div class="section">2. What the models say</div>')
    card_a, card_b = st.columns(2, gap="small")
    show_card(card_a, '<span class="mission">Mission A</span><br>How much power?', f"{pred_mw:.2f} MW", "Random Forest regressor")
    if is_low:
        show_card(card_b, '<span class="mission">Mission B</span><br>Is the power low?', "LOW POWER", "Random Forest classifier", "low", ICON_LOW)
    else:
        show_card(card_b, '<span class="mission">Mission B</span><br>Is the power low?', "NORMAL", "Random Forest classifier", "normal", ICON_OK)
    show_scale(st, pred_mw, actual_pe)

    if actual_pe is not None:
        diff = pred_mw - actual_pe
        real_status = "LOW POWER" if actual_pe < POWER_THRESHOLD else "NORMAL"
        html(st, f'<div class="card"><div class="trio">'
                 f'<div><div class="label">Real power</div><div class="num">{actual_pe:.2f} MW</div></div>'
                 f'<div><div class="label">Real status</div><div class="num">{real_status}</div></div>'
                 f'<div><div class="label">Model error</div><div class="num">{abs(diff):.2f} MW too '
                 f'{"high" if diff > 0 else "low"}</div></div></div>'
                 f'<div class="note">Average error on all {len(test_df):,} test hours: {TEST_MAE} MW</div></div>')
    elif row is not None:
        st.info("You moved a slider, so the real power of this hour no longer applies. "
                "To get it back, click another mode and then this one again.")

# ---------- Warning: input outside the values seen during training ----------
out_of_range = [
    f"- {name} = {input_df[name].iloc[0]:.2f} {unit} "
    f"(seen in training: {train_ranges.loc['min', name]:.2f} to {train_ranges.loc['max', name]:.2f} {unit})"
    for name, unit in UNITS.items()
    if not train_ranges.loc["min", name] <= input_df[name].iloc[0] <= train_ranges.loc["max", name]
]
if out_of_range:
    st.error(
        "**Outside the training range: this prediction is not reliable.** "
        "The models never saw these values:\n\n" + "\n".join(out_of_range),
        icon=":material/warning:",
    )

# ---------- Mode 2: explained error ----------
if mode == ERROR and unchanged:
    st.warning(
        "**Why is the model so wrong here?** Cold air (7.14 °C), low vacuum (41.22 cm Hg) and high pressure "
        "(1016.60 mbar) normally mean high power, so the model predicts about 484 MW and NORMAL. "
        "The plant really produced 435.58 MW, a low-power hour, so both missions miss it (a false negative). "
        "The four inputs say nothing about the state of the plant (partial load, maintenance, sensor fault), "
        "so no model using only these inputs can see the cause.",
        icon=":material/search:",
    )

# ---------- Mode 3: extrapolation study ----------
if mode == EXTREME:
    html(st, '<div class="section">3. Extrapolation: Random Forest vs. polynomial</div>'
             '<div class="note">These two models were trained only on moderate temperatures (12.37 to 26.65 °C).</div>')
    # Sweep AT while holding the other three sliders fixed
    sweep = pd.DataFrame({"AT": [t / 2 for t in range(0, 91)], "V": v, "AP": ap, "RH": rh})
    curves = pd.concat([
        pd.DataFrame({"AT": sweep["AT"], "Model": name, "MW": model.predict(sweep)})
        for name, model in extrap_models.items()
    ])
    y_domain = [float(curves["MW"].min()) - 3, float(curves["MW"].max()) + 3]
    x_axis = {"field": "AT", "type": "quantitative", "title": "Temperature AT (°C)",
              "scale": {"domain": [0, 45]}, "axis": {"grid": False, "values": list(range(0, 46, 5))}}
    y_axis = {"field": "MW", "type": "quantitative", "title": "Predicted power (MW)", "scale": {"domain": y_domain}}
    color = {"field": "Model", "type": "nominal", "legend": {"orient": "top", "title": None},
             "scale": {"domain": list(extrap_models), "range": ["#3a6ea5", "#c47f0a"]}}
    tooltip = [{"field": "Model"}, {"field": "AT", "title": "Temperature (°C)"},
               {"field": "MW", "title": "Predicted (MW)", "format": ".2f"}]

    chart_col, cards_col = st.columns([3, 1], gap="medium")
    with chart_col, st.container(border=True, key="curves"):
        st.vega_lite_chart(
            curves,
            {
                "height": 300,
                "background": "#ffffff",
                "layer": [
                    {"data": {"values": [{"from": 12.37, "to": 26.65, "text": "Training range"}]},
                     "mark": {"type": "rect", "color": "#e9e6df", "opacity": 0.8},
                     "encoding": {"x": {"field": "from", "type": "quantitative"}, "x2": {"field": "to"}}},
                    {"data": {"values": [{"AT": 19.5, "text": "Training range"}]},
                     "mark": {"type": "text", "y": 12, "color": "#5c5f63", "fontSize": 13},
                     "encoding": {"x": {"field": "AT", "type": "quantitative"}, "text": {"field": "text"}}},
                    {"data": {"values": [{"AT": at}]},
                     "mark": {"type": "rule", "strokeDash": [5, 4], "color": "#26282b"},
                     "encoding": {"x": {"field": "AT", "type": "quantitative"}}},
                    {"mark": {"type": "line", "strokeWidth": 2.5},
                     "encoding": {"x": x_axis, "y": y_axis, "color": color}},
                    {"params": [{"name": "hover", "select": {"type": "point", "on": "pointerover",
                                                             "nearest": True, "clear": "pointerout"}}],
                     "mark": {"type": "point", "filled": True, "size": 90},
                     "encoding": {"x": x_axis, "y": y_axis, "color": color, "tooltip": tooltip,
                                  "opacity": {"condition": {"param": "hover", "empty": False, "value": 1}, "value": 0}}},
                ],
            },
        )
        st.caption(f"Dashed line: the temperature chosen now ({at:.1f} °C). Move over a curve to read its values.")
    for name, model in extrap_models.items():
        show_card(cards_col, name, f"{float(model.predict(input_df)[0]):.1f}", f"MW at {at:.1f} °C")
    st.info(
        "**What to notice:** outside its training range, the Random Forest goes flat, while the polynomial continues "
        "the trend. On real validation hours, the polynomial was much better in the cold (RMSE 5.55 vs. 10.30 MW), "
        "but the Random Forest was slightly better in the heat (5.01 vs. 5.29 MW). Neither is reliable far outside "
        "its range. Above 37.11 °C we have no real data to check them.",
        icon=":material/info:",
    )

# Combined Cycle Power Plant (CCPP) — Electrical Output Prediction & Dispatch Alerting

**Course:** MGSI Artificial Intelligence (2026–2027) — Project 13 (*Performance d'une centrale électrique*)  
**Repository:** [mednine9/CCPP_Power_Output_Prediction](https://github.com/mednine9/CCPP_Power_Output_Prediction)  
**Dataset:** UCI Combined Cycle Power Plant (9,568 hourly-averaged operating records, 4 ambient sensors, 0 missing values)

---

## 1. Operational Context & Problem Statement

A Combined Cycle Power Plant (CCPP) generates electricity by pairing gas turbines with a steam turbine powered by exhaust waste heat. Because turbine efficiency and air density depend heavily on local weather and exhaust back-pressure, net electrical output fluctuates continuously with ambient conditions.

This project builds a dual-mission machine learning pipeline to support plant operators and grid dispatch planning:
* **Mission A (Regression):** Predict exact net hourly electrical power output (`PE`, in MW) from four ambient sensor readings (`AT`, `V`, `AP`, `RH`), comparing a baseline against Linear, Polynomial, Decision Tree, Random Forest, and K-NN regressors[cite: 1, 6].
* **Mission B (Classification):** Trigger a **Low-Power Alert** (`PE < threshold`, computed strictly on the training split to avoid data leakage) so dispatchers can anticipate capacity shortfalls, comparing direct classifiers against the mandatory *"Regression model → Threshold"* decision rule[cite: 1, 10].
* **Mandatory Extension (Temperature Extrapolation):** Evaluate model reliability outside observed operating bounds by training exclusively on moderate ambient temperatures and testing on extreme temperatures—contrasting tree-based flatlining (Random Forest) against continuous extrapolation (Polynomial Regression)[cite: 1].

---

## 2. Dataset & Variable Dictionary

* **Source:** UCI Machine Learning Repository — Combined Cycle Power Plant Data Set (9,568 rows, independent hourly averages collected over 6 years when the plant operated at full load; no timestamps are present, so standard random/stratified splits apply without time-series leakage)[cite: 1, 2, 8].

| Feature / Target | Role | Physical Meaning | Unit | Typical Range |
| :--- | :--- | :--- | :--- | :--- |
| **`AT`** | Input ($X_1$) | Ambient Temperature | °C | 1.81 – 37.11 °C |
| **`V`** | Input ($X_2$) | Exhaust Vacuum (steam turbine back-pressure) | cm Hg | 25.36 – 81.56 cm Hg |
| **`AP`** | Input ($X_3$) | Ambient Pressure | mbar | 992.89 – 1033.30 mbar |
| **`RH`** | Input ($X_4$) | Relative Humidity | % | 25.56 – 100.02 % |
| **`PE`** | Target A ($y_{reg}$) | Net Hourly Electrical Energy Output | MW | 420.26 – 495.76 MW |
| **`Low_Power`** | Target B ($y_{clf}$) | Binary alert (`1` if `PE < train_threshold`, else `0`) | Binary | Derived on `train.csv` only[cite: 1, 7] |

---

## 3. Repository Architecture

```text
CCPP_Power_Output_Prediction/
├── data/
│   ├── train.csv                  # Frozen training split (used for fitting & threshold calculation)
│   ├── val.csv                    # Frozen validation split (used for hyperparameter tuning)
│   └── test.csv                   # Frozen holdout test split (evaluated once at the end)
├── models/
│   ├── reg_pipeline.joblib        # Serialized preprocessing + winning Mission A regressor
│   └── clf_pipeline.joblib        # Serialized preprocessing + winning Mission B classifier
├── notebooks/
│   └── Projet13_CCPP_Main.ipynb   # Reproducible end-to-end EDA, modeling, extension & error analysis
├── app.py                         # Offline Streamlit live demo (4 sensor sliders + jury presets)
├── setup_mock.py                  # Bootstrap script for UI verification prior to model freeze
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation & execution instructions[cite: 2, 12, 13]
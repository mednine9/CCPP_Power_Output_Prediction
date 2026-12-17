# Combined Cycle Power Plant (CCPP) — Electrical Output Prediction & Dispatch Alerting

**Course:** MGSI Artificial Intelligence (2026–2027) — Project 13 (*Performance d'une centrale électrique*)  
**Repository:** [mednine9/CCPP_Power_Output_Prediction](https://github.com/mednine9/CCPP_Power_Output_Prediction)  
**Dataset:** UCI Combined Cycle Power Plant (9,568 hourly-averaged operating records, 4 ambient sensors, 0 missing values)

---

## 1. Operational Context & Problem Statement

A Combined Cycle Power Plant (CCPP) generates electricity by pairing gas turbines with a steam turbine powered by exhaust waste heat. Because turbine efficiency and air density depend heavily on local weather and exhaust back-pressure, net electrical output fluctuates continuously with ambient conditions.

This project builds a dual-mission machine learning pipeline to support plant operators and grid dispatch planning:
* **Mission A (Regression):** Predict exact net hourly electrical power output (`PE`, in MW) from four ambient sensor readings (`AT`, `V`, `AP`, `RH`), comparing a baseline against Linear, Polynomial, Decision Tree, Random Forest, and K-NN regressors.
* **Mission B (Classification):** Trigger a **Low-Power Alert** (`PE < threshold`, computed strictly on the training split to avoid data leakage) so dispatchers can anticipate capacity shortfalls, comparing direct classifiers against the mandatory *"Regression model → Threshold"* decision rule.
* **Mandatory Extension (Temperature Extrapolation):** Evaluate model reliability outside observed operating bounds by training exclusively on moderate ambient temperatures and testing on extreme temperatures—contrasting tree-based flatlining (Random Forest) against continuous extrapolation (Polynomial Regression).

---

## 2. Dataset & Variable Dictionary

* **Source:** UCI Machine Learning Repository — Combined Cycle Power Plant Data Set (9,568 rows, independent hourly averages collected over 6 years when the plant operated at full load; no timestamps are present, so standard random/stratified splits apply without time-series leakage).

| Feature / Target | Role | Physical Meaning | Unit | Typical Range |
| :--- | :--- | :--- | :--- | :--- |
| **`AT`** | Input ($X_1$) | Ambient Temperature | °C | 1.81 – 37.11 °C |
| **`V`** | Input ($X_2$) | Exhaust Vacuum (steam turbine back-pressure) | cm Hg | 25.36 – 81.56 cm Hg |
| **`AP`** | Input ($X_3$) | Ambient Pressure | mbar | 992.89 – 1033.30 mbar |
| **`RH`** | Input ($X_4$) | Relative Humidity | % | 25.56 – 100.02 % |
| **`PE`** | Target A ($y_{reg}$) | Net Hourly Electrical Energy Output | MW | 420.26 – 495.76 MW |
| **`Low_Power`** | Target B ($y_{clf}$) | Binary alert (`1` if `PE < train_threshold`, else `0`) | Binary | Derived on `train.csv` only |

---

## 3. Repository Architecture

```text
CCPP_Power_Output_Prediction/
├── data/
│   ├── Folds5x2_pp.xlsx           # Raw UCI dataset
│   ├── train.csv                  # Frozen training split (used for fitting & threshold calculation)
│   ├── val.csv                    # Frozen validation split (used for hyperparameter tuning)
│   └── test.csv                   # Frozen holdout test split (final evaluation only)
├── models/
│   ├── reg_pipeline.joblib        # Serialized preprocessing + winning Mission A regressor
│   ├── clf_pipeline.joblib        # Serialized winning Mission B classifier
│   ├── extrap_poly2.joblib        # Extrapolation study: polynomial trained on moderate temperatures
│   └── extrap_rf.joblib           # Extrapolation study: Random Forest trained on moderate temperatures
├── notebooks/
│   ├── Projet13_CCPP_Main.ipynb   # Final single notebook: the three notebooks below, merged in order
│   ├── Jayed_Donnees_EDA.ipynb    # Member 1: data audit, EDA, frozen split
│   └── 02_regression.ipynb        # Member 2: Mission A + extrapolation study
├── member3_classification/
│   ├── member3_mission_b.ipynb    # Member 3: Mission B + error analysis
│   ├── member3_mission_b.py       # Same analysis as a command-line script
│   └── *.csv, summary.json, plots/  # Generated result tables and confusion matrices
├── figures/                       # Generated Mission A figures
├── app.py                         # Offline Streamlit live demo (4 sensor sliders + jury presets)
├── requirements.txt               # Pinned Python dependencies
└── README.md
```

---

## 4. How to Run

Requires Python 3.11 or newer. Run every command from the repository root.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Live demo** (uses the saved models, no retraining):

```bash
streamlit run app.py
```

**Reproduce everything:** open `notebooks/Projet13_CCPP_Main.ipynb` and choose *Restart Kernel & Run All*. To use the separate notebooks instead, run them in this order:

1. `notebooks/Jayed_Donnees_EDA.ipynb` (writes the splits)
2. `notebooks/02_regression.ipynb` (writes `reg_pipeline.joblib` and the extrapolation models)
3. `member3_classification/member3_mission_b.ipynb` or `.py` (loads `reg_pipeline.joblib`, writes `clf_pipeline.joblib`)

> **Keep scikit-learn at the pinned version.** Saved models may not load in another version. If you change it, rerun the steps above to regenerate all of them.

---

## 5. Results

**Mission A: regression** (validation is used to choose the model; only the winner and the baseline are scored on test)

| Model | Split | MAE (MW) | RMSE (MW) | R² |
| :--- | :--- | ---: | ---: | ---: |
| Baseline (mean) | val | 15.19 | 17.31 | -0.001 |
| Linear Regression | val | 3.59 | 4.63 | 0.928 |
| Polynomial (degree 4) + Ridge | val | 3.16 | 4.21 | 0.941 |
| K-NN (k=7, distance) | val | 2.73 | 3.89 | 0.949 |
| **Random Forest (100 trees)** | val | **2.43** | **3.56** | **0.958** |
| Baseline (mean) | test | 14.88 | 17.15 | 0.000 |
| **Random Forest (100 trees)** | test | **2.48** | **3.59** | **0.956** |

**Mission B: low-power alert** (`PE < 439.91 MW`, test set)

| Approach | Accuracy | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.736 | 0.000 | 0.000 | 0.000 |
| Random Forest classifier (200 trees) | 0.941 | 0.887 | 0.889 | 0.888 |
| Mission A regressor → threshold | 0.935 | 0.876 | 0.878 | 0.877 |

The two approaches are close: the 95% bootstrap interval of the F1 gap includes 0. Most errors (79 of 85) are within 5 MW of the threshold.

**Temperature extrapolation** (trained on 12.37 to 26.65 °C, RMSE in MW on validation)

| Model | Moderate | Extreme cold | Extreme hot |
| :--- | ---: | ---: | ---: |
| Polynomial (degree 2) | 3.97 | **5.55** | 5.29 |
| Polynomial (degree 3) | 3.91 | 6.53 | 6.38 |
| Random Forest | **3.24** | 10.30 | **5.01** |

The Random Forest flatlines outside its training range. That hurts in the cold, where the polynomial is clearly better, but not in the heat, where the two are close.

# RideETA: AI-Assisted Transit Forecasting

A comparative machine learning regression pipeline predicting pre-trip bicycle duration (`tripduration`, in seconds) across the **2015 Chicago Divvy bike-sharing network** (3.18M trips) to support proactive, dynamic station rebalancing.

**Academic Context:** Master 1 Data Science Mini-Project — *Université Abdelhamid Mehri – Constantine 2* (Faculty of New Information and Communication Technologies, 2026–2027)  
**Team:** Chihab Hamdane, Mohamed Ali Benouarzeg, Kriko Mohamed Nazim, Sameh Lotfi Djaballah Mohaned

---

## Project Overview

Accurate pre-trip duration estimates allow bike-share dispatchers to anticipate docking capacity shortages before they happen. Because real-world bike trips suffer from extreme multi-hour anomalies (e.g., forgotten or un-docked bikes lasting up to 24 hours), **RideETA** runs a strictly controlled A/B experiment comparing:

1. **Stage 3 (Baseline Statistical Preprocessing):** Conventional 1D IQR outlier filtering on `tripduration`.
2. **Stage 4 (AI-Assisted Preprocessing):** A **Regime-Aware Multivariate Isolation Forest** operating under the exact same training removal budget (`4.69%`), evaluated on a **100% untouched, identical Test set** (`526,924` trips) across three regression families (**Ridge Regression**, **Random Forest**, and **LightGBM**).

---

## Key Findings & Experimental Results

### 1. Stage 2 — Data Understanding & EDA Highlights
- **Scale & Integrity:** Merged 6 partitioned 2015 trip CSVs (**3,183,439 rows**, 12 active columns) with `Divvy_Stations.csv` (**535** reference stations, **475** active stations, 100% coordinate match, 0 duplicates).
- **Structural Missingness:** `gender` (`29.21%`) and `birthyear` (`29.21%`) are missing for **100%** of casual `Customer` rides. Dropping nulls would erase all casual riders.
- **Target Skewness & Outliers:** `tripduration` is heavily right-skewed (mean `1,024.03s`, median `727s`, max `86,362s`). A 1D IQR cutoff (`2,397.5s` / ~40 min) flags `148,506` trips (`4.66%`), the majority of which are legitimate recreational `Customer` rides.
- **Spatial & Temporal Signal:** Engineered Haversine `distance_km` improves linear correlation from $r = 0.1739$ (all trips) to **$r = 0.5757$** (trips $\le 60$ min). Exactly `119,795` trips (`3.76%`) are same-station round-trips (`distance_km = 0`).
- **Leakage & DST Audit:** Identified `35` timestamp discrepancies ($>60\text{s}$) on Chicago's 2015 Daylight Saving Time transitions and strictly excluded `stoptime`, `trip_id`, and `bikeid` from all models.

### 2. Stage 3 vs. Stage 4 — Controlled Preprocessing Design
- **Time-Aware Split:** Within-month chronological forward split (Days 1–21 Train, Days 22–25 Validation, Days 26–31 Test) preserving all 12 months of seasonality while preventing future-to-past leakage.
- **Zero-Leakage Feature Engineering:** Pre-trip features only (`distance_km`, `is_round_trip`, cyclical `sin`/`cos` time encodings, cleaned `rider_age` + `age_missing`, 5-fold out-of-fold smoothed station target + frequency encodings, and `RobustScaler`), fitted strictly on Training data.
- **Regime-Aware Isolation Forest:** Splits training trips into 4 behavioral regimes (Point-to-Point vs. Round-Trip $\times$ Subscriber/Dependent vs. Customer) so the AI detector isolates impossible speeds and stalled/un-docked bikes without deleting legitimate leisure rides or round-trips.

### 3. Stage 5 & Stage 6 — Model Performance (Untouched Test Set: 526,924 Trips)
All models were trained on `log(1 + tripduration)` and evaluated back on raw seconds (`expm1`) as well as the log scale:

| Model | Pipeline | Test MAE (s) | Test RMSE (s) | Raw $R^2$ | $R^2_{\log}$ | MAE Change |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | Stage 3 (1D IQR) | 345.35 | 1,897.64 | 0.0604 | 0.6486 | — |
| **LightGBM** | **Stage 4 (AI IsoForest)** | **337.99** | **1,871.13** | **0.0865** | **0.6721** | **-2.13%** |
| **Random Forest** | Stage 3 (1D IQR) | 348.60 | 1,899.53 | 0.0585 | 0.6431 | — |
| **Random Forest** | **Stage 4 (AI IsoForest)** | **339.92** | **1,872.25** | **0.0854** | **0.6688** | **-2.49%** |
| **Ridge Regression** | Stage 3 (1D IQR) | 443.84 | 2,128.87 | -0.1826 | 0.5356 | — |
| **Ridge Regression** | Stage 4 (AI IsoForest) | 460.26 | 2,207.86 | — | 0.5528 | +3.70%* |

*\*Ridge improved on the log scale (`RMSLE`: `0.5264` $\rightarrow$ `0.5166`, $R^2_{\log}$: `0.5356` $\rightarrow$ `0.5528`), but steepened linear slopes caused exponential overshoot via `expm1` on extreme distances—demonstrating why tail-preserving AI cleaning pairs best with bounded non-linear tree ensembles.*

### 4. Subpopulation Error Audit (LightGBM: Stage 3 vs. Stage 4)
Replacing blind 1D IQR with Regime-Aware Isolation Forest produced major gains on the exact rider groups harmed by statistical truncation:
- **Casual `Customer` Rides:** `-30.27s` MAE (`-3.71%`)
- **Same-Station `Round-Trip` Loops:** `-151.65s` MAE (`-8.97%`)
- **Long Trips (`> 40.2 min`):** `-335.22s` MAE (`-7.94%`)
- **Short `Subscriber` Commutes:** Nearly identical (`168.09s` vs. `169.34s`, a `1.25s` difference)

Top LightGBM predictive drivers by split gain: `distance_km` (`50.73%`), `usertype_Customer` (`21.39%`), `gender_Missing` (`7.89%`), `usertype_Subscriber` (`4.65%`), station coordinates, and out-of-fold station target encodings.

---

## Repository Structure

```text
RideETA/
├── notebooks/
│   ├── RideETA_Stage0_1..ipynb       # Stage 0–1: Problem definition & initial exploration
│   ├── stage2-merge.ipynb            # Stage 2: Full EDA, station merge, Haversine & DST audit
│   ├── stage_3_4.ipynb               # Stage 3 (1D IQR) & Stage 4 (Regime-Aware Isolation Forest)
│   └── stage5-6.ipynb                # Stage 5–6: Ridge, Random Forest, LightGBM & A/B evaluation
├── figures/
│   ├── rideeta_figures/              # Stage 2 EDA figures (fig1–fig8)
│   └── rideeta_stage3_4_figures/     # Stage 3–4 before/after comparison figures (fig1–fig5)
├── reports/
│   ├── Mini_Project_Guidelines_Master_Data_Science.pdf
│   ├── stage2_Mini_Projet.pdf        # Stage 2 LaTeX report
│   └── Stage3_4_Mini_Projet.pdf      # Stage 3–4 LaTeX report
├── .gitignore                        # Excludes raw Divvy CSVs (>100 MB) and checkpoints
└── README.md

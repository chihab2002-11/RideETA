"""Verified experimental metrics, metadata, and demo presets for RideETA."""

from __future__ import annotations

PROJECT_META = {
    "title": "RideETA: AI-Assisted Transit Forecasting",
    "subtitle": "Pre-trip bicycle travel duration forecasting for proactive Divvy station rebalancing",
    "institution": "Université Abdelhamid Mehri – Constantine 2",
    "program": "Master 1 Data Science (2026–2027)",
    "team": [
        "Chihab Hamdane",
        "Mohamed Ali Benouarzeg",
        "Kriko Mohamed Nazim",
        "Sameh Lotfi Djaballah Mohaned",
    ],
    "dataset_trips": "3,183,439",
    "active_stations": 475,
    "test_trips": 526_924,
    "best_mae_sec": 337.99,
    "best_mae_delta_pct": "-2.13%",
    "best_r2_log": 0.6721,
    "best_r2_log_delta": "+0.0235",
    "glitches_removed": "191 -> 0 (100%)",
    "uniform_retention_pct": "95.31%",
    "subscriber_mae_min": "2.82 min",
    "infer_latency_ms": "0.044 ms/trip",
}

PALETTE = {
    "navy": "#14345E",
    "teal": "#2A9D8F",
    "coral": "#E07A5F",
    "slate": "#475569",
    "light_bg": "#F4F7FA",
    "border": "#E2E8F0",
    "gold": "#E9C46A",
}

# Untouched Test Set (526,924 trips) - Stages 5 & 6 controlled A/B benchmark
MODEL_BENCHMARK_ROWS = [
    {
        "Model": "LightGBM",
        "Pipeline": "Stage 3: Baseline (1D IQR)",
        "MAE (s)": 345.35,
        "RMSE (s)": 1897.64,
        "Raw R²": 0.0604,
        "RMSLE": 0.4579,
        "R²_log": 0.6486,
        "Train Time (s)": 195.80,
        "Infer Time (s)": 24.394,
    },
    {
        "Model": "LightGBM",
        "Pipeline": "Stage 4: AI (Isolation Forest)",
        "MAE (s)": 337.99,
        "RMSE (s)": 1871.13,
        "Raw R²": 0.0865,
        "RMSLE": 0.4423,
        "R²_log": 0.6721,
        "Train Time (s)": 195.58,
        "Infer Time (s)": 23.100,
    },
    {
        "Model": "Random Forest",
        "Pipeline": "Stage 3: Baseline (1D IQR)",
        "MAE (s)": 348.60,
        "RMSE (s)": 1899.53,
        "Raw R²": 0.0585,
        "RMSLE": 0.4615,
        "R²_log": 0.6431,
        "Train Time (s)": 111.48,
        "Infer Time (s)": 3.360,
    },
    {
        "Model": "Random Forest",
        "Pipeline": "Stage 4: AI (Isolation Forest)",
        "MAE (s)": 339.92,
        "RMSE (s)": 1872.25,
        "Raw R²": 0.0854,
        "RMSLE": 0.4446,
        "R²_log": 0.6688,
        "Train Time (s)": 107.46,
        "Infer Time (s)": 3.193,
    },
    {
        "Model": "Ridge Regression",
        "Pipeline": "Stage 3: Baseline (1D IQR)",
        "MAE (s)": 443.84,
        "RMSE (s)": 2128.87,
        "Raw R²": -0.1826,
        "RMSLE": 0.5264,
        "R²_log": 0.5356,
        "Train Time (s)": 10.84,
        "Infer Time (s)": 0.052,
    },
    {
        "Model": "Ridge Regression",
        "Pipeline": "Stage 4: AI (Isolation Forest)",
        "MAE (s)": 460.26,
        "RMSE (s)": 2207.86,
        "Raw R²": -0.2719,
        "RMSLE": 0.5166,
        "R²_log": 0.5528,
        "Train Time (s)": 6.37,
        "Infer Time (s)": 0.052,
    },
]

# LightGBM Test MAE Subpopulation Error Audit (Untouched Test Set)
SUBPOPULATION_AUDIT_ROWS = [
    {
        "Segment": "Subscriber",
        "Trips": 382_757,
        "Stage 3 MAE (s)": 168.09,
        "Stage 4 MAE (s)": 169.34,
        "Delta (%)": "+0.74%",
        "Delta Num": 0.74,
    },
    {
        "Segment": "Normal Trips (<= 40.2 min)",
        "Trips": 504_181,
        "Stage 3 MAE (s)": 170.41,
        "Stage 4 MAE (s)": 177.83,
        "Delta (%)": "+4.35%",
        "Delta Num": 4.35,
    },
    {
        "Segment": "Customer",
        "Trips": 144_129,
        "Stage 3 MAE (s)": 816.16,
        "Stage 4 MAE (s)": 785.89,
        "Delta (%)": "-3.71%",
        "Delta Num": -3.71,
    },
    {
        "Segment": "Round-Trip",
        "Trips": 19_167,
        "Stage 3 MAE (s)": 1691.36,
        "Stage 4 MAE (s)": 1539.71,
        "Delta (%)": "-8.97%",
        "Delta Num": -8.97,
    },
    {
        "Segment": "Long Trips (> 40.2 min)",
        "Trips": 22_743,
        "Stage 3 MAE (s)": 4223.70,
        "Stage 4 MAE (s)": 3888.48,
        "Delta (%)": "-7.94%",
        "Delta Num": -7.94,
    },
]

# Stage 3 vs Stage 4 Preprocessing Fairness under matched 4.69% outlier budget
RETENTION_FAIRNESS_ROWS = [
    {"Cohort": "Subscriber", "Stage 3 (1D IQR) %": 99.27, "Stage 4 (IsoForest) %": 95.31},
    {"Cohort": "Customer", "Stage 3 (1D IQR) %": 85.88, "Stage 4 (IsoForest) %": 95.31},
    {"Cohort": "Round-Trip", "Stage 3 (1D IQR) %": 73.70, "Stage 4 (IsoForest) %": 95.31},
]

DISAGREEMENT_AUDIT_ROWS = [
    {"Category": "Flagged by Both", "Count": 29_148},
    {"Category": "IQR-Only (Rescued by IsoForest)", "Count": 75_983},
    {"Category": "IsoForest-Only (Caught by IsoForest)", "Count": 75_971},
]

# LightGBM % Split Gain Feature Importance (Stage 4 AI-Assisted Model)
FEATURE_IMPORTANCE_ROWS = [
    {"Feature": "distance_km", "Gain (%)": 50.73},
    {"Feature": "usertype_Customer", "Gain (%)": 21.39},
    {"Feature": "gender_Missing", "Gain (%)": 7.89},
    {"Feature": "usertype_Subscriber", "Gain (%)": 4.65},
    {"Feature": "start_lat", "Gain (%)": 2.22},
    {"Feature": "end_lat", "Gain (%)": 1.91},
    {"Feature": "from_st_te", "Gain (%)": 1.78},
    {"Feature": "to_st_te", "Gain (%)": 1.59},
    {"Feature": "end_lon", "Gain (%)": 1.56},
    {"Feature": "start_lon", "Gain (%)": 1.30},
]

DEMO_PRESETS = [
    {
        "key": "commuter",
        "label": "Weekday Commuter",
        "subtitle": "Subscriber · Wed 08:00 · Jul",
        "from_name": "Streeter Dr & Illinois St",
        "from_fallback_id": 35,
        "to_name": "Clinton St & Washington Blvd",
        "to_fallback_id": 91,
        "month": 7,
        "day_of_week": 2,
        "hour": 8,
        "usertype": "Subscriber",
        "gender": "Male",
        "birthyear": 1983,  # 2015 - 1983 = Age 32
    },
    {
        "key": "tourist",
        "label": "Lakefront Tourist",
        "subtitle": "Customer · Sat 14:00 · Jul",
        "from_name": "Streeter Dr & Illinois St",
        "from_fallback_id": 35,
        "to_name": "Theater on the Lake",
        "to_fallback_id": 177,
        "month": 7,
        "day_of_week": 5,
        "hour": 14,
        "usertype": "Customer",
        "gender": "Missing",
        "birthyear": None,
    },
    {
        "key": "roundtrip",
        "label": "Same-Station Leisure Loop",
        "subtitle": "Customer · Sun 13:00 · Jul",
        "from_name": "Millennium Park",
        "from_fallback_id": 90,
        "to_name": "Millennium Park",
        "to_fallback_id": 90,
        "month": 7,
        "day_of_week": 6,
        "hour": 13,
        "usertype": "Customer",
        "gender": "Missing",
        "birthyear": None,
    },
    {
        "key": "crosscity",
        "label": "Long Cross-City Ride",
        "subtitle": "Customer · Sat 15:00 · Aug",
        "from_name": "Lake Shore Dr & Monroe St",
        "from_fallback_id": 76,
        "to_name": "Lake Shore Dr & North Blvd",
        "to_fallback_id": 268,
        "month": 8,
        "day_of_week": 5,
        "hour": 15,
        "usertype": "Customer",
        "gender": "Missing",
        "birthyear": None,
    },
]

"""Exact 1-to-1 inference pipeline for RideETA Stage 4 (AI) and Stage 3 (Baseline)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import streamlit as st

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
STAGE4_MODEL_PATH = ARTIFACTS_DIR / "lgbm_stage4.txt"
STAGE3_MODEL_PATH = ARTIFACTS_DIR / "lgbm_stage3.txt"
ARTIFACTS_JSON_PATH = ARTIFACTS_DIR / "rideeta_artifacts.json"

EARTH_RADIUS_KM = 6371.0
RUSH_HOURS = frozenset({7, 8, 9, 16, 17, 18})
REFERENCE_YEAR = 2015.0


class MissingArtifactsError(FileNotFoundError):
    """Raised when one or more exported model artifact files are missing."""


def check_artifacts_available() -> tuple[bool, list[str]]:
    """Return whether all required model artifact files exist and list any missing ones."""
    required = [STAGE4_MODEL_PATH, STAGE3_MODEL_PATH, ARTIFACTS_JSON_PATH]
    missing = [str(path) for path in required if not path.exists()]
    return len(missing) == 0, missing


def _load_booster(path: Path) -> lgb.Booster:
    """Load a LightGBM Booster, normalizing CRLF line endings if present."""
    raw_bytes = path.read_bytes()
    if b"\r\n" in raw_bytes:
        model_str = raw_bytes.decode("utf-8").replace("\r\n", "\n")
        return lgb.Booster(model_str=model_str)
    return lgb.Booster(model_file=str(path))


@st.cache_resource(show_spinner="Loading LightGBM boosters and Divvy station artifacts...")
def load_artifacts() -> dict[str, Any]:
    """Load both LightGBM Boosters and JSON preprocessing metadata once per app session."""
    ok, missing = check_artifacts_available()
    if not ok:
        raise MissingArtifactsError(
            "Missing required model artifact file(s): " + ", ".join(missing)
        )

    with ARTIFACTS_JSON_PATH.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    booster_s4 = _load_booster(STAGE4_MODEL_PATH)
    booster_s3 = _load_booster(STAGE3_MODEL_PATH)

    stations = meta["stations"]
    station_by_id = {int(st_item["id"]): st_item for st_item in stations}
    station_by_name = {st_item["name"]: int(st_item["id"]) for st_item in stations}

    return {
        "booster_s4": booster_s4,
        "booster_s3": booster_s3,
        "meta": meta,
        "stations": stations,
        "station_by_id": station_by_id,
        "station_by_name": station_by_name,
    }


def resolve_station_id(
    artifacts: dict[str, Any],
    preferred_name: str,
    fallback_id: int | None = None,
) -> int:
    """Resolve a preset station name to its station ID, falling back gracefully."""
    station_by_name = artifacts["station_by_name"]
    station_by_id = artifacts["station_by_id"]

    if preferred_name in station_by_name:
        return station_by_name[preferred_name]

    lowered = preferred_name.lower()
    for name, sid in station_by_name.items():
        if name.lower() == lowered:
            return sid

    if fallback_id is not None and int(fallback_id) in station_by_id:
        return int(fallback_id)

    return int(artifacts["stations"][0]["id"])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute Haversine straight-line distance in kilometers with numerical safety clip."""
    r_lat1, r_lon1 = np.radians(float(lat1)), np.radians(float(lon1))
    r_lat2, r_lon2 = np.radians(float(lat2)), np.radians(float(lon2))
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1) * np.cos(r_lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def _normalize_demographics(
    usertype: str,
    gender: str | None,
    birthyear: int | float | None,
    median_age: float,
) -> tuple[str, int, float]:
    """Apply Stage 2 structural missingness and birthyear plausibility rules."""
    if usertype == "Customer":
        clean_gender = "Missing"
        clean_birthyear = None
    else:
        clean_gender = gender if gender in ("Female", "Male", "Missing") else "Missing"
        clean_birthyear = birthyear

    if clean_birthyear is None or clean_birthyear < 1920 or clean_birthyear > 2005:
        age_missing = 1
        rider_age = float(median_age)
    else:
        age_missing = 0
        rider_age = REFERENCE_YEAR - float(clean_birthyear)

    return clean_gender, age_missing, rider_age


def _build_feature_row(
    from_station: dict[str, Any],
    to_station: dict[str, Any],
    distance_km: float,
    is_round_trip: int,
    month: int,
    day_of_week: int,
    hour: int,
    usertype: str,
    gender: str | None,
    birthyear: int | float | None,
    preproc: dict[str, Any],
    feature_order: list[str],
) -> np.ndarray:
    """Build a 1x29 float32 feature array matching the training pipeline 1-to-1."""
    clean_gender, age_missing, rider_age = _normalize_demographics(
        usertype=usertype,
        gender=gender,
        birthyear=birthyear,
        median_age=float(preproc["median_age"]),
    )

    is_weekend = 1 if day_of_week >= 5 else 0
    is_rush_hour = 1 if (day_of_week < 5 and hour in RUSH_HOURS) else 0

    from_id_key = str(int(from_station["id"]))
    to_id_key = str(int(to_station["id"]))
    global_mean = float(preproc["global_mean_log_dur"])

    raw_features: dict[str, float] = {
        "distance_km": float(distance_km),
        "is_round_trip": float(is_round_trip),
        "start_lat": float(from_station["lat"]),
        "start_lon": float(from_station["lon"]),
        "end_lat": float(to_station["lat"]),
        "end_lon": float(to_station["lon"]),
        "month": float(month),
        "day_of_week": float(day_of_week),
        "hour": float(hour),
        "is_weekend": float(is_weekend),
        "is_rush_hour": float(is_rush_hour),
        "hour_sin": float(np.sin(2.0 * np.pi * hour / 24.0)),
        "hour_cos": float(np.cos(2.0 * np.pi * hour / 24.0)),
        "dow_sin": float(np.sin(2.0 * np.pi * day_of_week / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * day_of_week / 7.0)),
        "month_sin": float(np.sin(2.0 * np.pi * (month - 1) / 12.0)),
        "month_cos": float(np.cos(2.0 * np.pi * (month - 1) / 12.0)),
        "rider_age": float(rider_age),
        "age_missing": float(age_missing),
        "from_st_freq": float(preproc["from_st_freq"].get(from_id_key, 0.0)),
        "to_st_freq": float(preproc["to_st_freq"].get(to_id_key, 0.0)),
        "from_st_te": float(preproc["from_st_te"].get(from_id_key, global_mean)),
        "to_st_te": float(preproc["to_st_te"].get(to_id_key, global_mean)),
        "usertype_Customer": 1.0 if usertype == "Customer" else 0.0,
        "usertype_Dependent": 1.0 if usertype == "Dependent" else 0.0,
        "usertype_Subscriber": 1.0 if usertype == "Subscriber" else 0.0,
        "gender_Female": 1.0 if clean_gender == "Female" else 0.0,
        "gender_Male": 1.0 if clean_gender == "Male" else 0.0,
        "gender_Missing": 1.0 if clean_gender == "Missing" else 0.0,
    }

    scale_cols = preproc["scale_cols"]
    scaler_center = preproc["scaler_center"]
    scaler_scale = preproc["scaler_scale"]
    for idx, col in enumerate(scale_cols):
        scale = float(scaler_scale[idx])
        center = float(scaler_center[idx])
        raw_features[col] = (raw_features[col] - center) / (scale if scale != 0.0 else 1.0)

    row = np.array([[raw_features[col] for col in feature_order]], dtype=np.float32)
    return row


def _build_rebalancing_insight(
    from_station: dict[str, Any],
    to_station: dict[str, Any],
    stage4_sec: float,
    hour: int,
    day_of_week: int,
) -> dict[str, Any]:
    """Generate dispatcher rebalancing and dock saturation insights."""
    dep_capacity = int(from_station.get("dpcapacity", 0))
    arr_capacity = int(to_station.get("dpcapacity", 0))
    arrivals = int(to_station.get("arrivals", 0))
    departures = int(to_station.get("departures", 0))
    net_flow = arrivals - departures

    is_weekend = day_of_week >= 5
    is_rush_hour = (not is_weekend) and (hour in RUSH_HOURS)

    if net_flow >= 1500:
        flow_label = "High-Inflow Hub (Dock Saturation Risk)"
        flow_level = "high_inflow"
        action_note = (
            f"{to_station['name']} receives {net_flow:+,} net arrivals over departures "
            f"across {arr_capacity} docks. Prioritise outbound rebalancing trucks."
        )
    elif net_flow <= -1500:
        flow_label = "Net Outflow Hub (Bike Shortage Risk)"
        flow_level = "high_outflow"
        action_note = (
            f"{to_station['name']} loses {abs(net_flow):,} net bikes over arrivals. "
            f"Replenish docks ahead of peak demand."
        )
    else:
        flow_label = "Balanced Hub"
        flow_level = "balanced"
        action_note = (
            f"{to_station['name']} exhibits relatively balanced historical turnover "
            f"({net_flow:+,} net flow across {arr_capacity} docks)."
        )

    total_minutes = int(round(stage4_sec / 60.0))
    dep_total_min = hour * 60
    arr_total_min = (dep_total_min + total_minutes) % (24 * 60)
    arr_h, arr_m = divmod(arr_total_min, 60)
    eta_clock = f"{arr_h:02d}:{arr_m:02d}"

    return {
        "from_capacity": dep_capacity,
        "to_capacity": arr_capacity,
        "to_arrivals": arrivals,
        "to_departures": departures,
        "to_net_flow": net_flow,
        "flow_label": flow_label,
        "flow_level": flow_level,
        "is_rush_hour": is_rush_hour,
        "is_weekend": is_weekend,
        "rush_label": "Weekday Rush Window" if is_rush_hour else ("Weekend Demand" if is_weekend else "Off-Peak Window"),
        "eta_clock": eta_clock,
        "action_note": action_note,
    }


def predict_trip(
    from_station_id: int,
    to_station_id: int,
    month: int,
    day_of_week: int,
    hour: int,
    usertype: str,
    gender: str | None = "Missing",
    birthyear: int | float | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run 1-to-1 Stage 4 (AI) and Stage 3 (Baseline) inference for a single trip."""
    if artifacts is None:
        artifacts = load_artifacts()

    station_by_id = artifacts["station_by_id"]
    from_station = station_by_id[int(from_station_id)]
    to_station = station_by_id[int(to_station_id)]
    meta = artifacts["meta"]
    feature_order = meta["feature_order"]

    distance_km = haversine_km(
        from_station["lat"],
        from_station["lon"],
        to_station["lat"],
        to_station["lon"],
    )
    is_round_trip = 1 if int(from_station_id) == int(to_station_id) else 0

    X_s4 = _build_feature_row(
        from_station=from_station,
        to_station=to_station,
        distance_km=distance_km,
        is_round_trip=is_round_trip,
        month=int(month),
        day_of_week=int(day_of_week),
        hour=int(hour),
        usertype=usertype,
        gender=gender,
        birthyear=birthyear,
        preproc=meta["stage4"],
        feature_order=feature_order,
    )
    X_s3 = _build_feature_row(
        from_station=from_station,
        to_station=to_station,
        distance_km=distance_km,
        is_round_trip=is_round_trip,
        month=int(month),
        day_of_week=int(day_of_week),
        hour=int(hour),
        usertype=usertype,
        gender=gender,
        birthyear=birthyear,
        preproc=meta["stage3"],
        feature_order=feature_order,
    )

    pred_log_s4 = float(artifacts["booster_s4"].predict(X_s4)[0])
    pred_log_s3 = float(artifacts["booster_s3"].predict(X_s3)[0])

    stage4_sec = float(np.expm1(np.clip(pred_log_s4, 0.0, 12.0)))
    stage3_sec = float(np.expm1(np.clip(pred_log_s3, 0.0, 12.0)))
    delta_sec = stage4_sec - stage3_sec

    implied_speed_kmh: float | None = None
    if not is_round_trip and distance_km > 0.0 and stage4_sec > 0.0:
        implied_speed_kmh = distance_km / (stage4_sec / 3600.0)

    insight = _build_rebalancing_insight(
        from_station=from_station,
        to_station=to_station,
        stage4_sec=stage4_sec,
        hour=int(hour),
        day_of_week=int(day_of_week),
    )

    return {
        "stage4_sec": stage4_sec,
        "stage3_sec": stage3_sec,
        "stage4_log": pred_log_s4,
        "stage3_log": pred_log_s3,
        "delta_sec": delta_sec,
        "distance_km": distance_km,
        "is_round_trip": bool(is_round_trip),
        "implied_speed_kmh": implied_speed_kmh,
        "from_station": from_station,
        "to_station": to_station,
        "rebalancing": insight,
    }


def predict_24h_profile(
    from_station_id: int,
    to_station_id: int,
    month: int,
    day_of_week: int,
    usertype: str,
    gender: str | None = "Missing",
    birthyear: int | float | None = None,
    artifacts: dict[str, Any] | None = None,
) -> dict[str, list[float]]:
    """Run vectorized 24-hour predictions (hours 0..23) for both Stage 4 and Stage 3."""
    if artifacts is None:
        artifacts = load_artifacts()

    station_by_id = artifacts["station_by_id"]
    from_station = station_by_id[int(from_station_id)]
    to_station = station_by_id[int(to_station_id)]
    meta = artifacts["meta"]
    feature_order = meta["feature_order"]

    distance_km = haversine_km(
        from_station["lat"],
        from_station["lon"],
        to_station["lat"],
        to_station["lon"],
    )
    is_round_trip = 1 if int(from_station_id) == int(to_station_id) else 0

    hours = list(range(24))
    X_s4_batch = np.vstack(
        [
            _build_feature_row(
                from_station=from_station,
                to_station=to_station,
                distance_km=distance_km,
                is_round_trip=is_round_trip,
                month=int(month),
                day_of_week=int(day_of_week),
                hour=h,
                usertype=usertype,
                gender=gender,
                birthyear=birthyear,
                preproc=meta["stage4"],
                feature_order=feature_order,
            )
            for h in hours
        ]
    )
    X_s3_batch = np.vstack(
        [
            _build_feature_row(
                from_station=from_station,
                to_station=to_station,
                distance_km=distance_km,
                is_round_trip=is_round_trip,
                month=int(month),
                day_of_week=int(day_of_week),
                hour=h,
                usertype=usertype,
                gender=gender,
                birthyear=birthyear,
                preproc=meta["stage3"],
                feature_order=feature_order,
            )
            for h in hours
        ]
    )

    s4_logs = artifacts["booster_s4"].predict(X_s4_batch)
    s3_logs = artifacts["booster_s3"].predict(X_s3_batch)

    s4_min = (np.expm1(np.clip(s4_logs, 0.0, 12.0)) / 60.0).tolist()
    s3_min = (np.expm1(np.clip(s3_logs, 0.0, 12.0)) / 60.0).tolist()

    return {
        "hours": hours,
        "stage4_min": [float(v) for v in s4_min],
        "stage3_min": [float(v) for v in s3_min],
    }

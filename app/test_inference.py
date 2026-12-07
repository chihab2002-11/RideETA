"""Verification script for RideETA Stage 4 vs Stage 3 inference pipeline."""

from __future__ import annotations

import math
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from metrics_data import DEMO_PRESETS  # noqa: E402
from predictor import (  # noqa: E402
    check_artifacts_available,
    load_artifacts,
    predict_24h_profile,
    predict_trip,
    resolve_station_id,
)

MIN_REASONABLE_SEC = 4.0 * 60.0
MAX_REASONABLE_SEC = 60.0 * 60.0


def main() -> int:
    ok, missing = check_artifacts_available()
    if not ok:
        print("ERROR: Missing required model artifact files in app/artifacts/:")
        for path in missing:
            print(f"  - {path}")
        return 1

    artifacts = load_artifacts()
    feature_order = artifacts["meta"]["feature_order"]
    assert len(feature_order) == 29, f"Expected 29 features, got {len(feature_order)}"
    assert len(artifacts["stations"]) == 475, (
        f"Expected 475 active stations, got {len(artifacts['stations'])}"
    )

    print("Running RideETA inference verification on all 4 demo presets...\n")
    for preset in DEMO_PRESETS:
        from_id = resolve_station_id(
            artifacts, preset["from_name"], preset["from_fallback_id"]
        )
        to_id = resolve_station_id(
            artifacts, preset["to_name"], preset["to_fallback_id"]
        )
        res = predict_trip(
            from_station_id=from_id,
            to_station_id=to_id,
            month=preset["month"],
            day_of_week=preset["day_of_week"],
            hour=preset["hour"],
            usertype=preset["usertype"],
            gender=preset["gender"],
            birthyear=preset["birthyear"],
            artifacts=artifacts,
        )

        s4_sec = res["stage4_sec"]
        s3_sec = res["stage3_sec"]
        delta = res["delta_sec"]

        assert math.isfinite(s4_sec) and s4_sec > 0, f"{preset['key']}: invalid Stage 4 ({s4_sec})"
        assert math.isfinite(s3_sec) and s3_sec > 0, f"{preset['key']}: invalid Stage 3 ({s3_sec})"
        assert MIN_REASONABLE_SEC <= s4_sec <= MAX_REASONABLE_SEC, (
            f"{preset['key']}: Stage 4 ({s4_sec:.1f}s) outside 4–60 min physical range"
        )
        assert MIN_REASONABLE_SEC <= s3_sec <= MAX_REASONABLE_SEC, (
            f"{preset['key']}: Stage 3 ({s3_sec:.1f}s) outside 4–60 min physical range"
        )

        if preset["usertype"] == "Customer" or res["is_round_trip"]:
            assert s4_sec > s3_sec, (
                f"{preset['key']}: expected Stage 4 ({s4_sec:.1f}s) > Stage 3 ({s3_sec:.1f}s) "
                f"on Customer/Round-Trip preset"
            )

        profile = predict_24h_profile(
            from_station_id=from_id,
            to_station_id=to_id,
            month=preset["month"],
            day_of_week=preset["day_of_week"],
            usertype=preset["usertype"],
            gender=preset["gender"],
            birthyear=preset["birthyear"],
            artifacts=artifacts,
        )
        assert len(profile["stage4_min"]) == 24 and len(profile["stage3_min"]) == 24
        assert all(math.isfinite(v) and v > 0 for v in profile["stage4_min"])
        assert all(math.isfinite(v) and v > 0 for v in profile["stage3_min"])

        speed_txt = (
            "Leisure Loop"
            if res["is_round_trip"]
            else f"{res['implied_speed_kmh']:.1f} km/h"
        )
        print(
            f"[PASS] {preset['label']:<25} | "
            f"S4: {s4_sec/60:5.2f} min ({s4_sec:6.1f}s) | "
            f"S3: {s3_sec/60:5.2f} min ({s3_sec:6.1f}s) | "
            f"Delta: {delta:+6.1f}s | {res['distance_km']:.2f} km | {speed_txt}"
        )

    print("\nAll 4 presets passed finite, physical-range, and Stage 4 > Stage 3 assertions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

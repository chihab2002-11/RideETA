"""RideETA: AI-Assisted Transit Forecasting Streamlit Web Application."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

from metrics_data import (
    DEMO_PRESETS,
    DISAGREEMENT_AUDIT_ROWS,
    FEATURE_IMPORTANCE_ROWS,
    MODEL_BENCHMARK_ROWS,
    PALETTE,
    PROJECT_META,
    RETENTION_FAIRNESS_ROWS,
    SUBPOPULATION_AUDIT_ROWS,
)
from predictor import (
    MissingArtifactsError,
    check_artifacts_available,
    load_artifacts,
    predict_24h_profile,
    predict_trip,
    resolve_station_id,
)

MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
DAY_NAMES = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
]

st.set_page_config(
    page_title="RideETA — AI-Assisted Transit Forecasting",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_custom_css() -> None:
    """Apply clean Navy/Teal/Coral light-theme styling and KPI card layouts."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #FFFFFF;
            color: #1E293B;
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}
        .hero-banner {{
            background: linear-gradient(135deg, {PALETTE['navy']} 0%, #1E4D85 68%, {PALETTE['teal']} 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.85rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(20, 52, 94, 0.14);
        }}
        .hero-banner h1 {{
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }}
        .hero-banner p {{
            margin: 0 0 0.85rem 0;
            font-size: 0.96rem;
            color: rgba(255, 255, 255, 0.88);
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .badge-pill {{
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #FFFFFF;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .kpi-card {{
            background: {PALETTE['light_bg']};
            border: 1px solid {PALETTE['border']};
            border-top: 4px solid {PALETTE['navy']};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .kpi-card.teal {{
            border-top-color: {PALETTE['teal']};
        }}
        .kpi-card.coral {{
            border-top-color: {PALETTE['coral']};
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE['slate']};
            font-weight: 700;
            margin-bottom: 0.3rem;
        }}
        .kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE['navy']};
            line-height: 1.15;
        }}
        .kpi-sub {{
            font-size: 0.84rem;
            color: {PALETTE['teal']};
            font-weight: 600;
            margin-top: 0.28rem;
        }}
        .kpi-sub.coral {{
            color: {PALETTE['coral']};
        }}
        .pred-hero-card {{
            background: #FFFFFF;
            border: 1px solid {PALETTE['border']};
            border-left: 6px solid {PALETTE['teal']};
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 4px 14px rgba(20, 52, 94, 0.06);
            margin-bottom: 0.9rem;
        }}
        .pred-hero-title {{
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {PALETTE['teal']};
            margin-bottom: 0.25rem;
        }}
        .pred-hero-time {{
            font-size: 2.15rem;
            font-weight: 800;
            color: {PALETTE['navy']};
            line-height: 1.15;
        }}
        .pred-meta-grid {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin-top: 0.85rem;
            padding-top: 0.8rem;
            border-top: 1px solid {PALETTE['border']};
        }}
        .pred-meta-item span {{
            display: block;
            font-size: 0.75rem;
            color: {PALETTE['slate']};
        }}
        .pred-meta-item strong {{
            font-size: 0.98rem;
            color: #0F172A;
        }}
        .ab-card {{
            background: {PALETTE['light_bg']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.9rem;
        }}
        .ab-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 0.75rem;
            margin-top: 0.45rem;
        }}
        .ab-cell {{
            background: #FFFFFF;
            border: 1px solid {PALETTE['border']};
            border-radius: 8px;
            padding: 0.65rem 0.8rem;
        }}
        .ab-cell small {{
            display: block;
            color: {PALETTE['slate']};
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .ab-cell strong {{
            font-size: 1.15rem;
            color: {PALETTE['navy']};
        }}
        .dispatch-card {{
            background: #FFFFFF;
            border: 1px solid {PALETTE['border']};
            border-left: 6px solid {PALETTE['navy']};
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-top: 0.9rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }}
        .callout-note {{
            background: #F8FAFC;
            border-left: 4px solid {PALETTE['coral']};
            padding: 0.7rem 0.95rem;
            border-radius: 0 8px 8px 0;
            font-size: 0.88rem;
            color: #334155;
            margin-top: 0.65rem;
        }}
        .section-title {{
            font-size: 1.15rem;
            font-weight: 700;
            color: {PALETTE['navy']};
            margin: 0.4rem 0 0.75rem 0;
        }}
        .footer-box {{
            background: {PALETTE['light_bg']};
            border: 1px solid {PALETTE['border']};
            border-radius: 12px;
            padding: 1.1rem 1.35rem;
            margin-top: 1.25rem;
            font-size: 0.9rem;
            color: #334155;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_duration_mmss(seconds: float) -> str:
    """Format duration in seconds as 'MM min SS sec'."""
    total_sec = max(0, int(round(seconds)))
    minutes, rem_sec = divmod(total_sec, 60)
    return f"{minutes:02d} min {rem_sec:02d} sec"


def render_header() -> None:
    """Render the top banner with project title and verified metric badges."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{PROJECT_META['title']}</h1>
            <p>{PROJECT_META['subtitle']} · Chicago Divvy 2015 Network</p>
            <div class="badge-row">
                <span class="badge-pill">{PROJECT_META['dataset_trips']} Trips</span>
                <span class="badge-pill">{PROJECT_META['active_stations']} Stations</span>
                <span class="badge-pill">LightGBM + IsoForest</span>
                <span class="badge-pill">Test R²_log: {PROJECT_META['best_r2_log']:.4f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _init_simulator_state(artifacts: dict[str, Any]) -> None:
    """Initialize session state for simulator inputs using the first demo preset."""
    if "sim_initialized" in st.session_state:
        return
    default_preset = DEMO_PRESETS[0]
    st.session_state["sim_from_id"] = resolve_station_id(
        artifacts, default_preset["from_name"], default_preset["from_fallback_id"]
    )
    st.session_state["sim_to_id"] = resolve_station_id(
        artifacts, default_preset["to_name"], default_preset["to_fallback_id"]
    )
    st.session_state["sim_month"] = default_preset["month"]
    st.session_state["sim_dow"] = default_preset["day_of_week"]
    st.session_state["sim_hour"] = default_preset["hour"]
    st.session_state["sim_usertype"] = default_preset["usertype"]
    st.session_state["sim_gender"] = default_preset["gender"]
    st.session_state["sim_age"] = 2015 - default_preset["birthyear"]
    st.session_state["sim_initialized"] = True


def _apply_preset(preset: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Update simulator session state when a quick demo preset button is clicked."""
    st.session_state["sim_from_id"] = resolve_station_id(
        artifacts, preset["from_name"], preset["from_fallback_id"]
    )
    st.session_state["sim_to_id"] = resolve_station_id(
        artifacts, preset["to_name"], preset["to_fallback_id"]
    )
    st.session_state["sim_month"] = preset["month"]
    st.session_state["sim_dow"] = preset["day_of_week"]
    st.session_state["sim_hour"] = preset["hour"]
    st.session_state["sim_usertype"] = preset["usertype"]
    st.session_state["sim_gender"] = preset["gender"]
    if preset["birthyear"] is not None:
        st.session_state["sim_age"] = 2015 - int(preset["birthyear"])


def _build_route_map(
    stations: list[dict[str, Any]],
    from_st: dict[str, Any],
    to_st: dict[str, Any],
    is_round_trip: bool,
) -> pdk.Deck:
    """Build a crisp PyDeck Chicago map showing busy hubs, Origin, Destination, and arc."""
    hub_df = pd.DataFrame(
        [
            {
                "name": st_item["name"],
                "lat": float(st_item["lat"]),
                "lon": float(st_item["lon"]),
                "dpcapacity": int(st_item["dpcapacity"]),
                "departures": int(st_item["departures"]),
            }
            for st_item in stations[:80]
            if int(st_item["id"]) not in (int(from_st["id"]), int(to_st["id"]))
        ]
    )

    endpoints_rows = [
        {
            "role": "Origin",
            "name": from_st["name"],
            "lat": float(from_st["lat"]),
            "lon": float(from_st["lon"]),
            "dpcapacity": int(from_st["dpcapacity"]),
            "color": [20, 52, 94, 240],  # Navy #14345E
            "radius": 220,
        }
    ]
    if not is_round_trip:
        endpoints_rows.append(
            {
                "role": "Destination",
                "name": to_st["name"],
                "lat": float(to_st["lat"]),
                "lon": float(to_st["lon"]),
                "dpcapacity": int(to_st["dpcapacity"]),
                "color": [42, 157, 143, 240],  # Teal #2A9D8F
                "radius": 220,
            }
        )
    else:
        endpoints_rows[0]["role"] = "Origin & Destination (Leisure Loop)"
        endpoints_rows[0]["color"] = [224, 122, 95, 245]  # Coral #E07A5F
        endpoints_rows[0]["radius"] = 260

    endpoints_df = pd.DataFrame(endpoints_rows)

    layers: list[pdk.Layer] = []
    if not hub_df.empty:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=hub_df,
                get_position="[lon, lat]",
                get_fill_color=[100, 116, 139, 95],
                get_radius=85,
                pickable=True,
            )
        )

    if not is_round_trip:
        arc_df = pd.DataFrame(
            [
                {
                    "from_lon": float(from_st["lon"]),
                    "from_lat": float(from_st["lat"]),
                    "to_lon": float(to_st["lon"]),
                    "to_lat": float(to_st["lat"]),
                    "name": f"{from_st['name']} -> {to_st['name']}",
                    "dpcapacity": int(to_st["dpcapacity"]),
                }
            ]
        )
        layers.append(
            pdk.Layer(
                "ArcLayer",
                data=arc_df,
                get_source_position="[from_lon, from_lat]",
                get_target_position="[to_lon, to_lat]",
                get_source_color=[20, 52, 94, 220],
                get_target_color=[42, 157, 143, 220],
                get_width=4,
                pickable=False,
            )
        )

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            data=endpoints_df,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
            stroked=True,
            get_radius="radius",
            pickable=True,
        )
    )

    mid_lat = (float(from_st["lat"]) + float(to_st["lat"])) / 2.0
    mid_lon = (float(from_st["lon"]) + float(to_st["lon"])) / 2.0
    view_state = pdk.ViewState(
        latitude=mid_lat,
        longitude=mid_lon,
        zoom=12.4 if not is_round_trip else 13.0,
        pitch=28,
    )

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        tooltip={"text": "{name}\nDocks: {dpcapacity}"},
    )


def _build_24h_sensitivity_chart(
    profile: dict[str, list[float]],
    selected_hour: int,
) -> go.Figure:
    """Plot Stage 4 AI vs Stage 3 Baseline predicted duration across all 24 departure hours."""
    hours = profile["hours"]
    hour_labels = [f"{h:02d}:00" for h in hours]
    s4_min = profile["stage4_min"]
    s3_min = profile["stage3_min"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=s4_min,
            mode="lines+markers",
            name="Stage 4: AI (IsoForest)",
            line={"color": PALETTE["navy"], "width": 3},
            marker={"size": 6, "color": PALETTE["navy"]},
            hovertemplate="Hour %{x}<br>Stage 4 AI: %{y:.2f} min<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hour_labels,
            y=s3_min,
            mode="lines+markers",
            name="Stage 3: Baseline (1D IQR)",
            line={"color": PALETTE["coral"], "width": 2.2, "dash": "dash"},
            marker={"size": 5, "color": PALETTE["coral"]},
            hovertemplate="Hour %{x}<br>Stage 3 Baseline: %{y:.2f} min<extra></extra>",
        )
    )

    sel_label = f"{selected_hour:02d}:00"
    fig.add_vline(
        x=sel_label,
        line_width=2,
        line_dash="dot",
        line_color=PALETTE["teal"],
    )
    fig.add_trace(
        go.Scatter(
            x=[sel_label],
            y=[s4_min[selected_hour]],
            mode="markers",
            name="Selected Hour",
            marker={"size": 12, "color": PALETTE["teal"], "line": {"color": "#FFFFFF", "width": 2}},
            hovertemplate=f"Selected {sel_label}<br>Stage 4 AI: {s4_min[selected_hour]:.2f} min<extra></extra>",
        )
    )

    fig.update_layout(
        title={
            "text": "24-Hour Departure Sensitivity (Stage 4 AI vs. Stage 3 Baseline)",
            "x": 0,
            "y": 0.98,
            "yref": "container",
            "yanchor": "top",
        },
        xaxis_title="Departure Hour",
        yaxis_title="Predicted Duration (min)",
        template="plotly_white",
        height=360,
        margin={"t": 90, "l": 40, "r": 20, "b": 40},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        xaxis={"tickmode": "array", "tickvals": [f"{h:02d}:00" for h in range(0, 24, 3)]},
    )
    return fig


def _build_ab_callout(result: dict[str, Any], usertype: str) -> str:
    """Return a context-aware explanation of why Stage 4 and Stage 3 predictions diverge."""
    delta = result["delta_sec"]
    if result["is_round_trip"]:
        return (
            f"<strong>Why Stage 4 differs ({delta:+.0f}s):</strong> Same-station round-trips "
            f"experienced 26.3% data loss under Stage 3's 40.18 min 1D IQR cutoff "
            f"(73.70% retained vs. 95.31% under Stage 4), causing Stage 3 to underestimate leisure loops."
        )
    if usertype == "Customer":
        return (
            f"<strong>Why Stage 4 differs ({delta:+.0f}s):</strong> Casual Customer rides averaged "
            f"longer durations that Stage 3 truncated at 40.18 min (85.88% retained), whereas Stage 4's "
            f"Regime-Aware Isolation Forest preserved legitimate long rides (95.31% retained)."
        )
    if result["stage4_sec"] > 2400 or result["distance_km"] > 5.0:
        return (
            f"<strong>Why Stage 4 differs ({delta:+.0f}s):</strong> On longer cross-city routes, "
            f"Stage 3's global IQR ceiling clipped valid long-tail trips (> 40.2 min) from training, "
            f"while Stage 4 retained multi-regime distance/duration relationships."
        )
    return (
        f"<strong>Why Stage 4 & Stage 3 align closely ({delta:+.0f}s):</strong> For standard "
        f"point-to-point Subscriber commutes well below 40.2 min, both pipelines agree closely "
        f"(Test Subscriber MAE: 169.34s vs. 168.09s)."
    )


def render_live_simulator_tab() -> None:
    """Render Tab 1: Live ETA Predictor & Dispatcher Simulator."""
    ok, missing = check_artifacts_available()
    if not ok:
        st.error(
            "Model artifact files were not found in `app/artifacts/`. "
            "Place `lgbm_stage4.txt`, `lgbm_stage3.txt`, and `rideeta_artifacts.json` in "
            "`app/artifacts/` to enable live predictions. Tabs 2 and 3 remain fully interactive."
        )
        with st.expander("Missing artifact paths", expanded=True):
            for path_str in missing:
                st.code(path_str)
        return

    try:
        artifacts = load_artifacts()
    except MissingArtifactsError as exc:
        st.error(str(exc))
        return

    _init_simulator_state(artifacts)
    stations = artifacts["stations"]
    station_ids = [int(s["id"]) for s in stations]
    station_labels = {
        int(s["id"]): f"{s['name']} ({int(s['dpcapacity'])} docks)" for s in stations
    }

    st.markdown('<div class="section-title">Quick Demo Presets</div>', unsafe_allow_html=True)
    preset_cols = st.columns(4)
    for idx, preset in enumerate(DEMO_PRESETS):
        with preset_cols[idx]:
            if st.button(
                f"{preset['label']}\n{preset['subtitle']}",
                key=f"preset_btn_{preset['key']}",
                width="stretch",
            ):
                _apply_preset(preset, artifacts)
                st.rerun()

    left_col, right_col = st.columns([1.0, 1.45], gap="large")

    with left_col:
        st.markdown('<div class="section-title">Trip & Rider Inputs</div>', unsafe_allow_html=True)
        with st.container(border=True):
            from_station_id = st.selectbox(
                "Origin Station",
                options=station_ids,
                format_func=lambda sid: station_labels[sid],
                key="sim_from_id",
            )
            to_station_id = st.selectbox(
                "Destination Station",
                options=station_ids,
                format_func=lambda sid: station_labels[sid],
                key="sim_to_id",
            )

            col_m, col_d = st.columns(2)
            with col_m:
                month = st.selectbox(
                    "Departure Month",
                    options=list(range(1, 13)),
                    format_func=lambda m: MONTH_NAMES[m - 1],
                    key="sim_month",
                )
            with col_d:
                day_of_week = st.selectbox(
                    "Day of Week",
                    options=list(range(7)),
                    format_func=lambda d: DAY_NAMES[d],
                    key="sim_dow",
                )

            hour = st.slider(
                "Departure Hour",
                min_value=0,
                max_value=23,
                format="%02d:00",
                key="sim_hour",
            )
            st.caption(f"Selected departure window: **{hour:02d}:00 – {hour:02d}:59**")

            usertype = st.radio(
                "Rider Type",
                options=["Subscriber", "Customer", "Dependent"],
                horizontal=True,
                key="sim_usertype",
            )

            is_customer = usertype == "Customer"
            if is_customer:
                st.info(
                    "Stage 2 Structural Missingness: 100% of casual `Customer` trips lack "
                    "recorded gender and birthyear in Divvy logs, so Gender is locked to "
                    "`Missing` and Age is set to `N/A` (imputed with train median 32.0 + `age_missing=1`)."
                )
                gender = "Missing"
                birthyear = None
                col_g, col_a = st.columns(2)
                with col_g:
                    st.selectbox(
                        "Rider Gender",
                        options=["Missing"],
                        disabled=True,
                        help="Disabled for Customer trips (Stage 2 structural missingness).",
                    )
                with col_a:
                    st.text_input(
                        "Rider Age (2015)",
                        value="N/A",
                        disabled=True,
                        help="Disabled for Customer trips (Stage 2 structural missingness).",
                    )
            else:
                col_g, col_a = st.columns(2)
                with col_g:
                    gender = st.selectbox(
                        "Rider Gender",
                        options=["Male", "Female", "Missing"],
                        key="sim_gender",
                    )
                with col_a:
                    age = st.number_input(
                        "Rider Age (2015)",
                        min_value=10,
                        max_value=95,
                        step=1,
                        key="sim_age",
                        help="Converted to birthyear = 2015 - age (plausible range 1920–2005).",
                    )
                    birthyear = 2015 - int(age)

    result = predict_trip(
        from_station_id=from_station_id,
        to_station_id=to_station_id,
        month=month,
        day_of_week=day_of_week,
        hour=hour,
        usertype=usertype,
        gender=gender,
        birthyear=birthyear,
        artifacts=artifacts,
    )

    with right_col:
        speed_display = (
            "Leisure Loop"
            if result["is_round_trip"]
            else (
                f"{result['implied_speed_kmh']:.1f} km/h"
                if result["implied_speed_kmh"] is not None
                else "N/A"
            )
        )
        rebal = result["rebalancing"]

        st.markdown(
            f"""
            <div class="pred-hero-card">
                <div class="pred-hero-title">Stage 4 AI-Assisted LightGBM Forecast</div>
                <div class="pred-hero-time">{format_duration_mmss(result['stage4_sec'])}</div>
                <div style="font-size:0.88rem; color:#475569; margin-top:0.2rem;">
                    Raw prediction: <strong>{result['stage4_sec']:.1f} seconds</strong>
                </div>
                <div class="pred-meta-grid">
                    <div class="pred-meta-item">
                        <span>Est. Arrival</span>
                        <strong>{rebal['eta_clock']}</strong>
                    </div>
                    <div class="pred-meta-item">
                        <span>Haversine Distance</span>
                        <strong>{result['distance_km']:.2f} km</strong>
                    </div>
                    <div class="pred-meta-item">
                        <span>Implied Speed</span>
                        <strong>{speed_display}</strong>
                    </div>
                    <div class="pred-meta-item">
                        <span>Demand Regime</span>
                        <strong>{rebal['rush_label']}</strong>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        delta_sec = result["delta_sec"]
        delta_sign = "+" if delta_sec >= 0 else ""
        st.markdown(
            f"""
            <div class="ab-card">
                <div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; color:{PALETTE['navy']};">
                    Live A/B Comparison: Stage 4 (AI) vs. Stage 3 (Baseline 1D IQR)
                </div>
                <div class="ab-grid">
                    <div class="ab-cell">
                        <small>Stage 4 (AI IsoForest)</small>
                        <strong>{format_duration_mmss(result['stage4_sec'])}</strong>
                        <div style="font-size:0.78rem; color:#64748B;">{result['stage4_sec']:.1f} s</div>
                    </div>
                    <div class="ab-cell">
                        <small>Stage 3 (1D IQR Cutoff)</small>
                        <strong>{format_duration_mmss(result['stage3_sec'])}</strong>
                        <div style="font-size:0.78rem; color:#64748B;">{result['stage3_sec']:.1f} s</div>
                    </div>
                    <div class="ab-cell">
                        <small>Model Delta (S4 − S3)</small>
                        <strong style="color:{PALETTE['coral'] if abs(delta_sec) > 30 else PALETTE['teal']};">
                            {delta_sign}{delta_sec:.1f} sec
                        </strong>
                        <div style="font-size:0.78rem; color:#64748B;">
                            {delta_sign}{delta_sec / 60.0:.2f} min
                        </div>
                    </div>
                </div>
                <div class="callout-note">{_build_ab_callout(result, usertype)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.pydeck_chart(
            _build_route_map(
                stations=stations,
                from_st=result["from_station"],
                to_st=result["to_station"],
                is_round_trip=result["is_round_trip"],
            ),
            width="stretch",
            height=300,
        )

        st.markdown(
            f"""
            <div class="dispatch-card">
                <div style="font-size:0.82rem; font-weight:700; text-transform:uppercase; color:{PALETTE['navy']};">
                    Dispatcher Rebalancing Insight · {result['to_station']['name']}
                </div>
                <div style="display:flex; flex-wrap:wrap; gap:1.4rem; margin:0.45rem 0;">
                    <div><small style="color:#64748B;">Dest. Dock Capacity</small><br><strong>{rebal['to_capacity']} docks</strong></div>
                    <div><small style="color:#64748B;">Historical Net Flow</small><br><strong>{rebal['to_net_flow']:+,} trips</strong></div>
                    <div><small style="color:#64748B;">Hub Classification</small><br><strong>{rebal['flow_label']}</strong></div>
                </div>
                <div style="font-size:0.88rem; color:#334155;">{rebal['action_note']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        profile = predict_24h_profile(
            from_station_id=from_station_id,
            to_station_id=to_station_id,
            month=month,
            day_of_week=day_of_week,
            usertype=usertype,
            gender=gender,
            birthyear=birthyear,
            artifacts=artifacts,
        )
        st.plotly_chart(
            _build_24h_sensitivity_chart(profile, selected_hour=hour),
            width="stretch",
        )


def render_experiment_explorer_tab() -> None:
    """Render Tab 2: Controlled A/B Experiment Explorer (Stages 3-6 verified results)."""
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card teal">
                <div class="kpi-label">Best Test MAE</div>
                <div class="kpi-value">{PROJECT_META['best_mae_sec']:.2f}s</div>
                <div class="kpi-sub">{PROJECT_META['best_mae_delta_pct']} vs Baseline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Best Test R²_log</div>
                <div class="kpi-value">{PROJECT_META['best_r2_log']:.4f}</div>
                <div class="kpi-sub">{PROJECT_META['best_r2_log_delta']} vs Baseline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card coral">
                <div class="kpi-label">High-Speed Glitches Removed</div>
                <div class="kpi-value">{PROJECT_META['glitches_removed']}</div>
                <div class="kpi-sub coral">Impossible speed anomalies</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card teal">
                <div class="kpi-label">Uniform Cohort Retention</div>
                <div class="kpi-value">{PROJECT_META['uniform_retention_pct']}</div>
                <div class="kpi-sub">Matched 4.69% outlier budget</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="section-title">Untouched Test Set Benchmark (526,924 Trips)</div>',
        unsafe_allow_html=True,
    )

    bench_df = pd.DataFrame(MODEL_BENCHMARK_ROWS)
    metric_choice = st.selectbox(
        "Select Benchmark Metric to Plot",
        options=["MAE (s)", "RMSE (s)", "R²_log", "Raw R²", "Train Time (s)"],
        index=0,
    )

    col_chart, col_table = st.columns([1.15, 1.0], gap="large")
    with col_chart:
        s3_rows = bench_df[bench_df["Pipeline"].str.contains("Stage 3")]
        s4_rows = bench_df[bench_df["Pipeline"].str.contains("Stage 4")]
        fig_bench = go.Figure(
            data=[
                go.Bar(
                    name="Stage 3: Baseline (1D IQR)",
                    x=s3_rows["Model"],
                    y=s3_rows[metric_choice],
                    marker_color=PALETTE["coral"],
                    text=s3_rows[metric_choice],
                    textposition="outside",
                ),
                go.Bar(
                    name="Stage 4: AI (Isolation Forest)",
                    x=s4_rows["Model"],
                    y=s4_rows[metric_choice],
                    marker_color=PALETTE["navy"],
                    text=s4_rows[metric_choice],
                    textposition="outside",
                ),
            ]
        )
        fig_bench.update_layout(
            barmode="group",
            title={
                "text": f"Stage 3 vs. Stage 4 — {metric_choice}",
                "x": 0,
                "y": 0.98,
                "yref": "container",
                "yanchor": "top",
            },
            yaxis_title=metric_choice,
            template="plotly_white",
            height=400,
            margin={"t": 90, "l": 40, "r": 20, "b": 40},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_bench, width="stretch")

    with col_table:
        st.dataframe(bench_df, width="stretch", hide_index=True, height=260)
        st.markdown(
            """
            <div class="callout-note">
                <strong>Why Ridge Regression had a mixed result:</strong> Under Stage 4, Ridge improved
                in log space (RMSLE <code>0.5264 → 0.5166</code>, R²_log <code>0.5356 → 0.5528</code>),
                but linear-scale extrapolation combined with <code>expm1()</code> overshot on extreme
                distances, raising raw MAE (<code>443.84s → 460.26s</code>) and RMSE
                (<code>2128.87s → 2207.86s</code>). Tree ensembles captured non-linear regimes cleanly.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    col_sub, col_fair = st.columns(2, gap="large")

    with col_sub:
        st.markdown(
            '<div class="section-title">Subpopulation Error Audit (LightGBM Test MAE)</div>',
            unsafe_allow_html=True,
        )
        sub_df = pd.DataFrame(SUBPOPULATION_AUDIT_ROWS)
        fig_sub = go.Figure(
            data=[
                go.Bar(
                    name="Stage 3 MAE (s)",
                    x=sub_df["Segment"],
                    y=sub_df["Stage 3 MAE (s)"],
                    marker_color=PALETTE["coral"],
                ),
                go.Bar(
                    name="Stage 4 MAE (s)",
                    x=sub_df["Segment"],
                    y=sub_df["Stage 4 MAE (s)"],
                    marker_color=PALETTE["teal"],
                    text=sub_df["Delta (%)"],
                    textposition="outside",
                ),
            ]
        )
        fig_sub.update_layout(
            barmode="group",
            yaxis_title="Test MAE (seconds)",
            template="plotly_white",
            height=380,
            margin={"t": 60, "l": 40, "r": 20, "b": 40},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_sub, width="stretch")
        st.dataframe(
            sub_df[["Segment", "Trips", "Stage 3 MAE (s)", "Stage 4 MAE (s)", "Delta (%)"]],
            width="stretch",
            hide_index=True,
        )

    with col_fair:
        st.markdown(
            '<div class="section-title">Preprocessing Fairness (Matched 4.69% Budget)</div>',
            unsafe_allow_html=True,
        )
        ret_df = pd.DataFrame(RETENTION_FAIRNESS_ROWS)
        fig_ret = go.Figure(
            data=[
                go.Bar(
                    name="Stage 3 (1D IQR) %",
                    x=ret_df["Cohort"],
                    y=ret_df["Stage 3 (1D IQR) %"],
                    marker_color=PALETTE["coral"],
                    text=[f"{v:.2f}%" for v in ret_df["Stage 3 (1D IQR) %"]],
                    textposition="outside",
                ),
                go.Bar(
                    name="Stage 4 (IsoForest) %",
                    x=ret_df["Cohort"],
                    y=ret_df["Stage 4 (IsoForest) %"],
                    marker_color=PALETTE["navy"],
                    text=[f"{v:.2f}%" for v in ret_df["Stage 4 (IsoForest) %"]],
                    textposition="outside",
                ),
            ]
        )
        fig_ret.update_layout(
            barmode="group",
            yaxis_title="Cohort Retention (%)",
            yaxis={"range": [0, 114]},
            template="plotly_white",
            height=310,
            margin={"t": 60, "l": 40, "r": 20, "b": 40},
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        )
        st.plotly_chart(fig_ret, width="stretch")

        dis_df = pd.DataFrame(DISAGREEMENT_AUDIT_ROWS)
        fig_dis = go.Figure(
            data=[
                go.Bar(
                    x=dis_df["Count"],
                    y=dis_df["Category"],
                    orientation="h",
                    marker_color=[PALETTE["slate"], PALETTE["teal"], PALETTE["coral"]],
                    text=[f"{c:,}" for c in dis_df["Count"]],
                    textposition="outside",
                )
            ]
        )
        fig_dis.update_layout(
            title={
                "text": "Outlier Disagreement Audit (IQR vs. Regime-Aware IsoForest)",
                "x": 0,
                "y": 0.96,
                "yref": "container",
                "yanchor": "top",
            },
            xaxis_title="Trip Count",
            xaxis={"range": [0, 92000]},
            template="plotly_white",
            height=245,
            margin={"t": 60, "l": 40, "r": 20, "b": 40},
        )
        st.plotly_chart(fig_dis, width="stretch")

    st.divider()
    st.markdown(
        '<div class="section-title">Stage 4 LightGBM Feature Importance (% Split Gain)</div>',
        unsafe_allow_html=True,
    )
    fi_df = pd.DataFrame(FEATURE_IMPORTANCE_ROWS).iloc[::-1]
    fig_fi = go.Figure(
        data=[
            go.Bar(
                x=fi_df["Gain (%)"],
                y=fi_df["Feature"],
                orientation="h",
                marker_color=PALETTE["navy"],
                text=[f"{v:.2f}%" for v in fi_df["Gain (%)"]],
                textposition="outside",
            )
        ]
    )
    fig_fi.update_layout(
        xaxis_title="Share of Total Split Gain (%)",
        xaxis={"range": [0, 58]},
        template="plotly_white",
        height=360,
        margin={"l": 16, "r": 16, "t": 16, "b": 16},
    )
    st.plotly_chart(fig_fi, width="stretch")


def render_methodology_tab() -> None:
    """Render Tab 3: Methodology, Limitations & Team."""
    st.markdown(
        '<div class="section-title">Zero-Leakage Pipeline Architecture</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    steps = [
        (
            "1. Chronological Split",
            "Within-month temporal split across all 12 months of 2015: Days 1–21 (Train), "
            "Days 22–25 (Validation), and Days 26–31 (526,924 untouched Test trips).",
            "navy",
        ),
        (
            "2. Regime-Aware Cleaning",
            "Stage 4 replaces Stage 3's 40.18 min 1D IQR ceiling with 4 regime-specific "
            "Isolation Forests (Subscriber/Customer × Point-to-Point/Round-Trip) at 95.31% uniform retention.",
            "teal",
        ),
        (
            "3. Zero-Leakage Encoding",
            "5-fold out-of-fold smoothed station target encoding (m=50) and train-only "
            "RobustScaler across 29 spatial, cyclical, demographic, and station-flow features.",
            "navy",
        ),
        (
            "4. Log-Target Inference",
            "Models predict log1p(tripduration) to stabilize skewed heavy tails and invert "
            "via expm1(clip(pred, 0, 12)) at 0.044 ms/trip latency with zero external API cost.",
            "teal",
        ),
    ]
    for col, (title, body, accent) in zip([c1, c2, c3, c4], steps):
        border_color = PALETTE["teal"] if accent == "teal" else PALETTE["navy"]
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color:{border_color};">
                    <div class="kpi-label" style="color:{border_color};">{title}</div>
                    <div style="font-size:0.89rem; color:#334155; line-height:1.45;">{body}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    col_lim, col_prac = st.columns(2, gap="large")
    with col_lim:
        st.markdown(
            '<div class="section-title">Honest Limitations</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - **No Real-Time Weather or Traffic Feeds:** The 2015 Divvy dataset lacks hourly
              precipitation, wind speed, temperature, and street-level congestion telemetry.
            - **Unpredictable 24-Hour Forgotten Bikes:** The untouched Test set still contains
              extreme forgotten/unreturned dock outliers (up to 24 hours), keeping raw linear
              RMSE high (`1871.13s`) even while log-space fit is strong (`R²_log = 0.6721`).
            - **Station Topology Drift:** Pre-trip station target encodings reflect 2015 Chicago
              Divvy usage; new stations added later default cleanly to `global_mean_log_dur`.
            """
        )

    with col_prac:
        st.markdown(
            '<div class="section-title">Practical Operational Value</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            - **Commuter Precision:** On routine Subscriber trips (`382,757` Test rides),
              LightGBM achieves **{PROJECT_META['subscriber_mae_min']} MAE** (`169.34s`), enabling
              reliable 15–30 minute horizon dock-availability forecasting.
            - **Casual & Leisure Accuracy:** Stage 4 cuts Test MAE by **-8.97%** on Round-Trips,
              **-7.94%** on Long Trips (`> 40.2 min`), and **-3.71%** on Casual Customers.
            - **Zero External API Cost:** Purely offline LightGBM inference runs in
              **~{PROJECT_META['infer_latency_ms']}** on CPU with self-contained JSON station metadata.
            """
        )

    team_list = " · ".join(PROJECT_META["team"])
    st.markdown(
        f"""
        <div class="footer-box">
            <strong>{PROJECT_META['institution']}</strong> — {PROJECT_META['program']}<br>
            <span><strong>Project Team:</strong> {team_list}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Entry point for the RideETA Streamlit application."""
    inject_custom_css()
    render_header()

    tab1, tab2, tab3 = st.tabs(
        [
            "🚲 Live ETA Predictor & Dispatcher Simulator",
            "📊 Controlled A/B Experiment Explorer",
            "🧭 Methodology, Limitations & Team",
        ]
    )

    with tab1:
        render_live_simulator_tab()
    with tab2:
        render_experiment_explorer_tab()
    with tab3:
        render_methodology_tab()


if __name__ == "__main__":
    main()

"""Rahguzar AI — Unified Urban Resilience & Inclusive Mobility Dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from flood_routing import DISPATCH_HUBS, FloodRouter
from scripts.fetch_osm_data import HOSPITALS
from scripts.generate_flood_data import SCENARIOS, UNDERPASSES

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
DATA_DIR = ROOT / "data"
SAFETY_RESULTS_PATH = OUTPUTS_DIR / "safety_results.json"
BUS_STOPS_INPUT_PATH = DATA_DIR / "bus_stops_input.json"
POTHOLE_OUTPUT_PATH = OUTPUTS_DIR / "pothole_output.json"

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
BUS_STOP_DIRS = (
    DATA_DIR / "Bus_stops",
    DATA_DIR / "bus_stops",
    DATA_DIR / "bus_stops_compressed",
)
POTHOLE_SEVERITY_COLORS = {
    "CRITICAL": "red",
    "HIGH": "orange",
    "MODERATE": "blue",
    "LOW": "green",
}

st.set_page_config(
    page_title="Rahguzar AI | Urban Resilience Dashboard",
    page_icon="🛣️",
    layout="wide",
)

_CSS = """
<style>
:root {
    --rhg-radius: 18px;
    --rhg-border: rgba(148, 163, 184, 0.38);
    --rhg-border-strong: rgba(37, 99, 235, 0.55);
    --rhg-hi: inset 0 1px 0 rgba(255, 255, 255, 0.9);
    --rhg-lift: translateY(-4px);
    --rhg-shadow-base: 0 1px 2px rgba(15, 23, 42, 0.08);
    --rhg-shadow-mid: 0 6px 16px rgba(15, 23, 42, 0.12);
    --rhg-shadow-hi: 0 18px 40px rgba(15, 23, 42, 0.20);
}

/* Airier main canvas */
.block-container {
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1480px;
}

/* Hero header */
.rhg-hero {
    position: relative;
    padding: 28px 32px;
    margin-bottom: 22px;
    border-radius: 24px;
    border: 1px solid var(--rhg-border);
    background:
        radial-gradient(1200px 220px at 8% -20%, rgba(37, 99, 235, 0.20), transparent 60%),
        radial-gradient(900px 220px at 95% -10%, rgba(16, 185, 129, 0.18), transparent 60%),
        linear-gradient(145deg, rgba(255, 255, 255, 0.98), rgba(241, 245, 249, 0.94));
    box-shadow:
        var(--rhg-shadow-base),
        var(--rhg-shadow-mid),
        var(--rhg-shadow-hi),
        var(--rhg-hi);
    overflow: hidden;
}
.rhg-hero::after {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    border: 1px solid rgba(255, 255, 255, 0.55);
    pointer-events: none;
}
.rhg-hero .rhg-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #1d4ed8;
    background: rgba(37, 99, 235, 0.10);
    border: 1px solid rgba(37, 99, 235, 0.30);
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.rhg-hero h1 {
    margin: 0 0 6px 0;
    font-size: clamp(1.6rem, 2.6vw, 2.35rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #0f172a;
    line-height: 1.12;
}
.rhg-hero p {
    margin: 0;
    font-size: 0.98rem;
    color: #475569;
    font-weight: 500;
}

/* Section headers */
.rhg-section {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 8px 0 14px 0;
}
.rhg-section .rhg-bar {
    width: 6px;
    height: 26px;
    border-radius: 999px;
    background: linear-gradient(180deg, #2563eb, #10b981);
    box-shadow: 0 2px 8px rgba(37, 99, 235, 0.45);
}
.rhg-section h2 {
    margin: 0;
    font-size: 1.18rem;
    font-weight: 750;
    letter-spacing: -0.01em;
    color: var(--text-color);
}

/* Elevated metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(150deg, rgba(255, 255, 255, 0.99), rgba(241, 245, 249, 0.95));
    border: 1px solid var(--rhg-border);
    border-radius: var(--rhg-radius);
    padding: 16px 18px;
    min-height: 104px;
    box-shadow:
        var(--rhg-shadow-base),
        var(--rhg-shadow-mid),
        var(--rhg-hi);
    transition: transform 0.22s cubic-bezier(0.2, 0.8, 0.2, 1),
                box-shadow 0.22s ease, border-color 0.22s ease;
}
div[data-testid="stMetric"]:hover {
    transform: var(--rhg-lift);
    border-color: var(--rhg-border-strong);
    box-shadow:
        var(--rhg-shadow-mid),
        var(--rhg-shadow-hi),
        inset 0 1px 0 rgba(255, 255, 255, 0.95);
}
div[data-testid="stMetricLabel"] {
    font-weight: 650;
    letter-spacing: 0.01em;
    color: #475569;
}
div[data-testid="stMetricValue"] {
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #0f172a;
}
div[data-testid="stMetricDelta"] {
    font-weight: 650;
}

/* Elevate dataframes / summary panels */
div[data-testid="stDataFrame"] {
    border-radius: var(--rhg-radius);
    border: 1px solid var(--rhg-border);
    padding: 6px;
    background: rgba(255, 255, 255, 0.92);
    box-shadow:
        var(--rhg-shadow-base),
        var(--rhg-shadow-mid),
        var(--rhg-hi);
    transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
}
div[data-testid="stDataFrame"]:hover {
    transform: translateY(-2px);
    border-color: var(--rhg-border-strong);
    box-shadow:
        var(--rhg-shadow-mid),
        var(--rhg-shadow-hi),
        var(--rhg-hi);
}

/* Image panels get the same lifted treatment */
div[data-testid="stImage"] img {
    border-radius: 16px;
    border: 1px solid var(--rhg-border);
    box-shadow:
        var(--rhg-shadow-base),
        var(--rhg-shadow-mid),
        var(--rhg-hi);
    transition: transform 0.22s ease, box-shadow 0.22s ease;
}
div[data-testid="stImage"] img:hover {
    transform: var(--rhg-lift);
    box-shadow:
        var(--rhg-shadow-mid),
        var(--rhg-shadow-hi),
        var(--rhg-hi);
}

/* Tidy tabs with an elevated active pill */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: linear-gradient(145deg, rgba(241, 245, 249, 0.9), rgba(226, 232, 240, 0.75));
    padding: 8px;
    border-radius: 16px;
    border: 1px solid var(--rhg-border);
    box-shadow: var(--rhg-shadow-base), var(--rhg-shadow-mid);
}
.stTabs [data-baseweb="tab"] {
    border-radius: 12px;
    padding: 8px 16px;
    font-weight: 650;
    transition: transform 0.18s ease, background 0.18s ease, box-shadow 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    transform: translateY(-2px);
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(150deg, #ffffff, #eef2ff);
    box-shadow: var(--rhg-shadow-base), var(--rhg-shadow-mid), var(--rhg-hi);
    border: 1px solid rgba(37, 99, 235, 0.35);
}

/* Sidebar as a soft elevated panel */
section[data-testid="stSidebar"] > div {
    padding-top: 1.4rem;
}
section[data-testid="stSidebar"] .stCheckbox,
section[data-testid="stSidebar"] .stSelectbox,
section[data-testid="stSidebar"] .stRadio,
section[data-testid="stSidebar"] .stSlider {
    padding: 2px 0;
}
div[data-testid="stExpander"] {
    border-radius: 14px;
    border: 1px solid var(--rhg-border);
    box-shadow: var(--rhg-shadow-base), var(--rhg-shadow-mid);
}

/* Interactive controls */
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stMultiSelect"] > div > div {
    border-radius: 12px;
}

/* Keep tooltips readable */
div[data-testid="stTooltipContent"] {
    border-radius: 10px;
}

/* Small screens */
@media (max-width: 640px) {
    .rhg-hero { padding: 20px; }
    div[data-testid="stMetric"] { min-height: 88px; }
}
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_router() -> FloodRouter:
    return FloodRouter()


def load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def resolve_image_path(rel_path: str) -> Path | None:
    """Locate an image, tolerating missing folders and alternate extensions."""
    if not rel_path or not str(rel_path).strip():
        return None

    raw = Path(str(rel_path).strip())
    candidates = [raw] if raw.is_absolute() else [ROOT / raw, raw]

    # 1. Exact path first.
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    # 2. Alternate extensions in the same folder(s).
    for candidate in candidates:
        for ext in IMAGE_EXTENSIONS:
            alt = candidate.with_suffix(ext)
            if alt.is_file():
                return alt

    # 3. Bus stop image folders (stop1.jpeg / stop1.jpg / stop1.png).
    for folder in BUS_STOP_DIRS:
        for ext in IMAGE_EXTENSIONS:
            alt = folder / f"{raw.stem}{ext}"
            if alt.is_file():
                return alt

    return None


def pothole_records(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        records = data.get("potholes", [])
    elif isinstance(data, list):
        records = data
    else:
        records = []
    return [item for item in records if isinstance(item, dict)]


def load_safety_stops() -> list[dict[str, Any]]:
    data = load_json_safe(SAFETY_RESULTS_PATH)
    if isinstance(data, list) and data:
        return data
    fallback = load_json_safe(BUS_STOPS_INPUT_PATH)
    if isinstance(fallback, list):
        return fallback
    return []


router = load_router()
scenario_values = dict(SCENARIOS)
safety_stops = load_safety_stops()
pothole_data = load_json_safe(POTHOLE_OUTPUT_PATH)

st.markdown(
    """
    <div class="rhg-hero">
        <span class="rhg-badge">WFEO Hackathon 2027 · Challenge 4</span>
        <h1>Rahguzar AI — Mehfooz Sarakein, Aasaan Safar</h1>
        <p>100% Open-Source Urban Resilience &amp; Inclusive Mobility System · Karachi</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("🌧️ 1. Flood & Ambulance Controls")
    sim_mode = st.radio(
        "Simulation Mode",
        ("Preset Monsoon Scenario", "Interactive Rainfall Slider"),
    )
    if sim_mode == "Preset Monsoon Scenario":
        scenario = st.selectbox(
            "Monsoon Scenario", [name for name, _ in SCENARIOS], index=3
        )
        rainfall_mm = float(scenario_values[scenario])
        st.caption(f"Scenario rainfall: {rainfall_mm:.0f} mm")
    else:
        rainfall_mm = float(st.slider("Monsoon Rainfall (mm)", 0, 120, 65, 5))

    origin_options = {f"{h['id']} — {h['name']}": h for h in DISPATCH_HUBS}
    selected_origin = st.selectbox(
        "Ambulance Dispatch Origin", list(origin_options), index=0
    )

    hospital_options = {f"{h['id']} — {h['name']}": h for h in HOSPITALS}
    default_hosp_idx = next(
        (i for i, k in enumerate(hospital_options) if k.startswith("HOSP-01")), 0
    )
    selected_hospital = st.selectbox(
        "Destination Hospital", list(hospital_options), index=default_hosp_idx
    )
    allow_failover = st.checkbox("Enable hospital failover", value=True)

    overrides: dict[str, float] = {}
    with st.expander("Per-underpass manual water-level overrides"):
        st.caption("Enable an override to replace that sensor's rainfall-calibrated depth.")
        for up in UNDERPASSES:
            enabled = st.checkbox(
                f"Override {up['underpass_id']}",
                key=f"override_enabled_{up['underpass_id']}",
            )
            depth = st.slider(
                f"{up['underpass_id']} depth (cm)",
                min_value=0,
                max_value=100,
                value=0,
                key=f"override_depth_{up['underpass_id']}",
                disabled=not enabled,
            )
            if enabled:
                overrides[up["underpass_id"]] = float(depth)

    st.divider()
    st.header("🗺️ 2. Map Layers")
    show_flood_layer = st.checkbox("Flood & Safe Ambulance Routing", value=True)
    show_safety_layer = st.checkbox(
        "Pedestrian Safety Audit (Bus Stops)", value=len(safety_stops) > 0
    )
    show_pothole_layer = st.checkbox(
        "Vision Road Audit (Potholes)", value=pothole_data is not None
    )

    st.divider()
    st.subheader("Module Status")
    st.markdown(
        f"- **Flood Routing:** 🟢 Live (`flood_routing.py`)\n"
        f"- **Pedestrian Audit:** {'🟢 Live (`safety_results.json`)' if safety_stops else '🟡 Not found'}\n"
        f"- **Vision Road Audit:** {'🟢 Live (`pothole_output.json`)' if pothole_data else '🟡 Awaiting pothole output'}"
    )

# --- Run Flood Simulation ---
result, sensors = router.simulate_rainfall(
    rainfall_mm,
    origin=origin_options[selected_origin],
    destination=hospital_options[selected_hospital],
    overrides=overrides,
    allow_hospital_failover=allow_failover,
)

status_label = {
    "NORMAL_CLEAR": "NORMAL CLEAR",
    "SAFE_REROUTED": "SAFE REROUTED",
    "HOSPITAL_FAILOVER": "HOSPITAL FAILOVER",
    "NO_SAFE_PATH": "NO SAFE PATH",
}[result.route_status]

avg_before = (
    sum(float(s.get("before_score", 0)) for s in safety_stops) / len(safety_stops)
    if safety_stops
    else 0.0
)
avg_after = (
    sum(float(s.get("after_score", 0)) for s in safety_stops) / len(safety_stops)
    if safety_stops
    else 0.0
)

st.markdown(
    '<div class="rhg-section"><span class="rhg-bar"></span>'
    "<h2>Live Operations Snapshot</h2></div>",
    unsafe_allow_html=True,
)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Route Status", status_label)
k2.metric(
    "Safe ETA",
    f"{result.eta_minutes:.1f} min",
    delta=f"{result.detour_delta_minutes:+.1f} min vs dry",
)
k3.metric("Closed Underpasses (≥30 cm)", f"{len(result.blocked_underpasses)} / 5")
k4.metric(
    "Avg Bus Stop Safety",
    f"{avg_before:.0f} / 100" if safety_stops else "N/A",
    delta=f"+{avg_after - avg_before:.0f} projected" if safety_stops else None,
)

# --- Unified Interactive Folium Map ---
map_center = [
    (result.origin["lat"] + result.destination["lat"]) / 2,
    (result.origin["lon"] + result.destination["lon"]) / 2,
]
unified_map = folium.Map(location=map_center, zoom_start=13, control_scale=True)

if show_flood_layer:
    if result.path_coords:
        folium.PolyLine(
            result.path_coords,
            color="#16a34a",
            weight=6,
            tooltip="Safe ambulance route",
        ).add_to(unified_map)
    if result.is_rerouted and result.baseline_coords:
        folium.PolyLine(
            result.baseline_coords,
            color="#dc2626",
            weight=4,
            dash_array="8, 8",
            tooltip="Dry baseline route — avoided during flooding",
        ).add_to(unified_map)

    for sensor in sensors:
        color = {"CLOSED": "#dc2626", "CAUTION": "#f97316", "CLEAR": "#16a34a"}[
            sensor.status
        ]
        if sensor.status == "CLOSED":
            folium.Circle(
                [sensor.lat, sensor.lon],
                radius=sensor.block_radius_m,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.12,
                tooltip=f"{sensor.underpass_id} closure zone",
            ).add_to(unified_map)
        popup_html = (
            f"<b>{sensor.underpass_id}: {sensor.name}</b><br>"
            f"Depth: {sensor.water_depth_cm:.1f} cm<br>"
            f"Status: {sensor.status}"
        )
        folium.CircleMarker(
            [sensor.lat, sensor.lon],
            radius=7,
            color=color,
            fill=True,
            fill_color=color,
            popup=folium.Popup(popup_html, max_width=320),
        ).add_to(unified_map)

    folium.Marker(
        [result.origin["lat"], result.origin["lon"]],
        tooltip=f"Ambulance: {result.origin['name']}",
        icon=folium.Icon(color="blue", icon="ambulance", prefix="fa"),
    ).add_to(unified_map)

    for hospital in HOSPITALS:
        folium.Marker(
            [hospital["lat"], hospital["lon"]],
            tooltip=f"{hospital['id']}: {hospital['name']}",
            icon=folium.Icon(
                color="red" if hospital["id"] == result.destination["id"] else "green",
                icon="plus-square",
                prefix="fa",
            ),
        ).add_to(unified_map)

if show_safety_layer and safety_stops:
    for stop in safety_stops:
        if "lat" in stop and "lon" in stop:
            before_s = stop.get("before_score", "N/A")
            after_s = stop.get("after_score", "N/A")
            veh = stop.get("activity", {}).get("vehicle_count", "N/A")
            pin_color = (
                "green"
                if isinstance(before_s, (int, float)) and before_s >= 70
                else ("orange" if isinstance(before_s, (int, float)) and before_s >= 50 else "purple")
            )
            popup_stop = (
                f"<b>{stop.get('name', stop.get('id', 'Bus Stop'))}</b><br>"
                f"Safety Score: <b>{before_s}</b> → <b>{after_s}</b> / 100<br>"
                f"Brightness: {stop.get('brightness_proxy', 'N/A')}<br>"
                f"Detected Vehicles (YOLOv8): {veh}"
            )
            folium.Marker(
                [float(stop["lat"]), float(stop["lon"])],
                tooltip=f"{stop.get('name')} (Score: {before_s}→{after_s})",
                popup=folium.Popup(popup_stop, max_width=300),
                icon=folium.Icon(color=pin_color, icon="bus", prefix="fa"),
            ).add_to(unified_map)

if show_pothole_layer and pothole_data:
    for item in pothole_records(pothole_data):
        if "lat" not in item or "lon" not in item:
            continue
        severity = str(item.get("severity", "LOW")).upper()
        icon_color = POTHOLE_SEVERITY_COLORS.get(severity, "gray")
        popup_pothole = (
            f"<b>{item.get('road_name', 'Road Segment')}</b><br>"
            f"Priority Score: <b>{item.get('priority_score', 'N/A')}</b> / 100<br>"
            f"Severity: <b>{severity}</b><br>"
            f"Detected Anomalies: {item.get('detected_anomalies', 'N/A')}<br>"
            f"Surface Damage: {item.get('surface_damage_pct', 'N/A')}%<br>"
            f"<i>{item.get('recommended_action', '')}</i>"
        )
        folium.Marker(
            [float(item["lat"]), float(item["lon"])],
            tooltip=(
                f"{item.get('road_name', 'Road Segment')} — "
                f"{severity} ({item.get('priority_score', 'N/A')}/100)"
            ),
            popup=folium.Popup(popup_pothole, max_width=340),
            icon=folium.Icon(
                color=icon_color, icon="exclamation-triangle", prefix="fa"
            ),
        ).add_to(unified_map)

st.markdown(
    '<div class="rhg-section"><span class="rhg-bar"></span>'
    "<h2>Unified Karachi Corridor Map</h2></div>",
    unsafe_allow_html=True,
)
st_folium(unified_map, height=520, use_container_width=True, returned_objects=[])

# --- Module Tabs ---
tab1, tab2, tab3 = st.tabs(
    [
        "🌊 Flood & Underpass Telemetry",
        "🚶‍♀️ Pedestrian Safety Audit (Before vs. After)",
        "🕳️ Vision Road Audit (Potholes)",
    ]
)

with tab1:
    telemetry = []
    for sensor in sensors:
        if sensor.status == "CLOSED":
            routing_weight = "Infinity (closed)"
        elif sensor.status == "CAUTION":
            routing_weight = (
                f"{1 + 1.5 * sensor.water_depth_cm / router.threshold_cm:.2f}x travel time"
            )
        else:
            routing_weight = "Base travel time"
        telemetry.append(
            {
                "Underpass": sensor.underpass_id,
                "Name": sensor.name,
                "Water Depth (cm)": sensor.water_depth_cm,
                "30 cm Threshold": router.threshold_cm,
                "Status": sensor.status,
                "Routing Weight": routing_weight,
            }
        )
    st.dataframe(pd.DataFrame(telemetry), hide_index=True, use_container_width=True)

with tab2:
    if safety_stops:
        stop_labels = {
            f"{s.get('id', idx+1)} — {s.get('name', 'Bus Stop')}": s
            for idx, s in enumerate(safety_stops)
        }
        chosen_label = st.selectbox("Select Bus Stop for Detailed Audit", list(stop_labels))
        stop = stop_labels[chosen_label]

        c_left, c_right = st.columns([1, 1.2])
        with c_left:
            img_raw = stop.get("image")
            if img_raw:
                img_path = resolve_image_path(str(img_raw))
                if img_path:
                    st.image(
                        str(img_path),
                        caption=f"{stop.get('name')} ({img_raw})",
                        use_container_width=True,
                    )
                else:
                    st.caption(f"Image path: `{img_raw}` (file not found locally)")

        with c_right:
            b_score = stop.get("before_score", 0)
            a_score = stop.get("after_score", 0)
            activity = stop.get("activity", {})
            counts = activity.get("object_counts", {})

            m1, m2, m3 = st.columns(3)
            m1.metric("Before Score", f"{b_score} / 100")
            m2.metric("Projected After Score", f"{a_score} / 100", delta=f"+{a_score - b_score}")
            m3.metric("Brightness Proxy", f"{stop.get('brightness_proxy', 'N/A')}")

            st.markdown(
                f"**Crosswalk / Overpass:** Zebra Crossing = `{stop.get('has_zebra_crossing')}` • "
                f"Pedestrian Overpass = `{stop.get('has_pedestrian_overpass')}`"
            )
            st.markdown(
                f"**YOLOv8 Detections ({activity.get('detection_model', 'yolov8n')}):** "
                f"Vehicles = **{activity.get('vehicle_count', 0)}**, "
                f"Persons = **{counts.get('person', 0)}**, "
                f"Cars = **{counts.get('car', 0)}**, "
                f"Bus = **{counts.get('bus', 0)}**, "
                f"Truck = **{counts.get('truck', 0)}**, "
                f"Motorcycle = **{counts.get('motorcycle', 0)}**"
            )

            recs = stop.get("recommendations", [])
            if recs:
                st.markdown("**Recommended Interventions:**")
                for r in recs:
                    st.markdown(f"- {r}")

        st.divider()
        st.markdown(
            '<div class="rhg-section"><span class="rhg-bar"></span>'
            "<h2>All Audited Bus Stops Summary</h2></div>",
            unsafe_allow_html=True,
        )
        summary_rows = []
        for s in safety_stops:
            act = s.get("activity", {})
            obj_c = act.get("object_counts", {})
            summary_rows.append(
                {
                    "ID": s.get("id"),
                    "Bus Stop": s.get("name"),
                    "Before Score": s.get("before_score"),
                    "After Score": s.get("after_score"),
                    "Brightness": s.get("brightness_proxy"),
                    "Vehicles": act.get("vehicle_count"),
                    "Persons": obj_c.get("person"),
                    "Recommendations": " | ".join(s.get("recommendations", [])),
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
    else:
        st.info("No bus stop safety audit JSON found yet.")

with tab3:
    potholes = pothole_records(pothole_data) if pothole_data else []
    if potholes:
        ordered = sorted(
            potholes,
            key=lambda it: (-float(it.get("priority_score", 0) or 0), str(it.get("id", ""))),
        )
        segment_labels = {
            f"{it.get('id', idx)} — {it.get('road_name', 'Road Segment')} "
            f"(Priority {it.get('priority_score', 'N/A')})": it
            for idx, it in enumerate(ordered, start=1)
        }
        chosen_segment = st.selectbox(
            "Select Road Segment for Detailed Pothole Audit", list(segment_labels)
        )
        segment = segment_labels[chosen_segment]

        c_left, c_right = st.columns(2)
        with c_left:
            original_path = resolve_image_path(str(segment.get("image", "")))
            if original_path:
                st.image(
                    str(original_path),
                    caption=f"Original — {segment.get('road_name')}",
                    use_container_width=True,
                )
            else:
                st.caption(f"Original image not found: `{segment.get('image', '')}`")
        with c_right:
            annotated_path = resolve_image_path(
                str(segment.get("annotated_image", ""))
            )
            if annotated_path:
                st.image(
                    str(annotated_path),
                    caption=f"Annotated detection — {segment.get('road_name')}",
                    use_container_width=True,
                )
            else:
                st.caption(
                    f"Annotated image not found: `{segment.get('annotated_image', '')}`"
                )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Priority Score", f"{segment.get('priority_score', 'N/A')} / 100")
        m2.metric("Severity", str(segment.get("severity", "N/A")))
        m3.metric("Surface Damage", f"{segment.get('surface_damage_pct', 'N/A')}%")
        m4.metric("Detected Anomalies", f"{segment.get('detected_anomalies', 'N/A')}")
        m5.metric(
            "Traffic Exposure", f"{segment.get('traffic_exposure_count', 'N/A')}"
        )

        st.markdown(
            f"**Recommended Action:** {segment.get('recommended_action', 'N/A')}"
        )

        st.divider()
        st.markdown(
            '<div class="rhg-section"><span class="rhg-bar"></span>'
            "<h2>All Audited Road Segments Summary</h2></div>",
            unsafe_allow_html=True,
        )
        summary_rows = [
            {
                "ID": it.get("id"),
                "Road Segment": it.get("road_name"),
                "Priority Score": it.get("priority_score"),
                "Severity": it.get("severity"),
                "Surface Damage %": it.get("surface_damage_pct"),
                "Anomalies": it.get("detected_anomalies"),
                "Traffic Exposure": it.get("traffic_exposure_count"),
                "Recommended Action": it.get("recommended_action"),
            }
            for it in ordered
        ]
        st.dataframe(
            pd.DataFrame(summary_rows), hide_index=True, use_container_width=True
        )
    else:
        st.info(
            "Awaiting Vision Road Audit output (`outputs/pothole_output.json`). "
            "Once added, detected potholes and repair priorities will appear here automatically."
        )
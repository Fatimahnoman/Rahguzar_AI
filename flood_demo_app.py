"""Interactive Streamlit demo for the Rahguzar AI flood-routing engine."""

from __future__ import annotations

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from flood_routing import (
    DISPATCH_HUBS,
    FloodRouter,
)
from scripts.fetch_osm_data import HOSPITALS
from scripts.generate_flood_data import SCENARIOS, UNDERPASSES


@st.cache_resource
def load_router() -> FloodRouter:
    return FloodRouter()


st.set_page_config(
    page_title="Rahguzar AI | Flood Routing",
    page_icon="🌧️",
    layout="wide",
)

router = load_router()
scenario_values = dict(SCENARIOS)

st.title("Rahguzar AI — Flood & Safe Ambulance Routing Engine")
st.markdown(
    "**Rule: Water Depth >= 30 cm -> Road CLOSED (Infinity Weight)**  \n"
    "Offline-first flood routing across the Shahrah-e-Faisal emergency corridor, Karachi."
)

with st.sidebar:
    st.header("Simulation controls")
    simulation_mode = st.radio(
        "Simulation mode",
        ("Preset Monsoon Scenario", "Interactive Rainfall Slider"),
    )
    if simulation_mode == "Preset Monsoon Scenario":
        scenario = st.selectbox("Monsoon scenario", [name for name, _ in SCENARIOS], index=3)
        rainfall_mm = scenario_values[scenario]
        st.caption(f"Scenario rainfall: {rainfall_mm:.0f} mm")
    else:
        rainfall_mm = st.slider("Monsoon rainfall (mm)", 0, 120, 65, 5)
        scenario = None

    origin_options = {
        f"{hub['id']} — {hub['name']}": hub for hub in DISPATCH_HUBS
    }
    selected_origin = st.selectbox(
        "Ambulance dispatch origin",
        list(origin_options),
        index=0,
    )
    hospital_options = {f"{hospital['id']} — {hospital['name']}": hospital for hospital in HOSPITALS}
    default_hospital = next(
        index
        for index, key in enumerate(hospital_options)
        if key.startswith("HOSP-01")
    )
    selected_hospital = st.selectbox(
        "Destination hospital",
        list(hospital_options),
        index=default_hospital,
    )
    allow_failover = st.checkbox("Enable hospital failover", value=True)

    overrides: dict[str, float] = {}
    with st.expander("Per-underpass manual water-level overrides"):
        st.caption("Enable an override to replace that sensor's rainfall-calibrated depth.")
        for underpass in UNDERPASSES:
            enabled = st.checkbox(
                f"Override {underpass['underpass_id']}",
                key=f"override_enabled_{underpass['underpass_id']}",
            )
            depth = st.slider(
                f"{underpass['underpass_id']} depth (cm)",
                min_value=0,
                max_value=100,
                value=0,
                key=f"override_depth_{underpass['underpass_id']}",
                disabled=not enabled,
            )
            if enabled:
                overrides[underpass["underpass_id"]] = float(depth)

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
metrics = st.columns(4)
metrics[0].metric("Route Status", status_label)
metrics[1].metric(
    "Safe ETA",
    f"{result.eta_minutes:.1f} min",
    delta=f"{result.detour_delta_minutes:+.1f} min vs dry",
)
metrics[2].metric("Safe Distance", f"{result.distance_km:.2f} km")
metrics[3].metric("Closed Underpasses", f"{len(result.blocked_underpasses)} / 5")

map_center = [
    (result.origin["lat"] + result.destination["lat"]) / 2,
    (result.origin["lon"] + result.destination["lon"]) / 2,
]
route_map = folium.Map(location=map_center, zoom_start=13, control_scale=True)
if result.path_coords:
    folium.PolyLine(
        result.path_coords,
        color="#16a34a",
        weight=6,
        tooltip="Safe ambulance route",
    ).add_to(route_map)
if result.is_rerouted and result.baseline_coords:
    folium.PolyLine(
        result.baseline_coords,
        color="#dc2626",
        weight=4,
        dash_array="8, 8",
        tooltip="Dry baseline route — avoided during flooding",
    ).add_to(route_map)

for sensor in sensors:
    color = {
        "CLOSED": "#dc2626",
        "CAUTION": "#f97316",
        "CLEAR": "#16a34a",
    }[sensor.status]
    if sensor.status == "CLOSED":
        folium.Circle(
            [sensor.lat, sensor.lon],
            radius=sensor.block_radius_m,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.12,
            tooltip=f"{sensor.underpass_id} closure zone",
        ).add_to(route_map)
    popup = (
        f"<b>{sensor.underpass_id}: {sensor.name}</b><br>"
        f"Depth: {sensor.water_depth_cm:.1f} cm<br>"
        f"Status: {sensor.status}"
    )
    if sensor.status == "CAUTION":
        popup += (
            f"<br>Travel-time multiplier: "
            f"{1 + 1.5 * sensor.water_depth_cm / router.threshold_cm:.2f}x"
        )
    elif sensor.status == "CLOSED":
        popup += "<br>Routing weight: Infinity"
    folium.CircleMarker(
        [sensor.lat, sensor.lon],
        radius=7,
        color=color,
        fill=True,
        fill_color=color,
        popup=folium.Popup(popup, max_width=320),
    ).add_to(route_map)

folium.Marker(
    [result.origin["lat"], result.origin["lon"]],
    tooltip=f"Ambulance: {result.origin['name']}",
    icon=folium.Icon(color="blue", icon="ambulance", prefix="fa"),
).add_to(route_map)
for hospital in HOSPITALS:
    folium.Marker(
        [hospital["lat"], hospital["lon"]],
        tooltip=f"{hospital['id']}: {hospital['name']}",
        icon=folium.Icon(
            color="red" if hospital["id"] == result.destination["id"] else "green",
            icon="plus-square",
            prefix="fa",
        ),
    ).add_to(route_map)

st.subheader("Karachi emergency corridor")
st_folium(route_map, height=540, use_container_width=True, returned_objects=[])

st.subheader("Underpass sensor telemetry")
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
st.dataframe(pd.DataFrame(telemetry), hide_index=True)

if st.button("Export JSON / GeoJSON artifacts", type="primary"):
    artifacts = router.export_outputs(result, sensors)
    st.success(
        "Exported integration JSON, route GeoJSON, and standalone preview map: "
        + ", ".join(str(path) for path in artifacts.values())
    )


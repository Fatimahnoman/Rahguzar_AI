"""Rahguzar AI — 3D Digital Twin Command Center (frontend)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folium
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components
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
SEVERITY_COLOR = {
    "CRITICAL": [239, 68, 68, 220],
    "HIGH": [245, 158, 11, 220],
    "MODERATE": [59, 130, 246, 220],
    "LOW": [16, 185, 129, 220],
}
STATUS_COLOR = {
    "CLOSED": [239, 68, 68, 230],
    "CAUTION": [245, 158, 11, 230],
    "CLEAR": [16, 185, 129, 230],
}

st.set_page_config(
    page_title="Rahguzar AI | Digital Twin Command Center",
    page_icon="🚨",
    layout="wide",
)

st.html(
    """
<style>
.stApp {
  background:
    radial-gradient(1200px 500px at 15% -10%, rgba(34,211,238,0.10), transparent 60%),
    radial-gradient(900px 400px at 90% 0%, rgba(16,185,129,0.08), transparent 60%),
    #070D17;
}
#MainMenu, header, footer {visibility: hidden;}
.block-container {padding: 0.25rem 0.6rem 0.4rem 0.6rem; max-width: 100%; overflow-x: hidden;}
[data-testid="stMainBlockContainer"] {padding-top: 0.2rem;}
section.main > div {padding-bottom: 0;}
div[data-testid="stVerticalBlock"] {gap: 0.55rem;}
.glass-panel {background: rgba(10,16,28,0.82); border:1px solid rgba(148,163,184,0.20); backdrop-filter: blur(14px); border-radius: 16px; box-shadow: 0 10px 30px rgba(0,0,0,.35);}
/* prevent top mode tab clipping */
div[data-testid="stSegmentedControl"] {width: 100% !important; overflow: visible !important;}
div[data-testid="stSegmentedControl"] > div {flex-wrap: wrap !important; gap: 0.25rem !important;}
div[data-testid="stSegmentedControl"] button {white-space: normal !important; font-size: 0.72rem !important; line-height: 1.15 !important; padding: 0.35rem 0.55rem !important; min-width: 0 !important; flex: 1 1 180px !important; height: auto !important;}

.hero {
  background: linear-gradient(135deg, rgba(15,23,42,0.78), rgba(8,47,73,0.35));
  border: 1px solid rgba(34,211,238,0.20);
  box-shadow: 0 10px 35px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.06);
  backdrop-filter: blur(10px);
  border-radius: 18px;
  padding: 14px 18px;
  margin-bottom: 8px;
}
.hero-title {font-size: 1.7rem; font-weight: 800; letter-spacing: .04em; color: #ECFEFF; margin:0;}
.hero-sub {font-size: .84rem; color: #93A7BD; margin-top:2px;}
.badge {display:inline-block; padding:3px 10px; border-radius:999px; font-size:.72rem; font-weight:700; letter-spacing:.04em;}
.badge-live {background: rgba(16,185,129,.15); color:#34D399; border:1px solid rgba(16,185,129,.45);}
.badge-off {background: rgba(245,158,11,.15); color:#FBBF24; border:1px solid rgba(245,158,11,.45);}
.panel-title {font-size:.74rem; font-weight:800; letter-spacing:.12em; color:#7DD3FC; text-transform:uppercase; margin: 2px 0 8px 0;}
.kpi-box {text-align:center; padding:10px 6px; border-radius:14px; background:rgba(15,23,42,.62); border:1px solid rgba(148,163,184,.20); box-shadow:0 6px 18px rgba(0,0,0,.25);} 
.kpi-v {font-size:1.25rem; font-weight:800; color:#F8FAFC;}
.kpi-l {font-size:.66rem; color:#93A7BD; text-transform:uppercase; letter-spacing:.06em;}
div[data-testid="stMetric"]{background: rgba(15,23,42,0.62); border: 1px solid rgba(148,163,184,0.20); border-radius: 14px; padding: 10px 14px; box-shadow: 0 6px 18px rgba(0,0,0,.25);} 
div[data-testid="stMetricLabel"]{color:#93A7BD;}
div[data-testid="stMetricValue"]{color:#F1F5F9;}
.small-note {color:#93A7BD; font-size:0.78rem;}
/* prevent nav clipping */
div[data-testid="stSegmentedControl"] {width:100%;}
div[data-testid="stSegmentedControl"] button {white-space:normal !important; line-height:1.15; font-size:0.72rem; padding:0.35rem 0.5rem;}
div[data-testid="stColumn"] {min-width:0;}
</style>
"""
)


def load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def resolve_image_path(image_name: str | None) -> Path | None:
    if not image_name:
        return None
    raw = Path(str(image_name))
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend([ROOT / raw, DATA_DIR / raw, OUTPUTS_DIR / raw])
    if raw.suffix == "":
        for ext in IMAGE_EXTENSIONS:
            candidates.extend(
                [
                    ROOT / f"{image_name}{ext}",
                    DATA_DIR / f"{image_name}{ext}",
                    OUTPUTS_DIR / f"{image_name}{ext}",
                ]
            )
    name = raw.name
    for directory in BUS_STOP_DIRS:
        candidates.append(directory / name)
        if raw.suffix == "":
            for ext in IMAGE_EXTENSIONS:
                candidates.append(directory / f"{image_name}{ext}")
    for directory in (DATA_DIR / "potholes", OUTPUTS_DIR / "pothole_annotated"):
        candidates.append(directory / name)
        if raw.suffix == "":
            for ext in IMAGE_EXTENSIONS:
                candidates.append(directory / f"{image_name}{ext}")
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


def pothole_records(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        records = data.get("potholes", [])
        if isinstance(records, list):
            return [item for item in records if isinstance(item, dict)]
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


@st.cache_resource
def load_router() -> FloodRouter:
    return FloodRouter()


def _path_to_lonlat(coords: list[list[float]]) -> list[list[float]]:
    # backend coords are [lat, lon]
    return [[float(lon), float(lat)] for lat, lon in coords]


def _build_repair_order(potholes: list[dict[str, Any]], result: dict[str, Any]) -> str:
    lines = [
        "RAHGUZAR AI - MUNICIPAL REPAIR ORDER (DATA EXPORT)",
        "=" * 58,
        f"Corridor: {result.get('corridor', 'Shahrah-e-Faisal Corridor')}",
        f"Scenario: {result.get('scenario_name')} | Rainfall: {result.get('rainfall_mm')} mm",
        f"Route status: {result.get('route_status')}",
        "",
        "POTHOLE / ROAD SEGMENT PRIORITIES (from backend output):",
    ]
    ordered = sorted(potholes, key=lambda x: (-float(x.get('priority_score', 0) or 0), str(x.get('id',''))))
    for item in ordered:
        lines.append(
            f"- {item.get('id')} {item.get('road_name')}: priority={item.get('priority_score')}, "
            f"severity={item.get('severity')}, damage={item.get('surface_damage_pct')}%, "
            f"anomalies={item.get('detected_anomalies')}, action={item.get('recommended_action')}"
        )
    if not ordered:
        lines.append("- No pothole output available.")
    lines.append("")
    lines.append("Generated from real Rahguzar AI outputs.")
    return "\n".join(lines)


router = load_router()
scenario_values = dict(SCENARIOS)
safety_stops = load_json_safe(SAFETY_RESULTS_PATH) or []
pothole_data = load_json_safe(POTHOLE_OUTPUT_PATH)
potholes = pothole_records(pothole_data)
if not isinstance(safety_stops, list):
    safety_stops = []

# session defaults
ss = st.session_state
ss.setdefault("sim_mode", "Preset Monsoon Scenario")
ss.setdefault("scenario_name", "heavy_monsoon")
ss.setdefault("rainfall_mm", 65)
ss.setdefault("origin_id", DISPATCH_HUBS[0]["id"])
ss.setdefault("destination_id", HOSPITALS[0]["id"])
ss.setdefault("allow_failover", True)
ss.setdefault("view_3d", True)
ss.setdefault("active_module", "FLOOD & AMBULANCE ROUTING")
ss.setdefault("auto_demo", False)
ss.setdefault("demo_step", 0)
ss.setdefault("overrides", {})

# Header
st.markdown(
    """
<div class="hero">
  <div class="hero-title">RAHGÚZAR AI</div>
  <div class="hero-sub">Karachi Urban Mobility &amp; Emergency Resilience Twin • Shahrah-e-Faisal Corridor</div>
</div>
""",
    unsafe_allow_html=True,
)


# Compact controls (real backend wiring preserved)
c_mode, c_view, c_demo, c_rain = st.columns([3.2, 0.6, 0.6, 0.7], vertical_alignment="center")
with c_mode:
    ss.active_module = st.segmented_control(
        "Command mode",
        options=["FLOOD & AMBULANCE ROUTING", "PEDESTRIAN BUS STOP SAFETY AUDIT", "VISION ROAD AUDIT (POTHOLES)"],
        default=ss.active_module,
        label_visibility="collapsed",
    )
with c_view:
    ss.view_3d = st.toggle("2D/3D Tilt", value=ss.view_3d)
with c_demo:
    ss.auto_demo = st.toggle("Auto-Demo", value=ss.auto_demo)
with c_rain:
    st.markdown(f'<span class="small-note">Rainfall: <b style="color:#67E8F9">{ss.rainfall_mm} mm</b></span>', unsafe_allow_html=True)

ctrl1, ctrl2, ctrl3, ctrl4, ctrl5, ctrl6 = st.columns([1.2, 1.2, 0.9, 1.2, 1.0, 1.0], vertical_alignment="bottom")
origin_options = {hub["id"]: hub for hub in DISPATCH_HUBS}
hospital_options = {h["id"]: h for h in HOSPITALS}
with ctrl1:
    ss.origin_id = st.selectbox("Origin", options=list(origin_options.keys()), format_func=lambda x: origin_options[x]["name"], index=list(origin_options.keys()).index(ss.origin_id) if ss.origin_id in origin_options else 0)
with ctrl2:
    ss.destination_id = st.selectbox("Destination", options=list(hospital_options.keys()), format_func=lambda x: hospital_options[x]["name"], index=list(hospital_options.keys()).index(ss.destination_id) if ss.destination_id in hospital_options else 0)
with ctrl3:
    ss.allow_failover = st.toggle("Hospital Failover", value=ss.allow_failover)
with ctrl4:
    ss.sim_mode = st.selectbox("Scenario mode", ["Preset Monsoon Scenario", "Interactive Rainfall Slider"], index=0 if ss.sim_mode=="Preset Monsoon Scenario" else 1)
with ctrl5:
    if ss.sim_mode == "Preset Monsoon Scenario":
        names = [name for name, _ in SCENARIOS]
        ss.scenario_name = st.selectbox("Scenario", names, index=names.index(ss.scenario_name) if ss.scenario_name in names else 3)
        ss.rainfall_mm = int(scenario_values[ss.scenario_name])
    else:
        ss.rainfall_mm = int(st.slider("Rainfall (mm)", 0, 120, int(ss.rainfall_mm), 1))
with ctrl6:
    b1,b2,b3 = st.columns(3)
    if b1.button("0 cm", width="stretch"):
        ss.scenario_name="dry_normal"; ss.rainfall_mm=0; ss.sim_mode="Preset Monsoon Scenario"; st.rerun()
    if b2.button("22 cm", width="stretch"):
        ss.sim_mode="Interactive Rainfall Slider"; ss.rainfall_mm=26; st.rerun()
    if b3.button("36 cm", width="stretch"):
        ss.sim_mode="Interactive Rainfall Slider"; ss.rainfall_mm=42; st.rerun()

with st.expander("Manual underpass water-level overrides", expanded=False):
    new_overrides = {}
    cols = st.columns(5)
    for i, up in enumerate(UNDERPASSES):
        with cols[i % 5]:
            enabled = st.checkbox(up["underpass_id"], key=f"en_{up['underpass_id']}", value=up["underpass_id"] in ss.overrides)
            val = st.slider(f"{up['underpass_id']} cm", 0, 120, int(ss.overrides.get(up["underpass_id"], 0)), key=f"ov_{up['underpass_id']}")
            if enabled:
                new_overrides[up["underpass_id"]] = float(val)
    ss.overrides = new_overrides

origin = origin_options.get(ss.origin_id, DISPATCH_HUBS[0])
destination = hospital_options.get(ss.destination_id, HOSPITALS[0])

# Real backend computation (untouched)
result, sensors = router.simulate_rainfall(
    float(ss.rainfall_mm),
    origin=origin,
    destination=destination,
    overrides=ss.overrides,
    allow_hospital_failover=bool(ss.allow_failover),
)

# Derived real metrics
avg_before = (sum(float(s.get("before_score", 0)) for s in safety_stops) / len(safety_stops)) if safety_stops else 0.0
avg_after = (sum(float(s.get("after_score", 0)) for s in safety_stops) / len(safety_stops)) if safety_stops else 0.0
critical_hazards = len(result.blocked_underpasses) + sum(1 for p in potholes if str(p.get("severity", "")).upper() == "CRITICAL")
corridor_surveyed = float(result.distance_km) if result.distance_km else float(result.baseline_distance_km)
eta_saved = max(0.0, -float(result.detour_delta_minutes))
eta_saved_label = f"{eta_saved:.1f}" if eta_saved > 0 else "0.0"
ambulance_status_pct = 100 if result.route_status in {"NORMAL_CLEAR", "SAFE_REROUTED"} else (50 if result.route_status == "HOSPITAL_FAILOVER" else 0)

route_coords = result.path_coords or result.baseline_coords or []
route_lonlat = _path_to_lonlat(route_coords)
baseline_lonlat = _path_to_lonlat(result.baseline_coords or [])
if route_coords:
    max_step = max(0, len(route_coords) - 1)
    ss.demo_step = min(int(ss.demo_step), max_step)
    amb_lat, amb_lon = route_coords[ss.demo_step]
else:
    max_step = 0
    ss.demo_step = 0
    amb_lat, amb_lon = result.origin["lat"], result.origin["lon"]

selected_pothole = sorted(potholes, key=lambda x: (-float(x.get('priority_score', 0) or 0), str(x.get('id',''))))[0] if potholes else None
selected_stop = safety_stops[0] if safety_stops else None
pothole_img_b64 = ""
if selected_pothole:
    ann = resolve_image_path(str(selected_pothole.get("annotated_image", "")))
    if ann:
        pothole_img_b64 = __import__('base64').b64encode(Path(ann).read_bytes()).decode()


# Prepare potholes with base64 for live JS early-warning sync
pothole_payload = []
for x in potholes:
    if "lat" not in x or "lon" not in x:
        continue
    img_b64 = ""
    ann = resolve_image_path(str(x.get("annotated_image", "")))
    if ann and Path(ann).exists():
        try:
            img_b64 = __import__('base64').b64encode(Path(ann).read_bytes()).decode()
        except Exception:
            img_b64 = ""
    pothole_payload.append({
        "id": x.get("id",""),
        "name": x.get("road_name", x.get("id","Pothole")),
        "lat": float(x["lat"]), "lon": float(x["lon"]),
        "severity": str(x.get("severity","LOW")).upper(),
        "priority": x.get("priority_score", "N/A"),
        "damage_pct": x.get("surface_damage_pct", "N/A"),
        "depth": x.get("depth_estimate_cm", x.get("depth_cm","N/A")),
        "action": x.get("recommended_action","N/A"),
        "image_b64": img_b64,
    })

map_payload = {
    "route": route_lonlat, "baseline": baseline_lonlat,
    "ambulance": {"lat": amb_lat, "lon": amb_lon},
    "destination": {"lat": result.destination["lat"], "lon": result.destination["lon"], "name": result.destination["name"]},
    "origin": {"lat": result.origin["lat"], "lon": result.origin["lon"], "name": result.origin["name"]},
    "underpasses": [{"id": s.underpass_id, "name": s.name, "lat": s.lat, "lon": s.lon, "depth_cm": s.water_depth_cm, "status": s.status, "radius_m": s.block_radius_m} for s in sensors],
    "bus_stops": [{"name": x.get("name", x.get("id")), "lat": float(x["lat"]), "lon": float(x["lon"]), "before": x.get("before_score"), "after": x.get("after_score")} for x in safety_stops if "lat" in x and "lon" in x],
    "potholes": pothole_payload,
    "step": int(ss.demo_step), "view3d": bool(ss.view_3d), "auto_demo": bool(ss.auto_demo),
    "total_distance_km": float(result.distance_km), "total_eta_min": float(result.eta_minutes),
}
payload_json = json.dumps(map_payload)

status_color = '#34D399' if ss.allow_failover else '#FBBF24'
status_text = 'ACTIVE' if ss.allow_failover else 'OFF'
alert_cls = 'alert alert-red' if result.fallback_hospital_used or result.route_status=='NO_SAFE_PATH' else 'alert alert-green'
alert_text = ('JPMC/PRIMARY ACCESS BLOCKED → REROUTED TO ' + result.destination['name']).upper() if result.fallback_hospital_used else ('NO SAFE PATH — EMERGENCY HOLD' if result.route_status=='NO_SAFE_PATH' else 'ROUTE CLEAR — DISPATCH ACTIVE')
underpass_html = ''.join([f"<div style='margin-top:6px;font-size:11px;'><div class='row'><span>{s.underpass_id}</span><span style='color:{('#F87171' if s.status=='CLOSED' else ('#FBBF24' if s.status=='CAUTION' else '#34D399'))}'>{s.water_depth_cm:.1f} cm • {s.status}</span></div><div class='bar'><span style='width:{min(100, (s.water_depth_cm/60)*100):.0f}%;background:{('#EF4444' if s.status=='CLOSED' else ('#F59E0B' if s.status=='CAUTION' else '#10B981'))};'></span></div></div>" for s in sensors])
pothole_img_html = f'<div class="imgbox"><img src="data:image/jpeg;base64,{pothole_img_b64}" /></div>' if pothole_img_b64 else '<div class="imgbox" style="display:flex;align-items:center;justify-content:center;color:#93A7BD;font-size:12px;">No annotated image</div>'
sel_name = (selected_pothole or {}).get('road_name','N/A')
sel_sev = (selected_pothole or {}).get('severity','N/A')
sel_pri = (selected_pothole or {}).get('priority_score','N/A')
sel_action = (selected_pothole or {}).get('recommended_action','N/A')
stop_name = (selected_stop or {}).get('name','N/A')
stop_before = (selected_stop or {}).get('before_score','N/A')
stop_after = (selected_stop or {}).get('after_score','N/A')
mode_label = ss.active_module.replace(' (POTHOLES)','').title()
dest_name = result.destination['name']
origin_name = result.origin['name']

html = f"""<!DOCTYPE html>
<html><head>
<meta charset='utf-8'/><meta name='viewport' content='width=device-width, initial-scale=1'/>
<link href='https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css' rel='stylesheet' />
<script src='https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js'></script>
<style>
  html,body {{ margin:0; padding:0; background:#070D17; font-family: Inter, system-ui, sans-serif; overflow:hidden; }}
  #scene {{ position:absolute; inset:0; width:100%; height:100%; z-index:0; background: radial-gradient(ellipse at 50% 60%, #132033 0%, #070D17 70%); }}
  #map {{ position:absolute; inset:0; z-index:1; background:transparent; }}
  .glass {{ background: rgba(9, 15, 28, 0.84); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(56, 189, 248, 0.25); box-shadow:0 10px 30px rgba(0,0,0,.35); border-radius:14px; color:#E6EDF7; }}
  .panel-title {{ font-size:10px; font-weight:800; letter-spacing:.12em; color:#7DD3FC; text-transform:uppercase; margin-bottom:8px; }}
  .hud {{ position:absolute; top:12px; left:50%; transform:translateX(-50%); z-index:6; display:flex; gap:8px; align-items:center; padding:8px 12px; }}
  .hud button {{ background:rgba(16,185,129,.18); color:#A7F3D0; border:1px solid rgba(16,185,129,.45); border-radius:8px; padding:6px 10px; cursor:pointer; font-weight:700; font-size:12px; }}
  .hud label {{ color:#93A7BD; font-size:12px; }}
  .left-stack {{ position:absolute; top:12px; left:12px; bottom:12px; width:340px; z-index:6; display:flex; flex-direction:column; gap:12px; pointer-events:none; }}
  .left-stack > .glass {{ pointer-events:auto; }}
  .left-top {{ width:100%; padding:12px 14px; flex:0 0 auto; }}
  .left-bottom {{ width:100%; padding:12px 14px; flex:1 1 auto; min-height:120px; overflow:auto; }}
  .right-top {{ position:absolute; top:12px; right:12px; width:320px; z-index:6; padding:12px 14px; }}
  .right-mid {{ position:absolute; top:210px; right:12px; width:340px; z-index:6; padding:12px 14px; max-height:42%; overflow:auto; }}
  .right-bottom {{ position:absolute; bottom:12px; right:12px; width:320px; z-index:6; padding:12px 14px; }}
  .metric-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .metric {{ background:rgba(15,23,42,.65); border:1px solid rgba(148,163,184,.18); border-radius:10px; padding:10px 8px; text-align:center; }}
  .metric .v {{ font-size:20px; font-weight:800; color:#F8FAFC; line-height:1.1; }}
  .metric .l {{ font-size:10px; color:#93A7BD; text-transform:uppercase; letter-spacing:.05em; margin-top:4px; }}
  .alert {{ margin-top:8px; padding:8px 10px; border-radius:10px; font-size:12px; font-weight:700; }}
  .alert-red {{ background:rgba(239,68,68,.15); color:#FCA5A5; border:1px solid rgba(239,68,68,.4); }}
  .alert-green {{ background:rgba(16,185,129,.12); color:#86EFAC; border:1px solid rgba(16,185,129,.35); }}
  .row {{ display:flex; justify-content:space-between; gap:10px; font-size:12px; margin:4px 0; color:#CBD5E1; }}
  .bar {{ height:8px; border-radius:999px; background:#1f2937; overflow:hidden; margin-top:4px; }}
  .bar > span {{ display:block; height:100%; border-radius:999px; }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:10px; font-weight:700; margin-right:4px; margin-bottom:4px; }}
  .imgbox {{ width:100%; aspect-ratio:16/9; border-radius:10px; overflow:hidden; background:#0b1220; border:1px solid rgba(148,163,184,.2); margin-bottom:8px; }}
  .imgbox img {{ width:100%; height:100%; object-fit:cover; display:block; }}
  .pulse {{ animation: pulse 1.6s infinite; }}
  @keyframes pulse {{ 0% {{ box-shadow:0 0 0 0 rgba(239,68,68,.7); }} 70% {{ box-shadow:0 0 0 12px rgba(239,68,68,0); }} 100% {{ box-shadow:0 0 0 0 rgba(239,68,68,0); }} }}
</style></head>
<body>
<canvas id="scene"></canvas>
<div id="map"></div>
<div class="hud glass"><button id="playBtn">Pause</button><label>Speed</label><input id="speed" type="range" min="1" max="8" value="2"/><span id="speedVal">2x</span><span id="pos" style="margin-left:8px;color:#93A7BD;font-size:12px;"></span></div>
<div class="left-stack">
<div class="left-top glass">
  <div class="panel-title">Emergency Dispatch Status</div>
  <div class="row"><span>Origin</span><b style="color:#F8FAFC">{origin_name}</b></div>
  <div class="row"><span>Destination</span><b style="color:#F8FAFC">{dest_name}</b></div>
  <div class="row"><span>Rainfall / Scenario</span><b style="color:#67E8F9">{ss.rainfall_mm} mm / {result.scenario_name}</b></div>
  <div class="{alert_cls}">{alert_text}</div>
</div>
<div class="left-bottom glass">
  <div class="panel-title">Live Route Guidance &amp; Road-Ahead Tracker</div>
  <div class="row"><span>Next waypoint</span><b id="nextPt" style="color:#F8FAFC">—</b></div>
  <div class="row"><span>Remaining distance</span><b id="remDist" style="color:#67E8F9">{result.distance_km:.2f} km remaining</b></div>
  <div class="row"><span>Remaining ETA</span><b id="remEta" style="color:#34D399">{result.eta_minutes:.1f} min</b></div>
  <div class="row"><span>Status</span><b id="arriveStatus" style="color:#F8FAFC">En route</b></div>
  <div style="margin-top:8px;font-size:11px;color:#93A7BD;">Underpass water depths (live, UP-01–UP-05)</div>
  {underpass_html}
</div>
</div>
<div class="right-top glass">
  <div class="panel-title">Municipal Resilience Metrics</div>
  <div class="metric-grid">
    <div class="metric"><div class="v">{corridor_surveyed:.1f} km</div><div class="l">Corridor Surveyed</div></div>
    <div class="metric"><div class="v">{critical_hazards}</div><div class="l">Critical Hazards</div></div>
    <div class="metric"><div class="v">{eta_saved_label} min</div><div class="l">ETA Saved</div></div>
    <div class="metric"><div class="v">{ambulance_status_pct}%</div><div class="l">Ambulance Corridor</div></div>
  </div>
</div>
<div class="right-mid glass" id="visionCard">
  <div class="panel-title">AI Vision &amp; Safety Inspection</div>
  <div id="potholeWarn" class="alert alert-green" style="margin-top:0;margin-bottom:8px;">✅ ROAD AHEAD CLEAR — scanning for next pothole...</div>
  <div id="potholeImgWrap">{pothole_img_html}</div>
  <div style="margin-bottom:6px;"><span id="potholeSev" class="badge" style="background:rgba(245,158,11,.15);color:#FBBF24;border:1px solid rgba(245,158,11,.4);">Severity: {sel_sev}</span><span id="potholePri" class="badge" style="background:rgba(34,211,238,.12);color:#67E8F9;border:1px solid rgba(34,211,238,.35);">Priority: {sel_pri}</span></div>
  <div style="font-size:12px;color:#CBD5E1;margin-bottom:8px;"><b id="potholeName">{sel_name}</b><br/><span id="potholeAction" style="color:#93A7BD">{sel_action}</span><br/><span id="potholeDepth" style="color:#93A7BD"></span></div>
  <div style="margin-bottom:8px;"><label style="font-size:10px;color:#93A7BD;">Manual inspection (any pothole segment)</label><select id="potholeSelect" style="width:100%;margin-top:4px;background:#0f172a;color:#E6EDF7;border:1px solid rgba(148,163,184,.3);border-radius:8px;padding:6px;font-size:11px;"></select></div>
  <div class="panel-title" style="margin-top:8px;">Bus Stop Safety (Before / After)</div>
  <div class="row"><span>{stop_name}</span><b style="color:#F8FAFC">{stop_before} → {stop_after}</b></div>
</div>
<div class="right-bottom glass">
  <div class="panel-title">Emergency Monitor</div>
  <div class="row"><span>Failover Protocol</span><b style="color:{status_color}">{status_text}</b></div>
  <div class="row"><span>Status</span><b style="color:#F8FAFC">{result.route_status.replace('_',' ')}</b></div>
  <div class="row"><span>Minutes Saved</span><b style="color:#67E8F9">{eta_saved_label} min</b></div>
  <div class="row"><span>Mode</span><b style="color:#CBD5E1">{mode_label}</b></div>
</div>
<script>
const D = {payload_json};
const route = D.route && D.route.length ? D.route : (D.baseline || []);
const baseline = D.baseline || [];
const start = route.length ? route[Math.max(0, Math.min(D.step||0, route.length-1))] : [D.ambulance.lon, D.ambulance.lat];

// Guaranteed-visible 2.5D canvas fallback (real coords) - never black
const canvas = document.getElementById('scene');
const ctx = canvas.getContext('2d');
function resize() {{ const dpr = window.devicePixelRatio||1; canvas.width = Math.floor(canvas.clientWidth*dpr); canvas.height = Math.floor(canvas.clientHeight*dpr); ctx.setTransform(dpr,0,0,dpr,0,0); }}
window.addEventListener('resize', () => {{ resize(); drawScene(); }});
function boundsOf(coords) {{
  const pts = (coords && coords.length ? coords : [start]).filter(Boolean);
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  pts.forEach(p=>{{minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]); minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]);}});
  (D.underpasses||[]).forEach(u=>{{minX=Math.min(minX,u.lon);maxX=Math.max(maxX,u.lon);minY=Math.min(minY,u.lat);maxY=Math.max(maxY,u.lat);}});
  (D.bus_stops||[]).forEach(u=>{{minX=Math.min(minX,u.lon);maxX=Math.max(maxX,u.lon);minY=Math.min(minY,u.lat);maxY=Math.max(maxY,u.lat);}});
  (D.potholes||[]).forEach(u=>{{minX=Math.min(minX,u.lon);maxX=Math.max(maxX,u.lon);minY=Math.min(minY,u.lat);maxY=Math.max(maxY,u.lat);}});
  if (!isFinite(minX)) {{minX=start[0]-0.02;maxX=start[0]+0.02;minY=start[1]-0.02;maxY=start[1]+0.02;}}
  const padX=(maxX-minX)*0.25||0.01, padY=(maxY-minY)*0.25||0.01;
  return {{minX:minX-padX,maxX:maxX+padX,minY:minY-padY,maxY:maxY+padY}};
}}
const B = boundsOf(route.length?route:baseline);
function project(lon,lat) {{
  const w=canvas.clientWidth, h=canvas.clientHeight;
  const x = (lon - B.minX) / (B.maxX - B.minX);
  const y = (lat - B.minY) / (B.maxY - B.minY);
  const px = w*0.12 + x*w*0.76;
  const py = h*0.82 - y*h*0.60;
  const tilt = D.view3d ? 0.35 : 0.0;
  const cx = w/2, cy = h*0.55;
  const dx = px-cx, dy = py-cy;
  return [cx + dx*(1-tilt*0.15), cy + dy*(1-tilt) - (1-y)*tilt*120];
}}
function drawRouteLine(coords, color, width, dash, glow) {{
  if (!coords || coords.length < 2) return;
  ctx.save(); ctx.beginPath();
  coords.forEach((c,i)=>{{ const p=project(c[0],c[1]); if(i===0) ctx.moveTo(p[0],p[1]); else ctx.lineTo(p[0],p[1]); }});
  if (glow) {{ ctx.strokeStyle=color; ctx.lineWidth=width+10; ctx.globalAlpha=0.18; ctx.shadowColor=color; ctx.shadowBlur=18; ctx.stroke(); }}
  ctx.globalAlpha=1; ctx.shadowBlur=0; ctx.strokeStyle=color; ctx.lineWidth=width; ctx.setLineDash(dash||[]);
  ctx.stroke(); ctx.restore();
}}
let idx = Math.max(0, Math.min(D.step||0, Math.max(0, (route.length||1)-1)));
function drawScene() {{
  const w=canvas.clientWidth, h=canvas.clientHeight;
  ctx.clearRect(0,0,w,h);
  // grid
  ctx.save(); ctx.strokeStyle='rgba(56,189,248,0.08)'; ctx.lineWidth=1;
  for(let i=0;i<=20;i++){{ const x=w*0.05+i*w*0.045; ctx.beginPath(); ctx.moveTo(x,h*0.25); ctx.lineTo(w*0.2+i*w*0.03,h*0.9); ctx.stroke(); }}
  for(let j=0;j<=12;j++){{ const y=h*0.25+j*h*0.055; const inset=j*8; ctx.beginPath(); ctx.moveTo(w*0.08+inset,y); ctx.lineTo(w*0.92-inset,y); ctx.stroke(); }}
  ctx.restore();
  // 3D extruded building blocks around corridor
  const seedPts = (route.length?route:baseline).filter((_,i)=>i%12===0);
  seedPts.forEach((c,i)=>{{
    const p=project(c[0]+(i%2?0.002:-0.0025), c[1]+(i%3?0.0015:-0.001));
    const bw=18+(i%3)*10, bh=22+(i%4)*16, bd=10;
    ctx.save();
    ctx.fillStyle='rgba(30,41,59,0.85)'; ctx.strokeStyle='rgba(100,116,139,0.35)';
    ctx.fillRect(p[0]-bw/2, p[1]-bh, bw, bh); ctx.strokeRect(p[0]-bw/2, p[1]-bh, bw, bh);
    ctx.fillStyle='rgba(51,65,85,0.75)';
    ctx.beginPath(); ctx.moveTo(p[0]+bw/2,p[1]-bh); ctx.lineTo(p[0]+bw/2+bd,p[1]-bh-bd*0.5); ctx.lineTo(p[0]+bw/2+bd,p[1]-bd*0.5); ctx.lineTo(p[0]+bw/2,p[1]); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle='rgba(71,85,105,0.7)';
    ctx.beginPath(); ctx.moveTo(p[0]-bw/2,p[1]-bh); ctx.lineTo(p[0]+bw/2,p[1]-bh); ctx.lineTo(p[0]+bw/2+bd,p[1]-bh-bd*0.5); ctx.lineTo(p[0]-bw/2+bd,p[1]-bh-bd*0.5); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.restore();
  }});
  // road base
  drawRouteLine(baseline.length?baseline:route, '#475569', 18, [], false);
  drawRouteLine(baseline.length?baseline:route, '#1f2937', 12, [], false);
  if (baseline.length) drawRouteLine(baseline, '#EF4444', 3, [10,8], false);
  if (route.length) drawRouteLine(route, '#00F0FF', 5, [], true);
  if (route.length) drawRouteLine(route, '#67e8f9', 3, [], false);
  // underpasses
  (D.underpasses||[]).forEach(u=>{{
    const p=project(u.lon,u.lat); const closed=u.status==='CLOSED';
    const col = closed? '#EF4444' : (u.status==='CAUTION' ? '#F59E0B' : '#10B981');
    ctx.save(); ctx.beginPath(); ctx.arc(p[0],p[1], closed?22:12,0,Math.PI*2); ctx.fillStyle=col; ctx.globalAlpha=0.22; ctx.fill();
    ctx.globalAlpha=1; ctx.strokeStyle=col; ctx.lineWidth=2; ctx.stroke();
    ctx.fillStyle=col; ctx.font='bold 11px Inter, sans-serif'; ctx.textAlign='center';
    ctx.fillText(`${{u.id}}: ${{Number(u.depth_cm).toFixed(1)}} cm ${{u.status}}`, p[0], p[1]- (closed?28:18));
    ctx.restore();
  }});
  (D.bus_stops||[]).forEach(s=>{{ const p=project(s.lon,s.lat); ctx.fillStyle='#A855F7'; ctx.fillRect(p[0]-4,p[1]-4,8,8); }});
  (D.potholes||[]).forEach(s=>{{ const p=project(s.lon,s.lat); ctx.fillStyle=(s.severity==='CRITICAL'||s.severity==='HIGH')?'#F59E0B':'#3B82F6'; ctx.beginPath(); ctx.arc(p[0],p[1],4,0,Math.PI*2); ctx.fill(); }});
  // ambulance
  const amb = route.length ? route[Math.max(0, Math.min(idx, route.length-1))] : [D.ambulance.lon,D.ambulance.lat];
  const ap = project(amb[0], amb[1]);
  ctx.save(); ctx.fillStyle='#10B981'; ctx.shadowColor='#10B981'; ctx.shadowBlur=18; ctx.beginPath(); ctx.arc(ap[0],ap[1],7,0,Math.PI*2); ctx.fill();
  ctx.shadowBlur=0; ctx.fillStyle='#ECFDF5'; ctx.font='bold 12px Inter, sans-serif'; ctx.textAlign='center'; ctx.fillText('AMB', ap[0], ap[1]-12); ctx.restore();
}}
resize(); drawScene();

// Clean watermark-free dark raster basemap (reliable) + OSM fallback
const darkRasterStyle = {{
  version: 8,
  sources: {{
    carto: {{ type: 'raster', tiles: ['https://a.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}@2x.png','https://b.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}@2x.png'], tileSize: 256, attribution: '&copy; OpenStreetMap contributors &copy; CARTO' }},
    osm: {{ type: 'raster', tiles: ['https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png'], tileSize: 256, attribution: '&copy; OpenStreetMap contributors' }}
  }},
  layers: [ {{ id:'carto', type:'raster', source:'carto', minzoom:0, maxzoom:20, paint:{{'raster-opacity':1.0}} }} ]
}};
let usedFallback = false;
const map = new maplibregl.Map({{ container: 'map', style: darkRasterStyle, center: start, zoom: 13.15, pitch: D.view3d ? 55 : 0, bearing: -18, antialias: true, attributionControl: true }});
map.addControl(new maplibregl.NavigationControl({{visualizePitch:true}}), 'bottom-right');

function makeDot(color, opts={{}}) {{
  const size = opts.size || 14;
  const el = document.createElement('div');
  el.style.cssText = `width:${{size}}px;height:${{size}}px;border-radius:999px;background:${{color}};border:2px solid rgba(255,255,255,.9);box-shadow:0 0 0 3px ${{opts.halo||'rgba(0,0,0,.25)'}},0 0 12px ${{color}};display:flex;align-items:center;justify-content:center;color:#021018;font-size:${{opts.font||9}}px;font-weight:900;cursor:pointer;`;
  el.textContent = opts.inner || '';
  if (opts.pulse) el.className = 'pulse';
  let root = el;
  if (opts.label) {{
    const wrap = document.createElement('div');
    wrap.style.cssText = 'display:flex;align-items:center;gap:4px;pointer-events:auto;';
    const tag = document.createElement('span');
    tag.className = 'zoom-label';
    tag.dataset.minzoom = String(opts.labelMinZoom || 13.5);
    tag.style.cssText = 'display:none;background:rgba(9,15,28,.92);color:#F8FAFC;border:1px solid rgba(148,163,184,.35);padding:2px 6px;border-radius:999px;font-size:10px;font-weight:700;white-space:nowrap;box-shadow:0 4px 10px rgba(0,0,0,.35);';
    tag.textContent = opts.label;
    wrap.appendChild(el); wrap.appendChild(tag);
    root = wrap;
  }}
  return root;
}}
function makeAmbulanceMarker() {{
  const wrap = document.createElement('div');
  wrap.style.cssText = 'display:flex;align-items:center;gap:6px;pointer-events:auto;';
  const dot = document.createElement('div');
  dot.style.cssText = 'width:28px;height:28px;border-radius:999px;background:linear-gradient(135deg,#22d3ee,#10b981);border:2px solid #ECFEFF;box-shadow:0 0 0 4px rgba(34,211,238,.18),0 0 18px rgba(16,185,129,.75);display:flex;align-items:center;justify-content:center;font-size:14px;';
  dot.textContent = '??';
  const tag = document.createElement('span');
  tag.style.cssText = 'background:rgba(9,15,28,.94);color:#ECFEFF;border:1px solid rgba(34,211,238,.45);padding:3px 8px;border-radius:999px;font-size:10px;font-weight:800;white-space:nowrap;';
  tag.textContent = 'AMB ? LIVE';
  wrap.appendChild(dot); wrap.appendChild(tag);
  return wrap;
}}
function refreshZoomLabels() {{
  const z = map.getZoom();
  document.querySelectorAll('.zoom-label').forEach(el => {{
    const minz = parseFloat(el.dataset.minzoom || '13.5');
    el.style.display = z >= minz ? 'inline-block' : 'none';
  }});
}}

function fitToRoute() {{
  const coords = (route && route.length) ? route : (baseline || []);
  if (!coords.length) {{ map.jumpTo({{center:start, zoom:13}}); return; }}
  const b = coords.reduce((bb,c)=>bb.extend(c), new maplibregl.LngLatBounds(coords[0], coords[0]));
  map.fitBounds(b, {{padding: {{top:100,bottom:100,left:390,right:390}}, pitch: D.view3d?55:0, bearing:-18, duration: 800}});
}}
map.on('error', (e) => {{
  console.warn('Map error', e && e.error);
  if (!usedFallback) {{
    usedFallback = true;
    try {{
      if (map.getLayer('carto')) map.setLayoutProperty('carto','visibility','none');
      if (!map.getSource('osm')) map.addSource('osm', {{ type:'raster', tiles:['https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png'], tileSize:256 }});
      if (!map.getLayer('osm')) map.addLayer({{ id:'osm', type:'raster', source:'osm', paint:{{'raster-opacity':1.0}} }});
    }} catch(err) {{ console.warn('fallback style failed', err); }}
  }}
}});
map.on('zoom', refreshZoomLabels);

let playing = true;
const btn = document.getElementById('playBtn'); const speed = document.getElementById('speed'); const speedVal=document.getElementById('speedVal'); const pos=document.getElementById('pos');
function wrap(i) {{ const n = route.length; return n ? ((i % n) + n) % n : 0; }}
let ambMarker=null, twinMarkers=[];

// distance helpers
function haversineKm(a,b) {{
  const R=6371; const toRad=x=>x*Math.PI/180;
  const dLat=toRad(b[1]-a[1]); const dLon=toRad(b[0]-a[0]);
  const lat1=toRad(a[1]); const lat2=toRad(b[1]);
  const h=Math.sin(dLat/2)**2 + Math.cos(lat1)*Math.cos(lat2)*Math.sin(dLon/2)**2;
  return 2*R*Math.asin(Math.min(1,Math.sqrt(h)));
}}
const cum=[]; let totalKm=0;
for (let i=0;i<route.length;i++) {{ if(i===0) cum.push(0); else {{ totalKm += haversineKm(route[i-1], route[i]); cum.push(totalKm); }} }}
if (!totalKm || !isFinite(totalKm)) totalKm = Number(D.total_distance_km||0);
function remainingKmAt(i) {{
  if (!route.length) return 0;
  if (cum.length === route.length && cum[cum.length-1] > 0) {{
    return Math.max(0, cum[cum.length-1] - cum[Math.max(0, Math.min(i, cum.length-1))]);
  }}
  return Math.max(0, totalKm * (1 - (i / Math.max(1, route.length-1))));
}}

function nearestPotholeAhead(i) {{
  const coords = route.length ? route : [start];
  const ahead = (D.potholes||[]).map(p => {{
    // find nearest route index
    let bestIdx = -1; let bestD = Infinity;
    for (let j=0;j<coords.length;j++) {{
      const d = haversineKm(coords[j], [p.lon,p.lat]);
      if (d < bestD) {{ bestD = d; bestIdx = j; }}
    }}
    if (bestIdx < i) return null; // behind ambulance
    // distance ahead along route (approx)
    let along = 0;
    if (cum.length===coords.length && cum[coords.length-1] > 0) along = Math.max(0, cum[bestIdx] - cum[Math.max(0,Math.min(i,cum.length-1))]);
    else along = bestD; // fallback
    // also include perpendicular closeness; only consider if reasonably near corridor
    if (bestD > 0.35) return null;
    return {{...p, aheadKm: along, aheadM: along*1000, routeIdx: bestIdx}};
  }}).filter(Boolean).sort((a,b)=>a.aheadKm-b.aheadKm);
  return ahead.length ? ahead[0] : null;
}}

const potholeSelect = document.getElementById('potholeSelect');
let manualPotholeId = '';
function renderPotholeCard(p, aheadM, mode) {{
  const warn = document.getElementById('potholeWarn');
  const imgWrap = document.getElementById('potholeImgWrap');
  const sev = document.getElementById('potholeSev');
  const pri = document.getElementById('potholePri');
  const name = document.getElementById('potholeName');
  const action = document.getElementById('potholeAction');
  const depth = document.getElementById('potholeDepth');
  if (!p) {{
    warn.className = 'alert alert-green';
    warn.textContent = '✅ ROAD AHEAD CLEAR — No upcoming pothole detected on this route segment.';
    return;
  }}
  const card = document.getElementById('visionCard');
  if (mode === 'warning') {{
    warn.className = 'alert alert-red pulse';
    warn.textContent = `?? POTHOLE AHEAD IN ${{Math.max(0, Math.round(aheadM))}}m ? SLOW DOWN (Driver Early Warning)`;
    if(card) {{ card.style.border = '1px solid rgba(239,68,68,.85)'; card.style.boxShadow = '0 0 0 2px rgba(239,68,68,.25), 0 10px 30px rgba(0,0,0,.35)'; }}
  }} else {{
    const km = (aheadM/1000);
    warn.className = 'alert alert-green';
    warn.textContent = `? ROAD AHEAD CLEAR ? Next pothole in ${{km.toFixed(2)}} km`;
    if(card) {{ card.style.border = '1px solid rgba(56, 189, 248, 0.25)'; card.style.boxShadow = '0 10px 30px rgba(0,0,0,.35)'; }}
  }}  }}
  imgWrap.innerHTML = p.image_b64 ? `<div class="imgbox"><img src="data:image/jpeg;base64,${{p.image_b64}}" /></div>` : '<div class="imgbox" style="display:flex;align-items:center;justify-content:center;color:#93A7BD;font-size:12px;">No annotated image</div>';
  sev.textContent = `Severity: ${{p.severity}}`;
  pri.textContent = `Priority: ${{p.priority}}`;
  name.textContent = p.name || 'Pothole';
  action.textContent = p.action || 'N/A';
  depth.textContent = `Depth: ${{p.depth}} cm • Damage: ${{p.damage_pct}}%`;
}}

function populatePotholeSelect() {{
  if (!potholeSelect) return;
  const opts = (D.potholes||[]).map(p => `<option value="${{p.id}}">${{p.name}} (${{p.severity}})</option>`).join('');
  potholeSelect.innerHTML = `<option value="">Auto (live nearest ahead)</option>` + opts;
  potholeSelect.onchange = (e) => {{ manualPotholeId = e.target.value; updatePos(); }};
}}
populatePotholeSelect();

function updatePos() {{
  const coords = route.length ? route : [start];
  const p = coords[idx] || start;
  if (ambMarker) ambMarker.setLngLat(p);
  twinMarkers.forEach(t => {{ const j = wrap(Math.round(idx * t.speed + t.offset)); t.marker.setLngLat(coords[j] || start); }});
  pos.textContent = `Point ${{idx+1}}/${{coords.length}} • OSM corridor dispatch twin`;
  const next = coords[Math.min(idx+1, coords.length-1)];
  document.getElementById('nextPt').textContent = next ? (next[1].toFixed(4)+', '+next[0].toFixed(4)) : '—';

  // live remaining distance / ETA
  const remKm = remainingKmAt(idx);
  const remEta = (Number(D.total_distance_km||totalKm) > 0) ? (Number(D.total_eta_min||0) * (remKm / Math.max(0.001, Number(D.total_distance_km||totalKm)))) : 0;
  const remDistEl = document.getElementById('remDist');
  const remEtaEl = document.getElementById('remEta');
  const arriveEl = document.getElementById('arriveStatus');
  if (remKm <= 0.05 || idx >= coords.length - 1) {{
    remDistEl.textContent = '0.0 km — Arrived';
    remEtaEl.textContent = '0.0 min';
    arriveEl.textContent = 'Arrived at destination';
    arriveEl.style.color = '#34D399';
  }} else {{
    remDistEl.textContent = `${{remKm.toFixed(2)}} km remaining`;
    remEtaEl.textContent = `${{remEta.toFixed(1)}} min`;
    arriveEl.textContent = 'En route';
    arriveEl.style.color = '#F8FAFC';
  }}

  // pothole early-warning sync
  const nextP = nearestPotholeAhead(idx);
  if (manualPotholeId) {{
    const chosen = (D.potholes||[]).find(x => String(x.id) === String(manualPotholeId));
    if (chosen) renderPotholeCard(chosen, (nextP && nextP.id===chosen.id) ? nextP.aheadM : (nextP?nextP.aheadM:9999), (nextP && nextP.id===chosen.id && nextP.aheadM <= 800) ? 'warning' : 'clear');
  }} else if (nextP && nextP.aheadM <= 800) {{
    renderPotholeCard(nextP, nextP.aheadM, 'warning');
  }} else if (nextP) {{
    renderPotholeCard(nextP, nextP.aheadM, 'clear');
  }} else {{
    renderPotholeCard((D.potholes||[])[0] || null, 99999, 'clear');
  }}

  drawScene();
}}
function setPlaying(v) {{ playing = v; btn.textContent = playing ? 'Pause' : 'Play'; }}
btn.onclick = () => setPlaying(!playing); speed.oninput = () => speedVal.textContent = speed.value + 'x';

function setupLayers() {{
  if (baseline.length) {{
    map.addSource('baseline', {{type:'geojson', data:{{type:'Feature', geometry:{{type:'LineString', coordinates:baseline}}}}}});
    map.addLayer({{id:'baseline-line', type:'line', source:'baseline', paint:{{'line-color':'#EF4444','line-width':3,'line-opacity':0.6,'line-dasharray':[2,2]}}}});
  }}
  if (route.length) {{
    map.addSource('route', {{type:'geojson', data:{{type:'Feature', geometry:{{type:'LineString', coordinates:route}}}}}});
    map.addLayer({{id:'route-glow', type:'line', source:'route', paint:{{'line-color':'#00F0FF','line-width':16,'line-opacity':0.20,'line-blur':2.5}}}});
    map.addLayer({{id:'route-line', type:'line', source:'route', paint:{{'line-color':'#67e8f9','line-width':6,'line-opacity':0.98}}}});
  }}
  (D.underpasses||[]).forEach(u => {{
    const color = u.status === 'CLOSED' ? '#EF4444' : (u.status === 'CAUTION' ? '#F59E0B' : '#10B981');
    const pulse = u.status === 'CLOSED';
    const label = `${{u.id}} ${{Number(u.depth_cm).toFixed(0)}}cm`;
    const el = makeDot(color, {{size: pulse?16:13, inner:'', pulse:pulse, halo: color+'55', label: label, labelMinZoom: 13.2}});
    new maplibregl.Marker({{element: el, anchor:'center'}}).setLngLat([u.lon,u.lat]).setPopup(new maplibregl.Popup({{offset:18, closeButton:true}}).setHTML(`<b>${{u.name}}</b><br/>ID: ${{u.id}}<br/>Status: ${{u.status}}<br/>Water depth: ${{Number(u.depth_cm).toFixed(1)}} cm<br/>Closure radius: ${{u.radius_m}} m`)).addTo(map);
    map.addSource(`up-${{u.id}}`, {{type:'geojson', data:{{type:'Feature', geometry:{{type:'Point', coordinates:[u.lon,u.lat]}}}}}});
    map.addLayer({{id:`upc-${{u.id}}`, type:'circle', source:`up-${{u.id}}`, paint:{{'circle-radius': u.status==='CLOSED'?26:12,'circle-color':color,'circle-opacity':u.status==='CLOSED'?0.22:0.14,'circle-stroke-color':color,'circle-stroke-width':2}}}});
  }});
  (D.bus_stops||[]).forEach(s => {{
    const el = makeDot('#22D3EE', {{size:10, inner:'', halo:'rgba(34,211,238,.28)'}});
    new maplibregl.Marker({{element: el, anchor:'center'}}).setLngLat([s.lon,s.lat]).setPopup(new maplibregl.Popup({{offset:14}}).setHTML(`<b>${{s.name}}</b><br/>Safety score: ${{s.before}} ? ${{s.after}} / 100`)).addTo(map);
  }});
  (D.potholes||[]).forEach(p => {{
    const c = p.severity==='CRITICAL' ? '#EF4444' : (p.severity==='HIGH' ? '#F59E0B' : (p.severity==='MODERATE' ? '#FBBF24' : '#FB7185'));
    const el = makeDot(c, {{size:9, inner:'', pulse:p.severity==='CRITICAL', halo:c+'33'}});
    new maplibregl.Marker({{element: el, anchor:'center'}}).setLngLat([p.lon,p.lat]).setPopup(new maplibregl.Popup({{offset:14}}).setHTML(`<b>${{p.name}}</b><br/>Severity: ${{p.severity}}<br/>Priority: ${{p.priority}}<br/>Damage: ${{p.damage_pct}}%<br/>Depth: ${{p.depth}}`)).addTo(map);
  }});
  const hospEl = makeDot('#E2E8F0', {{size:16, inner:'H', halo:'rgba(226,232,240,.25)'}});
  new maplibregl.Marker({{element: hospEl, anchor:'center'}}).setLngLat([D.destination.lon, D.destination.lat]).setPopup(new maplibregl.Popup({{offset:16}}).setHTML(`<b>${{D.destination.name}}</b><br/>Destination hospital`)).addTo(map);
  ambMarker = new maplibregl.Marker({{element: makeAmbulanceMarker(), anchor:'center'}}).setLngLat(start).addTo(map);
  twinMarkers = [{{label:'BUS', color:'#38BDF8', offset:18, speed:0.85}}, {{label:'RESP', color:'#F59E0B', offset:-24, speed:1.1}}].map(t => {{
    const el = makeDot(t.color, {{size:11, inner:'', halo:t.color+'33', label:t.label, labelMinZoom:14.2}});
    const m = new maplibregl.Marker({{element: el, anchor:'center'}}).setLngLat(start).setPopup(new maplibregl.Popup({{offset:12}}).setHTML(`<b>${{t.label}} dispatch twin</b><br/>Simulated movement along real route geometry`)).addTo(map);
    return {{...t, marker:m}};
  }});
  refreshZoomLabels();
  fitToRoute();
  updatePos();
  let last = 0; function tick(ts) {{ const coords = route.length?route:[start]; if (playing && coords.length > 1) {{ const stepMs = 420 / Number(speed.value); if (!last) last = ts; if (ts-last >= stepMs) {{ idx=(idx+1)%coords.length; updatePos(); last=ts; }} }} else {{ last = ts; }} requestAnimationFrame(tick); }} requestAnimationFrame(tick);
}}
map.on('load', setupLayers);
map.on('style.load', () => {{ /* re-add after fallback style swap */ try {{ if(!map.getSource('route') && !map.getSource('baseline')) setupLayers(); }} catch(e){{}} }});

// draw immediately (never blank) and keep fitting
setTimeout(() => {{ try {{ fitToRoute(); }} catch(e) {{}} drawScene(); }}, 150);
setInterval(drawScene, 1200);
</script></body></html>"""

components.html(html, height=860, scrolling=False)


s1, s2, s3, s4, s5 = st.columns([1,1,1,1,1.2], vertical_alignment="center")
s1.metric("Route Status", result.route_status.replace("_", " "))
s2.metric("Safe ETA", f"{result.eta_minutes:.1f} min", delta=f"{result.detour_delta_minutes:+.1f} min vs dry")
s3.metric("Distance", f"{result.distance_km:.2f} km")
s4.metric("Closed Underpasses", f"{len(result.blocked_underpasses)} / 5")
with s5:
    report = _build_repair_order(potholes, {"corridor":"Shahrah-e-Faisal - Karsaz - JPMC Emergency Corridor, Karachi","scenario_name":result.scenario_name,"rainfall_mm":result.rainfall_mm,"route_status":result.route_status})
    st.download_button("Download Municipal Repair Order", data=report, file_name="municipal_repair_order.txt", mime="text/plain", width="stretch")


st.markdown("---")
st.markdown('<div class="panel-title">Module Detail Panels (Real Data)</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "Flood & Underpass Telemetry",
    "Pedestrian Bus Stop Safety Audit",
    "Vision Road Audit (Potholes)",
])

with tab1:
    telemetry = []
    for sensor in sensors:
        if sensor.status == "CLOSED":
            routing_weight = "Infinity (closed)"
        elif sensor.status == "CAUTION":
            routing_weight = f"{1 + 1.5 * sensor.water_depth_cm / router.threshold_cm:.2f}x travel time"
        else:
            routing_weight = "Base travel time"
        telemetry.append({
            "Underpass": sensor.underpass_id,
            "Name": sensor.name,
            "Water Depth (cm)": sensor.water_depth_cm,
            "30 cm Threshold": router.threshold_cm,
            "Status": sensor.status,
            "Routing Weight": routing_weight,
        })
    st.dataframe(pd.DataFrame(telemetry), hide_index=True, width="stretch")

with tab2:
    if safety_stops:
        stop_labels = {f"{s.get('id', idx+1)} - {s.get('name', 'Bus Stop')}": s for idx, s in enumerate(safety_stops)}
        chosen_label = st.selectbox("Select Bus Stop for Detailed Audit", list(stop_labels))
        stop = stop_labels[chosen_label]
        c_left, c_right = st.columns([1, 1.2])
        with c_left:
            img_raw = stop.get("image")
            if img_raw:
                img_path = resolve_image_path(str(img_raw))
                if img_path:
                    st.image(str(img_path), caption=f"{stop.get('name')} ({img_raw})", width="stretch")
                else:
                    st.caption(f"Image path: `{img_raw}` (file not found locally)")
        with c_right:
            b_score = stop.get("before_score", 0)
            a_score = stop.get("after_score", 0)
            activity = stop.get("activity", {})
            counts = activity.get("object_counts", {})
            m1, m2, m3 = st.columns(3)
            m1.metric("Before Score", f"{b_score} / 100")
            m2.metric("Projected After Score", f"{a_score} / 100", delta=f"+{float(a_score) - float(b_score):.0f}")
            m3.metric("Brightness Proxy", f"{stop.get('brightness_proxy', 'N/A')}")
            st.markdown(
                f"**Crosswalk / Overpass:** Zebra Crossing = `{stop.get('has_zebra_crossing')}` | "
                f"Pedestrian Overpass = `{stop.get('has_pedestrian_overpass')}`"
            )
            st.markdown(
                f"**YOLOv8 Detections ({activity.get('detection_model', 'yolov8n')}):** "
                f"Vehicles = **{activity.get('vehicle_count', 0)}**, "
                f"Persons = **{counts.get('person', 0)}**, Cars = **{counts.get('car', 0)}**, "
                f"Bus = **{counts.get('bus', 0)}**, Truck = **{counts.get('truck', 0)}**, "
                f"Motorcycle = **{counts.get('motorcycle', 0)}**"
            )
            recs = stop.get("recommendations", [])
            if recs:
                st.markdown("**Recommended Interventions:**")
                for r in recs:
                    st.markdown(f"- {r}")
        st.divider()
        summary_rows = []
        for s in safety_stops:
            act = s.get("activity", {})
            obj_c = act.get("object_counts", {})
            summary_rows.append({
                "ID": s.get("id"), "Bus Stop": s.get("name"),
                "Before Score": s.get("before_score"), "After Score": s.get("after_score"),
                "Brightness": s.get("brightness_proxy"), "Vehicles": act.get("vehicle_count"),
                "Persons": obj_c.get("person"), "Recommendations": " | ".join(s.get("recommendations", [])),
            })
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
    else:
        st.info("No bus stop safety audit JSON found yet.")

with tab3:
    if potholes:
        ordered = sorted(potholes, key=lambda it: (-float(it.get("priority_score", 0) or 0), str(it.get("id", ""))))
        segment_labels = {f"{it.get('id', idx)} - {it.get('road_name', 'Road Segment')} (Priority {it.get('priority_score', 'N/A')})": it for idx, it in enumerate(ordered, start=1)}
        chosen_segment = st.selectbox("Select Road Segment for Detailed Pothole Audit", list(segment_labels))
        segment = segment_labels[chosen_segment]
        c_left, c_right = st.columns(2)
        with c_left:
            original_path = resolve_image_path(str(segment.get("image", "")))
            if original_path:
                st.image(str(original_path), caption=f"Original - {segment.get('road_name')}", width="stretch")
            else:
                st.caption(f"Original image not found: `{segment.get('image', '')}`")
        with c_right:
            annotated_path = resolve_image_path(str(segment.get("annotated_image", "")))
            if annotated_path:
                st.image(str(annotated_path), caption=f"Annotated detection - {segment.get('road_name')}", width="stretch")
            else:
                st.caption(f"Annotated image not found: `{segment.get('annotated_image', '')}`")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Priority Score", f"{segment.get('priority_score', 'N/A')} / 100")
        m2.metric("Severity", str(segment.get("severity", "N/A")))
        m3.metric("Surface Damage", f"{segment.get('surface_damage_pct', 'N/A')}%")
        m4.metric("Detected Anomalies", f"{segment.get('detected_anomalies', 'N/A')}")
        m5.metric("Traffic Exposure", f"{segment.get('traffic_exposure_count', 'N/A')}")
        st.markdown(f"**Recommended Action:** {segment.get('recommended_action', 'N/A')}")
        st.divider()
        summary_rows = [{
            "ID": it.get("id"), "Road Segment": it.get("road_name"), "Priority Score": it.get("priority_score"),
            "Severity": it.get("severity"), "Surface Damage %": it.get("surface_damage_pct"),
            "Anomalies": it.get("detected_anomalies"), "Traffic Exposure": it.get("traffic_exposure_count"),
            "Recommended Action": it.get("recommended_action"),
        } for it in ordered]
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
    else:
        st.info("Awaiting Vision Road Audit output (`outputs/pothole_output.json`).")


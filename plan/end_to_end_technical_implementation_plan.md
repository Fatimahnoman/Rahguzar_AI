# End-to-End Implementation Plan — Flood Routing Engine (`flood_routing.py`)

## 1. Target Repository Structure
Create the following clean, modular directory layout from the empty repository:

```text
rahguzar-flood-routing/
├── context.md                      # Domain, hackathon, and API contract reference
├── plan.md                         # Complete technical blueprint (this file)
├── task.md                         # Step-by-step developer & Copilot checklist
├── requirements.txt                # Pinned open-source Python dependencies
├── README.md                       # Quickstart, architecture overview, and CLI/UI usage
├── flood_routing.py                # Core Flood & Safe Routing Engine (Main Deliverable)
├── flood_demo_app.py               # Standalone Streamlit + Folium interactive demo UI
├── scripts/
│   ├── __init__.py
│   ├── fetch_osm_data.py           # Downloads & caches Karachi OSM graph + hospital POIs
│   └── generate_flood_data.py      # Generates monsoon water-level CSV + Open-Meteo sync
├── data/
│   ├── karachi_corridor.graphml    # Cached OSMnx drivable road network
│   ├── hospitals_karachi.geojson   # Cached OSM + verified hospital POIs
│   └── underpass_water_levels.csv  # Multi-scenario underpass water-level telemetry
├── outputs/
│   ├── flood_routing_output.json   # Integration JSON contract for Sumaiya's app.py
│   ├── safe_route.geojson          # GeoJSON FeatureCollection (baseline vs. safe route)
│   └── preview_map.html            # Standalone static Folium HTML map
└── tests/
    ├── __init__.py
    └── test_flood_routing.py       # Automated pytest verification suite
```

---

## 2. Phase-by-Phase Implementation Details

### Phase 1: Environment & Dependency Setup (`requirements.txt`)
Create `requirements.txt` with exact open-source dependencies:
```text
osmnx>=2.0.0,<3.0.0
networkx>=3.2.0
folium>=0.16.0
streamlit>=1.35.0
streamlit-folium>=0.20.0
pandas>=2.1.0
numpy>=1.26.0
geopandas>=0.14.0
shapely>=2.0.0
requests>=2.31.0
pytest>=8.0.0
```

---

### Phase 2: Open-Source Data Acquisition & Caching (`scripts/`)

#### 2.1 `scripts/fetch_osm_data.py`
- **Purpose:** Download the drivable road network and hospital POIs for the Karachi corridor from OpenStreetMap once and cache locally so `flood_routing.py` and `flood_demo_app.py` never block on network calls.
- **Implementation Logic:**
  1. Define `KARACHI_BBOX = (67.0350, 24.8450, 67.1450, 24.9150)` (`west, south, east, north`).
  2. Call `G = ox.graph_from_bbox(bbox=KARACHI_BBOX, network_type="drive", simplify=True)`.
  3. Retain the largest strongly connected component using `G = ox.truncate.largest_component(G, strongly=True)` so every node pair has a valid baseline path.
  4. Enrich edge speeds and free-flow travel times:
     ```python
     G = ox.routing.add_edge_speeds(G, fallback=40.0)
     G = ox.routing.add_edge_travel_times(G)
     ```
  5. Tag any native OSM tunnel/underpass edges (`tunnel == "yes"` or `str(layer) == "-1"`) with attribute `is_osm_underpass = True`.
  6. Save graph via `ox.save_graphml(G, filepath="data/karachi_corridor.graphml")`.
  7. Fetch hospitals via `ox.features.features_from_bbox(bbox=KARACHI_BBOX, tags={"amenity": "hospital"})`, merge with the 3 verified emergency hospitals (`JPMC`, `AKUH`, `LNH`), and save to `data/hospitals_karachi.geojson`.
  8. **Offline Synthetic Grid Fallback:** Provide a helper `build_synthetic_fallback_graph(filepath)` that builds a connected $25 \times 25$ geographic `nx.MultiDiGraph` across `KARACHI_BBOX` with realistic `length`, `speed_kph`, and `travel_time` attributes if Overpass API is unreachable in an air-gapped test environment.

#### 2.2 `scripts/generate_flood_data.py`
- **Purpose:** Generate `data/underpass_water_levels.csv` covering 5 monsoon scenarios across all 5 Karachi underpasses (`UP-01` through `UP-05`), plus optional live Open-Meteo precipitation retrieval.
- **CSV Schema (`data/underpass_water_levels.csv`):**
  - `scenario_id`: `dry_normal`, `light_shower`, `moderate_monsoon`, `heavy_monsoon`, `extreme_cloudburst`
  - `timestamp`: ISO-8601 timestamp string
  - `rainfall_mm`: `0.0`, `20.0`, `35.0`, `65.0`, `100.0`
  - `underpass_id`: `UP-01` .. `UP-05`
  - `underpass_name`: Human-readable name
  - `lat`: Latitude (`float`)
  - `lon`: Longitude (`float`)
  - `drainage_factor`: $\beta_i$ (`float`)
  - `block_radius_m`: Radius in meters (`int`)
  - `water_depth_cm`: $\min(120.0, \text{round}(\text{rainfall\_mm} \times \beta_i, 1))$
  - `threshold_cm`: `30.0`
  - `status`: `"CLOSED"` if `water_depth_cm >= 30.0` else (`"CAUTION"` if `water_depth_cm >= 15.0` else `"CLEAR"`)
- **Scenario Behavior Verification:**
  - `dry_normal` ($0\text{ mm}$): All 5 underpasses at $0.0\text{ cm}$ (`CLEAR`).
  - `light_shower` ($20\text{ mm}$): Depths $14.0\text{--}18.0\text{ cm}$ (`CLEAR` / `CAUTION`, all $< 30\text{ cm}$, speed slowdown only).
  - `moderate_monsoon` ($35\text{ mm}$): `UP-02` (Karsaz, $31.5\text{ cm}$) is `CLOSED`; `UP-01` (Drigh Rd, $29.8\text{ cm}$) is `CAUTION` (just under threshold!).
  - `heavy_monsoon` ($65\text{ mm}$): `UP-01` ($55.2\text{ cm}$), `UP-02` ($58.5\text{ cm}$), `UP-03` ($52.0\text{ cm}$), `UP-04` ($48.8\text{ cm}$), and `UP-05` ($45.5\text{ cm}$) are all `CLOSED` ($\ge 30\text{ cm}$), forcing a full corridor detour.
  - `extreme_cloudburst` ($100\text{ mm}$): All underpasses at $70.0\text{--}90.0\text{ cm}$ (`CLOSED`).
- **Optional Open-Meteo Live Sync (`--live`):** Queries `https://api.open-meteo.com/v1/forecast?latitude=24.8726&longitude=67.0908&current=precipitation` and appends a `live_open_meteo` scenario row to the CSV.

---

### Phase 3: Core Flood Routing Engine (`flood_routing.py`)

#### 3.1 Data Structures (`dataclasses`)
```python
@dataclass
class UnderpassSensor:
    underpass_id: str
    name: str
    lat: float
    lon: float
    water_depth_cm: float
    drainage_factor: float = 0.85
    block_radius_m: float = 120.0
    threshold_cm: float = 30.0

    @property
    def status(self) -> str:
        if self.water_depth_cm >= self.threshold_cm:
            return "CLOSED"
        if self.water_depth_cm >= 15.0:
            return "CAUTION"
        return "CLEAR"

@dataclass
class RouteResult:
    scenario_name: str
    rainfall_mm: float
    origin: dict
    destination: dict
    route_status: str               # "SAFE_REROUTED", "NORMAL_CLEAR", "HOSPITAL_FAILOVER", or "NO_SAFE_PATH"
    is_rerouted: bool
    fallback_hospital_used: bool
    distance_km: float
    eta_minutes: float
    baseline_distance_km: float
    baseline_eta_minutes: float
    detour_delta_minutes: float
    blocked_underpasses: list[dict]
    caution_underpasses: list[dict]
    clear_underpasses: list[dict]
    path_nodes: list[int]
    path_coords: list[list[float]]      # [[lat, lon], ...]
    baseline_coords: list[list[float]]  # [[lat, lon], ...]
    affected_edge_count: int
```

#### 3.2 `FloodRouter` Class Specification
1. **`__init__(self, graph_path="data/karachi_corridor.graphml", water_csv_path="data/underpass_water_levels.csv", threshold_cm=30.0)`**
   - Automatically triggers `fetch_osm_data.py` and `generate_flood_data.py` if `graph_path` or `water_csv_path` does not exist yet.
   - Loads `self.base_graph = ox.load_graphml(graph_path)`.
   - Pre-extracts all edge midpoints `(mid_lat, mid_lon)` and endpoint coordinates into vectorized NumPy arrays so mapping any underpass radius takes $< 2\text{ ms}$.
2. **`get_affected_edges(self, lat: float, lon: float, radius_m: float) -> list[tuple]`**
   - Uses vectorized Haversine distance to return every edge `(u, v, key)` in `self.base_graph` whose midpoint, `u` node, or `v` node is within `radius_m` meters of `(lat, lon)`.
3. **`build_weighted_graph(self, sensors: list[UnderpassSensor]) -> tuple[nx.MultiDiGraph, int]`**
   - Copies `self.base_graph` (`G = self.base_graph.copy()`).
   - Initializes `edge["weight"] = float(edge.get("travel_time", 10.0))` and `edge["flood_status"] = "CLEAR"`.
   - Iterates through `sensors`:
     - If `sensor.water_depth_cm >= self.threshold_cm`:
       - Sets `edge["weight"] = float("inf")` and `edge["flood_status"] = "CLOSED"` on all affected edges (if multiple sensors overlap an edge, `CLOSED` always wins).
     - Else if `sensor.water_depth_cm > 0`:
       - Computes `penalty = 1.0 + 1.5 * (sensor.water_depth_cm / self.threshold_cm)`.
       - Updates `edge["weight"] = max(edge["weight"], base_time * penalty)` (unless already `inf`) and sets `edge["flood_status"] = "CAUTION"`.
4. **`_extract_path_geometry(self, G: nx.MultiDiGraph, nodes: list[int]) -> tuple[list[list[float]], float, float]`**
   - Traverses consecutive pairs `(u, v)` along `nodes`, picks the minimum-weight parallel edge key `k`, extracts detailed Shapely `geometry` coordinates if available (converting `(lon, lat)` $\rightarrow$ `[lat, lon]`), and sums total `distance_km` and `eta_minutes`.
5. **`find_safe_route(self, origin=(24.8825, 67.1320), destination=(24.8505, 67.0482), sensors=None, scenario_name="custom", rainfall_mm=0.0, allow_hospital_failover=True) -> RouteResult`**
   - Snaps `origin` and `destination` to nearest graph nodes via `ox.distance.nearest_nodes(G, X=lon, Y=lat)`.
   - Computes `baseline_nodes = nx.shortest_path(self.base_graph, orig_node, dest_node, weight="travel_time")`.
   - Builds `G_weighted` and creates `G_active` containing only edges with `math.isfinite(data["weight"])`.
   - Attempts `safe_nodes = nx.shortest_path(G_active, orig_node, dest_node, weight="weight")`.
   - If `nx.NetworkXNoPath` is raised and `allow_hospital_failover=True`, iterates through `ALTERNATE_HOSPITALS` (`AKUH`, `LNH`, `JPMC`) and selects the reachable hospital with the lowest safe `eta_minutes`, setting `fallback_hospital_used = True` and `route_status = "HOSPITAL_FAILOVER"`.
   - Sets `is_rerouted = (safe_nodes != baseline_nodes)` and computes `detour_delta_minutes = round(safe_eta - baseline_eta, 2)`.
6. **`simulate_rainfall(self, rainfall_mm: float, origin=..., destination=..., overrides: dict[str, float] | None = None) -> tuple[RouteResult, list[UnderpassSensor]]`**
   - Computes `water_depth_cm` for each of the 5 Karachi underpasses from `rainfall_mm * drainage_factor`, applies any manual per-underpass depth overrides from UI sliders, and runs `find_safe_route`.
7. **`export_outputs(self, result: RouteResult, sensors: list[UnderpassSensor], ...)`**
   - Writes `outputs/flood_routing_output.json`, `outputs/safe_route.geojson`, and `outputs/preview_map.html` (standalone Folium map).
8. **Top-Level Helper & CLI:**
   - `compute_safe_route(rainfall_mm: float = 65.0, scenario: str | None = None, export: bool = True) -> dict`
   - `if __name__ == "__main__":` using `argparse` (`--scenario`, `--rainfall`, `--origin`, `--destination`, `--export`).

---

### Phase 4: Team Integration JSON Contract (`outputs/flood_routing_output.json`)
Ensure `flood_routing.py` outputs this exact schema for Sumaiya's `app.py`:
```json
{
  "module": "flood_routing",
  "version": "1.0.0",
  "corridor": "Shahrah-e-Faisal - Karsaz - JPMC Emergency Corridor, Karachi",
  "threshold_cm": 30.0,
  "scenario_name": "heavy_monsoon",
  "rainfall_mm": 65.0,
  "route_status": "SAFE_REROUTED",
  "is_rerouted": true,
  "fallback_hospital_used": false,
  "origin": {
    "id": "AMB-01",
    "name": "Shah Faisal / Drigh Road East Dispatch",
    "lat": 24.8825,
    "lon": 67.1320
  },
  "destination": {
    "id": "HOSP-01",
    "name": "Jinnah Postgraduate Medical Centre (JPMC)",
    "lat": 24.8505,
    "lon": 67.0482
  },
  "metrics": {
    "safe_distance_km": 11.42,
    "safe_eta_minutes": 18.6,
    "baseline_distance_km": 9.85,
    "baseline_eta_minutes": 13.2,
    "detour_delta_minutes": 5.4,
    "blocked_underpass_count": 5,
    "affected_edge_count": 42
  },
  "underpasses": [
    {
      "underpass_id": "UP-01",
      "name": "Drigh Road Underpass (Shahrah-e-Faisal)",
      "lat": 24.8812,
      "lon": 67.1188,
      "water_depth_cm": 55.2,
      "threshold_cm": 30.0,
      "status": "CLOSED",
      "edge_weight": "Infinity"
    }
  ],
  "routes": {
    "safe_path_coords": [[24.8825, 67.1320]],
    "baseline_path_coords": [[24.8825, 67.1320]]
  }
}
```

---

### Phase 5: Standalone Interactive Demo UI (`flood_demo_app.py`)
Build a clean, responsive Streamlit + Folium demo application (`streamlit run flood_demo_app.py`) showcasing Jawad's module:
1. **Header & Context Banner:** Displays *Rahguzar AI — Flood & Safe Ambulance Routing Engine* with the active rule badge: `Rule: Water Depth >= 30 cm -> Road CLOSED (Infinity Weight)`.
2. **Sidebar Controls:**
   - **Simulation Mode:** Radio toggle between *Preset Monsoon Scenario* (`dry_normal`, `light_shower`, `moderate_monsoon`, `heavy_monsoon`, `extreme_cloudburst`) and *Interactive Rainfall Slider* (`0 mm` to `120 mm`, step `5 mm`).
   - **Ambulance Dispatch Origin & Destination Hospital** dropdowns + `Enable Hospital Failover` checkbox.
   - **Per-Underpass Manual Water Level Overrides (Expander):** Individual `0–100 cm` sliders for `UP-01` through `UP-05` so judges can test blocking any single underpass live.
   - **Export Artifacts Button:** Triggers `router.export_outputs(...)` and confirms JSON/GeoJSON generation for `app.py`.
3. **KPI Summary Row (`st.columns(4)`):**
   - Metric 1: **Route Status** (`NORMAL CLEAR` / `SAFE REROUTED` / `HOSPITAL FAILOVER`)
   - Metric 2: **Safe ETA** (`XX.X min`, delta `+X.X min vs dry`)
   - Metric 3: **Safe Distance** (`XX.X km`)
   - Metric 4: **Closed Underpasses** (`X / 5 >= 30 cm`)
4. **Interactive Folium Map (`st_folium`, height `540px`):**
   - **Green Solid Polyline (`#16a34a`, weight `6`):** Active Safe Ambulance Route.
   - **Red Dashed Polyline (`#dc2626`, weight `4`, `dash_array="8, 8"`):** Blocked/Normal Dry Route (displayed whenever `is_rerouted` is `True` to highlight the avoided flooded underpasses).
   - **Underpass Markers:**
     - `CLOSED` ($\ge 30\text{ cm}$): Red `CircleMarker` + translucent `block_radius_m` red danger zone circle + popup with depth (`cm`) and `CLOSED (Infinity Weight)`.
     - `CAUTION` ($15\text{--}29.9\text{ cm}$): Orange `CircleMarker` + slowdown multiplier popup.
     - `CLEAR` ($< 15\text{ cm}$): Green `CircleMarker`.
   - **Origin Marker (Blue Ambulance Icon)** & **Hospital Markers (Red/Green Hospital Icon)**.
5. **Live Underpass Sensor Telemetry Table:** Displays all 5 underpasses with `Water Depth (cm)`, `30 cm Threshold`, `Status`, and `Routing Weight`.

---

### Phase 6: Automated Verification Suite (`tests/test_flood_routing.py`)
Write `pytest` unit tests covering:
1. `test_graph_and_csv_generation`: Confirms graph loads with $> 100$ nodes and CSV contains all 5 scenarios $\times$ 5 underpasses.
2. `test_exact_30cm_threshold_boundary`: Verifies `water_depth_cm = 29.9` produces finite weighted edges (`CAUTION`) while `water_depth_cm = 30.0` sets affected edges to `float("inf")` (`CLOSED`).
3. `test_dry_scenario_uses_direct_corridor`: Verifies `0 mm` rainfall yields `is_rerouted == False` and `blocked_underpass_count == 0`.
4. `test_heavy_monsoon_reroutes_around_flooded_underpasses`: Verifies `65 mm` rainfall yields `is_rerouted == True`, `route_status == "SAFE_REROUTED"`, and zero edges in `safe_nodes` belong to any closed underpass's `affected_edges`.
5. `test_hospital_failover_when_primary_isolated`: Blocks all edges around `JPMC` (`HOSP-01`) and verifies automatic failover to `AKUH` (`HOSP-02`) or `LNH` (`HOSP-03`) with `fallback_hospital_used == True`.
6. `test_json_and_geojson_contract`: Validates all required keys and types in `outputs/flood_routing_output.json` and valid GeoJSON geometry in `outputs/safe_route.geojson`.
7. `test_routing_latency_under_500ms`: Ensures cached route computation executes in $< 0.5\text{ seconds}$.
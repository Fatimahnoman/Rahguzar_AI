# Developer Task Checklist — Rahguzar AI (`flood_routing.py`)

> **Instructions for GitHub Copilot:** Read `context.md`, `plan.md`, and `task.md` completely before writing code. Implement every milestone below in order inside this empty repository using 100% free open-source tools (`$0` paid APIs), adhering strictly to the $\ge 30\text{ cm} \implies \infty$ edge-weight rule and `osmnx >= 2.0.0` conventions.

---

## Milestone 1: Repository Scaffolding & Dependencies
- [ ] **1.1** Create directory structure: `scripts/`, `data/`, `outputs/`, and `tests/` (with `__init__.py` in `scripts/` and `tests/`).
- [ ] **1.2** Create `requirements.txt` with pinned versions (`osmnx>=2.0.0,<3.0.0`, `networkx>=3.2.0`, `folium>=0.16.0`, `streamlit>=1.35.0`, `streamlit-folium>=0.20.0`, `pandas>=2.1.0`, `numpy>=1.26.0`, `geopandas>=0.14.0`, `shapely>=2.0.0`, `requests>=2.31.0`, `pytest>=8.0.0`).
- [ ] **1.3** Create `.gitignore` ignoring `__pycache__/`, `.pytest_cache/`, `.venv/`, and temporary OS files (do **not** ignore `data/karachi_corridor.graphml` or `data/underpass_water_levels.csv` so offline demos work immediately).

**Verification Criteria:** All folders and `requirements.txt` exist and install cleanly via `pip install -r requirements.txt`.

---

## Milestone 2: Open-Source Karachi Data Pipeline (`scripts/`)
- [ ] **2.1** Implement `scripts/fetch_osm_data.py`:
  - Download Karachi corridor drivable road network using `ox.graph_from_bbox(bbox=(67.0350, 24.8450, 67.1450, 24.9150), network_type="drive", simplify=True)`.
  - Extract largest strongly connected component (`ox.truncate.largest_component(G, strongly=True)`), add speeds (`ox.routing.add_edge_speeds`), and add travel times (`ox.routing.add_edge_travel_times`).
  - Cache graph to `data/karachi_corridor.graphml`.
  - Fetch hospital POIs (`amenity=hospital`) and merge with verified Karachi hospitals (`JPMC`, `AKUH`, `LNH`) into `data/hospitals_karachi.geojson`.
  - Include a deterministic synthetic grid graph fallback if Overpass API is offline.
- [ ] **2.2** Implement `scripts/generate_flood_data.py`:
  - Generate `data/underpass_water_levels.csv` for all 5 Karachi underpasses (`UP-01` Drigh Road, `UP-02` Karsaz, `UP-03` Shaheed-e-Millat, `UP-04` Nursery, `UP-05` Baloch Colony) across 5 scenarios (`dry_normal`, `light_shower`, `moderate_monsoon`, `heavy_monsoon`, `extreme_cloudburst`).
  - Add optional `--live` flag using the free Open-Meteo API (`https://api.open-meteo.com/v1/forecast`) with graceful fallback to CSV.

**Verification Criteria:** Running `python scripts/fetch_osm_data.py` and `python scripts/generate_flood_data.py` populates `data/karachi_corridor.graphml`, `data/hospitals_karachi.geojson`, and `data/underpass_water_levels.csv` with 25 valid rows.

---

## Milestone 3: Core Flood Routing Engine (`flood_routing.py`)
- [ ] **3.1** Implement `UnderpassSensor` and `RouteResult` dataclasses with exact status classification (`CLEAR` $< 15\text{ cm}$, `CAUTION` $15\text{--}29.9\text{ cm}$, `CLOSED` $\ge 30.0\text{ cm}$).
- [ ] **3.2** Implement `FloodRouter` class:
  - Auto-initialize missing graph/CSV data on startup if not yet generated.
  - Implement vectorized Haversine `get_affected_edges(lat, lon, radius_m)` to capture all bidirectional lanes/edges within each underpass's `block_radius_m`.
  - Implement `build_weighted_graph(sensors)` enforcing `weight = float("inf")` for `water_depth_cm >= 30.0` and `weight = base_time * (1 + 1.5 * depth / 30.0)` for `0 < water_depth_cm < 30.0`.
  - Implement `find_safe_route(...)` comparing dry baseline route vs. flood-safe route, extracting detailed road polyline coordinates, and supporting automatic hospital failover (`JPMC` $\rightarrow$ `AKUH` / `LNH`) if primary hospital access is completely flooded.
  - Implement `simulate_rainfall(rainfall_mm, ...)` and `export_outputs(...)` writing `outputs/flood_routing_output.json`, `outputs/safe_route.geojson`, and `outputs/preview_map.html`.
- [ ] **3.3** Expose `compute_safe_route(...)` top-level function for Sumaiya's `app.py` integration and add an `argparse` CLI (`--scenario`, `--rainfall`, `--export`).

**Verification Criteria:** Running `python flood_routing.py --scenario heavy_monsoon --export` prints route metrics and generates valid `outputs/flood_routing_output.json`, `outputs/safe_route.geojson`, and `outputs/preview_map.html`.

---

## Milestone 4: Standalone Interactive Demo UI (`flood_demo_app.py`)
- [ ] **4.1** Build `flood_demo_app.py` using `streamlit` and `streamlit-folium`:
  - Add sidebar controls for **Preset Scenario**, **Monsoon Rainfall Slider (`0–120 mm`)**, **Origin/Destination Selection**, **Hospital Failover Toggle**, and **Individual Underpass Depth Overrides (`0–100 cm`)**.
  - Render 4 top KPI cards (`Route Status`, `Safe ETA & Detour Delta`, `Safe Distance`, `Closed Underpasses`).
  - Render an interactive Folium map showing the **Green Safe Route**, **Red Dashed Blocked Baseline Route** (when rerouted), color-coded **Underpass Markers & Danger Radius Circles**, and **Ambulance / Hospital Markers**.
  - Display a live **Underpass Sensor Telemetry Table** and an **Export JSON/GeoJSON** button.

**Verification Criteria:** Running `streamlit run flood_demo_app.py` launches cleanly with zero errors, updates routes dynamically as the rainfall slider crosses the `30 cm` underpass threshold, and renders both polylines and underpass markers accurately.

---

## Milestone 5: Automated Testing & Documentation
- [ ] **5.1** Implement `tests/test_flood_routing.py` with 7 `pytest` tests verifying graph integrity, exact `29.9 cm` vs. `30.0 cm` boundary behavior, dry baseline routing, heavy monsoon rerouting around closed underpasses, hospital failover, JSON/GeoJSON schema compliance, and sub-500ms latency.
- [ ] **5.2** Write `README.md` documenting installation, architecture, mathematical formulas, CLI usage, Streamlit demo launch command, and integration instructions for Sumaiya's `app.py`.

**Verification Criteria:** Running `pytest -v` passes 100% of unit tests (`7 passed`).
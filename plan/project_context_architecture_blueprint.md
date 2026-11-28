# Project Context & Architecture Blueprint — Rahguzar AI (Flood Routing Engine)

## 1. Project Identity & Hackathon Context
- **Project Name:** Rahguzar AI — *Mehfooz Sarakein, Aasaan Safar* (100% Free Urban Resilience & Inclusive Mobility System)
- **Competition:** WFEO Hackathon 2027 — **Challenge 4: Resilient Urban & Territorial Transport Systems**
- **Budget & API Constraint:** Strictly **$0 (Zero Paid APIs)**. Do **not** use Google Maps API, OpenAI API, Mapbox paid tiers, or proprietary sensor APIs. Everything must run on 100% free, open-source Python libraries and open data (OpenStreetMap).
- **Repository Owner & Module:** **Jawad** — Lead Engineer for **Module 1: Flood & Safe Routing Engine (`flood_routing.py`)**.
- **Current Repo State:** Greenfield / empty repository. Copilot must scaffold all folders, scripts, tests, cached data generators, and a standalone Streamlit + Folium demo UI (`flood_demo_app.py`) to demonstrate and verify Module 1 end-to-end.

---

## 2. System Role & Team Integration Contract
Rahguzar AI combines three independent Python modules into one unified Streamlit + Folium dashboard (`app.py`):

| Team Member | Module / File | Responsibility | Interface with Jawad (`flood_routing.py`) |
| :--- | :--- | :--- | :--- |
| **1. Fatima** | Team Lead & Pitch | Repo coordination, pitch deck, 5-min demo video, Zilius submission | Uses `flood_demo_app.py` and `app.py` visuals for demo recording |
| **2. Jawad (You)** | `flood_routing.py` | Karachi OSM road graph, simulated underpass water CSV, NetworkX $\ge 30\text{ cm}$ rerouting engine, standalone preview UI | **Producer** of `FloodRouter`, `compute_safe_route()`, `outputs/flood_routing_output.json`, and `outputs/safe_route.geojson` |
| **3. Usama** | `pothole_ai.py` | YOLOv8 dashcam pothole detection + priority ranking JSON | Independent module; shares map coordinate conventions `(lat, lon)` |
| **4. Alishba** | `safety_audit.py` | Bus stop safety scoring ($0\text{--}100$) + written report | Independent module; uses route/corridor metrics in written report |
| **5. Sumaiya** | `app.py` | Master Streamlit + Folium dashboard integrating all 3 modules | **Consumer** of `flood_routing.py` callable API and JSON/GeoJSON outputs |

### Integration Requirements for `flood_routing.py`
1. **Callable Python API:** Must expose `FloodRouter` and `compute_safe_route(rainfall_mm: float, ...)` so `app.py` can dynamically recompute routes when the user drags the **Heavy Rain** sidebar slider.
2. **Static File Artifacts:** Must export `outputs/flood_routing_output.json` and `outputs/safe_route.geojson` so `app.py` can also load precomputed scenarios instantaneously with zero latency on Streamlit Community Cloud.

---

## 3. Core Mathematical & Domain Rules

### 3.1 Mandatory Flood Closure Rule (30 cm Threshold)
Every monitored underpass or low-lying road segment $i$ has a measured or simulated water depth $d_{\text{water}, i}$ in centimeters ($\text{cm}$):

$$
w(e) =
\begin{cases}
\infty & \text{if } d_{\text{water}, i} \ge 30.0\text{ cm} \quad (\text{Road CLOSED / Red}) \\
t_{\text{base}}(e) \times \left(1 + \alpha \cdot \dfrac{d_{\text{water}, i}}{30.0}\right) & \text{if } 0 < d_{\text{water}, i} < 30.0\text{ cm} \quad (\text{Caution / Slowdown, } \alpha = 1.5) \\
t_{\text{base}}(e) & \text{if } d_{\text{water}, i} = 0\text{ cm} \quad (\text{Clear / Normal Speed})
\end{cases}
$$

- Where $t_{\text{base}}(e) = \dfrac{\text{length}_m(e)}{v_{\text{freeflow}}(e)}$ is the baseline free-flow travel time in seconds.
- When $d_{\text{water}, i} \ge 30.0\text{ cm}$, all graph edges associated with underpass $i$ **must** be assigned `weight = float("inf")` and excluded from the active routing subgraph so NetworkX strictly forbids routing ambulances through submerged underpasses.

### 3.2 Rainfall-to-Underpass Depth Calibration Model
To drive dynamic simulations from a single **Monsoon Rainfall** slider ($R$ in $\text{mm}$), each underpass $i$ has a basin drainage factor $\beta_i \in (0, 1]$ reflecting bowl geometry and storm-drain capacity:

$$
d_{\text{water}, i} = \min\left(120.0, \; \text{round}(R \times \beta_i, \; 1)\right)
$$

---

## 4. Target Geographic Corridor & Verified Coordinates (Karachi, Pakistan)

### 4.1 OpenStreetMap Bounding Box
We model the **Shahrah-e-Faisal – Karsaz – Drigh Road – Stadium Road Emergency Hospital Corridor** in Karachi, Pakistan:
- **North Latitude:** `24.9150`
- **South Latitude:** `24.8450`
- **East Longitude:** `67.1450`
- **West Longitude:** `67.0350`
- **OSMnx v2.0+ Bounding Box Tuple `(west, south, east, north)`:** `(67.0350, 24.8450, 67.1450, 24.9150)`

### 4.2 Verified Ambulance Dispatch Hubs & Emergency Hospitals
| ID | Name | Role | Latitude | Longitude |
| :--- | :--- | :--- | :---: | :---: |
| `AMB-01` | Shah Faisal / Drigh Road East Dispatch | Default Ambulance Origin | `24.8825` | `67.1320` |
| `AMB-02` | Airport / Malir Halt Corridor Dispatch | Alternate Ambulance Origin | `24.8860` | `67.1390` |
| `HOSP-01` | Jinnah Postgraduate Medical Centre (JPMC) | Primary Destination Hospital | `24.8505` | `67.0482` |
| `HOSP-02` | Aga Khan University Hospital (AKUH) | Alternate Failover Hospital 1 | `24.8918` | `67.0747` |
| `HOSP-03` | Liaquat National Hospital (LNH) | Alternate Failover Hospital 2 | `24.8925` | `67.0678` |

### 4.3 Monitored Flood-Prone Underpasses & Choke Points
| ID | Underpass / Choke Point Name | Latitude | Longitude | Drainage Factor $\beta_i$ | Block Radius ($\text{m}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `UP-01` | Drigh Road Underpass (Shahrah-e-Faisal) | `24.8812` | `67.1188` | `0.85` | `130` |
| `UP-02` | Karsaz Underpass (Shahrah-e-Faisal / Habib Ibrahim Rd) | `24.8726` | `67.0908` | `0.90` | `130` |
| `UP-03` | Shaheed-e-Millat Underpass (Tariq Rd Link) | `24.8758` | `67.0655` | `0.80` | `110` |
| `UP-04` | Nursery / PECHS Low-Lying Depression | `24.8618` | `67.0652` | `0.75` | `120` |
| `UP-05` | Baloch Colony Flyover Underpass | `24.8655` | `67.0762` | `0.70` | `110` |

---

## 5. Open-Source Data Sources & Technology Stack
- **Python Version:** Python `3.10` or `3.11`
- **Open-Source Data Sources:**
  1. **OpenStreetMap (OSM) via `OSMnx`:** Drivable road graph (`network_type="drive"`) and hospital POIs (`amenity=hospital`) cached locally as `data/karachi_corridor.graphml`.
  2. **Synthetic Monsoon Sensor Dataset (`data/underpass_water_levels.csv`):** Deterministic multi-scenario dataset calibrated to Karachi monsoon cloudbursts ($0\text{ mm}$ to $100\text{ mm}$).
  3. **Open-Meteo Free Weather API (Optional Live Sync):** `https://api.open-meteo.com/v1/forecast` (zero API key) to pull live Karachi precipitation with automatic offline fallback to CSV.
- **Pinned Python Libraries (`requirements.txt`):**
  - `osmnx>=2.0.0,<3.0.0`
  - `networkx>=3.2.0`
  - `folium>=0.16.0`
  - `streamlit>=1.35.0`
  - `streamlit-folium>=0.20.0`
  - `pandas>=2.1.0`
  - `numpy>=1.26.0`
  - `geopandas>=0.14.0`
  - `shapely>=2.0.0`
  - `requests>=2.31.0`
  - `pytest>=8.0.0`

---

## 6. Critical GIS & Engineering Guardrails for Copilot
1. **OSMnx v2.0+ Bounding Box Order:** In `osmnx>=2.0.0`, `ox.graph_from_bbox` and `ox.features_from_bbox` take `bbox=(west, south, east, north)`. Never pass 4 separate positional float arguments or `(north, south, east, west)`.
2. **Coordinate Order Discipline:**
   - Folium maps, CSV columns, and user-facing tuples use `(lat, lon)`.
   - OSMnx `nearest_nodes(G, X=lon, Y=lat)`, `nearest_edges(G, X=lon, Y=lat)`, and GeoJSON coordinates use `(lon, lat)`.
3. **Radius-Based Bidirectional Edge Blocking:** Major Karachi arteries (such as Shahrah-e-Faisal) are modeled in OSM as dual-carriageway `MultiDiGraph` edges with parallel lanes and service roads. Blocking only a single `nearest_edge` allows Dijkstra to jump onto the opposite carriageway or slip lane inside the flooded underpass bowl. Always block **all** directed edges `(u, v, key)` whose midpoint or endpoints lie within `block_radius_m` of a flooded underpass ($\ge 30\text{ cm}$).
4. **Offline-First Caching:** Always check if `data/karachi_corridor.graphml` exists before calling Overpass API so unit tests and live Streamlit demos execute in $< 150\text{ ms}$ without internet dependency.
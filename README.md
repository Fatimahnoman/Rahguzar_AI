# Rahguzar AI — Flood & Safe Ambulance Routing

Rahguzar AI models flood-aware emergency routing on the Shahrah-e-Faisal–Karsaz–JPMC corridor in Karachi. The module uses free OpenStreetMap data where available, deterministic local flood telemetry, NetworkX routing, and a Streamlit/Folium demonstration. It requires no paid APIs or keys.

## Install

Use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Data pipeline

```powershell
python scripts\fetch_osm_data.py
python scripts\generate_flood_data.py
```

The fetcher caches the OSMnx v2 driving graph and hospital POIs. If Overpass is unavailable, it logs the acquisition failure and writes a deterministic, strongly connected 25×25 synthetic road grid plus the verified hospital locations. The telemetry generator creates 25 rows: five monsoon scenarios × five underpasses. Live Open-Meteo sync is optional:

```powershell
python scripts\generate_flood_data.py --live
```

The optional live request uses the free Open-Meteo forecast endpoint and preserves the deterministic scenarios if the request fails.

UP-01 is anchored to the midpoint of [OSM way 639477372](https://www.openstreetmap.org/way/639477372), tagged `tunnel=yes` and named Shaheed Munawar Suharwardi Underpass. This is also known as the Drigh Road Underpass ([reference](https://www.zameen.com/blog/underway-mega-projects-developments-karachi.html)). Keeping the configured 130 m closure radius aligned with this mapped underpass avoids expanding it to cover the prior mismatched point.

## Routing model

For rainfall \(R\) and underpass drainage factor \(\beta_i\), simulated water depth is:

```text
d_i = min(120, round(R × β_i, 1)) cm
```

At or above the 30 cm safety threshold, affected directed road edges receive infinite weight and are removed from the active routing graph. From 0 to below 30 cm, travel time is multiplied by `1 + 1.5 × depth / 30`; dry edges retain their free-flow travel time. The router finds affected edges by vectorized Haversine distance to edge midpoints and endpoints, closing parallel lanes and nearby connectors together.

## Run a scenario

```powershell
python flood_routing.py --scenario heavy_monsoon --export
python flood_routing.py --rainfall 40 --origin 24.8825,67.1320 --destination 24.8505,67.0482 --export
```

`--export` writes:

- `outputs/flood_routing_output.json` — versioned integration contract
- `outputs/safe_route.geojson` — safe and baseline route features
- `outputs/preview_map.html` — standalone Folium map

Python integration is available through `FloodRouter`, `UnderpassSensor`, and `compute_safe_route(rainfall_mm=65.0, scenario=None, export=True)` in `flood_routing.py`.

## Interactive demo

```powershell
streamlit run flood_demo_app.py
```

The demo supports preset scenarios and a rainfall slider, dispatch/hospital selection, failover, per-underpass overrides, route and sensor visualization, telemetry, and artifact export.

## Team integration

The JSON output includes route status, endpoints, safe/baseline travel metrics, affected/closed underpasses, and route coordinates. Coordinate conventions are `(lat, lon)` for Python/UI paths and `(lon, lat)` in GeoJSON. Import `compute_safe_route` for dynamic recomputation or consume the exported JSON and GeoJSON artifacts for a precomputed view.

## Tests

```powershell
pytest -v
```

The tests cover cached data integrity, the exact 29.9/30.0 cm boundary, dry and heavy-rain routing, hospital failover, JSON/GeoJSON outputs, and the 500 ms cached route target.

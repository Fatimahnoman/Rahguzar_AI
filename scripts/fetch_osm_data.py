"""Fetch and cache Karachi road-network and hospital data."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GRAPH_PATH = DATA_DIR / "karachi_corridor.graphml"
HOSPITALS_PATH = DATA_DIR / "hospitals_karachi.geojson"
KARACHI_BBOX = (67.0350, 24.8450, 67.1450, 24.9150)

HOSPITALS = [
    {
        "id": "HOSP-01",
        "name": "Jinnah Postgraduate Medical Centre (JPMC)",
        "lat": 24.8505,
        "lon": 67.0482,
    },
    {
        "id": "HOSP-02",
        "name": "Aga Khan University Hospital (AKUH)",
        "lat": 24.8918,
        "lon": 67.0747,
    },
    {
        "id": "HOSP-03",
        "name": "Liaquat National Hospital (LNH)",
        "lat": 24.8925,
        "lon": 67.0678,
    },
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def build_synthetic_fallback_graph(filepath: Path = GRAPH_PATH) -> nx.MultiDiGraph:
    """Create a deterministic, strongly connected road grid for offline use."""
    west, south, east, north = KARACHI_BBOX
    rows = 25
    columns = 25
    graph = nx.MultiDiGraph(crs="EPSG:4326", name="Karachi synthetic road grid")

    for row in range(rows):
        lat = south + (north - south) * row / (rows - 1)
        for column in range(columns):
            lon = west + (east - west) * column / (columns - 1)
            node = row * columns + column
            graph.add_node(node, x=lon, y=lat, street_count=4)

    def add_road_pair(
        start: int,
        end: int,
        speed_kph: float = 40.0,
        road_name: str = "Synthetic Karachi road",
    ) -> None:
        start_data = graph.nodes[start]
        end_data = graph.nodes[end]
        lat1, lon1 = start_data["y"], start_data["x"]
        lat2, lon2 = end_data["y"], end_data["x"]
        delta_lat = math.radians(lat2 - lat1)
        delta_lon = math.radians(lon2 - lon1)
        haversine = (
            math.sin(delta_lat / 2) ** 2
            + math.cos(math.radians(lat1))
            * math.cos(math.radians(lat2))
            * math.sin(delta_lon / 2) ** 2
        )
        length = 6_371_000 * 2 * math.asin(math.sqrt(haversine))
        for u, v in ((start, end), (end, start)):
            graph.add_edge(
                u,
                v,
                length=length,
                speed_kph=speed_kph,
                travel_time=length / (speed_kph * 1000 / 3600),
                highway="residential",
                name=road_name,
            )

    for row in range(rows):
        for column in range(columns):
            node = row * columns + column
            if column + 1 < columns:
                add_road_pair(node, node + 1)
            if row + 1 < rows:
                add_road_pair(node, node + columns)

    from scripts.generate_flood_data import UNDERPASSES

    locations = {
        "AMB-01": ("Shah Faisal / Drigh Road East Dispatch", 24.8825, 67.1320),
        **{
            item["underpass_id"]: (item["underpass_name"], item["lat"], item["lon"])
            for item in UNDERPASSES
        },
        **{
            hospital["id"]: (
                hospital["name"],
                hospital["lat"],
                hospital["lon"],
            )
            for hospital in HOSPITALS
        },
    }
    location_nodes: dict[str, int] = {}
    next_node = rows * columns
    for location_id, (name, lat, lon) in locations.items():
        location_nodes[location_id] = next_node
        graph.add_node(next_node, x=lon, y=lat, name=name, street_count=2)
        grid_nodes = np.asarray(list(range(rows * columns)))
        grid_lats = np.asarray([graph.nodes[node]["y"] for node in grid_nodes])
        grid_lons = np.asarray([graph.nodes[node]["x"] for node in grid_nodes])
        distance_sq = (grid_lats - lat) ** 2 + (
            (grid_lons - lon) * math.cos(math.radians(lat))
        ) ** 2
        nearest_grid_node = int(grid_nodes[int(distance_sq.argmin())])
        add_road_pair(next_node, nearest_grid_node, road_name="Synthetic connector road")
        next_node += 1

    spine = [
        "AMB-01",
        "UP-01",
        "UP-02",
        "UP-03",
        "UP-05",
        "UP-04",
        "HOSP-01",
    ]
    for start_id, end_id in zip(spine, spine[1:]):
        add_road_pair(
            location_nodes[start_id],
            location_nodes[end_id],
            speed_kph=70.0,
            road_name="Synthetic Shahrah-e-Faisal emergency corridor",
        )

    filepath.parent.mkdir(parents=True, exist_ok=True)
    import osmnx as ox

    ox.save_graphml(graph, filepath=filepath)
    LOGGER.info("Created offline synthetic graph at %s (%d nodes)", filepath, len(graph))
    return graph


def _hospital_feature(hospital: dict[str, object]) -> dict[str, object]:
    return {
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "coordinates": [hospital["lon"], hospital["lat"]],
        },
        "properties": {
            "id": hospital["id"],
            "name": hospital["name"],
            "amenity": "hospital",
            "source": "verified",
        },
    }


def _write_hospitals(osm_features: list[dict[str, object]] | None = None) -> None:
    features = list(osm_features or [])
    for hospital in HOSPITALS:
        features.append(_hospital_feature(hospital))
    HOSPITALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    HOSPITALS_PATH.write_text(
        json.dumps(
            {"type": "FeatureCollection", "features": features},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def fetch_osm_data(force: bool = False) -> Path:
    """Download and cache OSM data, falling back to the documented offline grid."""
    import osmnx as ox

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if GRAPH_PATH.exists() and HOSPITALS_PATH.exists() and not force:
        LOGGER.info("Using cached Karachi data")
        return GRAPH_PATH

    ox.settings.requests_timeout = 30
    if force or not GRAPH_PATH.exists():
        try:
            graph = ox.graph_from_bbox(
                bbox=KARACHI_BBOX,
                network_type="drive",
                simplify=True,
            )
            graph = ox.truncate.largest_component(graph, strongly=True)
            graph = ox.routing.add_edge_speeds(graph, fallback=40.0)
            graph = ox.routing.add_edge_travel_times(graph)
            for _, _, _, data in graph.edges(keys=True, data=True):
                data["is_osm_underpass"] = (
                    str(data.get("tunnel", "")).lower() == "yes"
                    or str(data.get("layer", "")) == "-1"
                )
            ox.save_graphml(graph, filepath=GRAPH_PATH)
            LOGGER.info("Cached OSM road graph (%d nodes)", len(graph))
        except Exception as error:
            LOGGER.warning(
                "OpenStreetMap road acquisition failed (%s); using the offline synthetic grid.",
                error,
            )
            build_synthetic_fallback_graph(GRAPH_PATH)

    if force or not HOSPITALS_PATH.exists():
        osm_features = []
        try:
            hospitals = ox.features.features_from_bbox(
                bbox=KARACHI_BBOX,
                tags={"amenity": "hospital"},
            )
            osm_features = json.loads(hospitals.to_json()).get("features", [])
        except Exception as error:
            LOGGER.warning(
                "OpenStreetMap hospital acquisition failed (%s); retaining verified hospitals.",
                error,
            )
        _write_hospitals(osm_features)
    return GRAPH_PATH


if __name__ == "__main__":
    fetch_osm_data()

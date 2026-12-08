"""Flood-aware ambulance routing for the Shahrah-e-Faisal corridor in Karachi."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import math
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import folium
import networkx as nx
import numpy as np
import osmnx as ox
from folium import plugins
from shapely.geometry import LineString, mapping

from scripts.fetch_osm_data import (
    HOSPITALS,
    ROOT,
    build_synthetic_fallback_graph,
    fetch_osm_data,
)
from scripts.generate_flood_data import DATA_PATH, SCENARIOS, UNDERPASSES, generate_flood_data

LOGGER = logging.getLogger(__name__)


def _synchronized(method):
    """Serialize methods that mutate the router's reusable working graph."""

    @functools.wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._route_lock:
            return method(self, *args, **kwargs)

    return wrapped


DEFAULT_ORIGIN = (24.8825, 67.1320)
DEFAULT_DESTINATION = (24.8505, 67.0482)
THRESHOLD_CM = 30.0
SLOWDOWN_FACTOR = 1.5
CORRIDOR_NAME = "Shahrah-e-Faisal - Karsaz - JPMC Emergency Corridor, Karachi"
DISPATCH_HUBS = [
    {
        "id": "AMB-01",
        "name": "Shah Faisal / Drigh Road East Dispatch",
        "lat": 24.8825,
        "lon": 67.1320,
    },
    {
        "id": "AMB-02",
        "name": "Airport / Malir Halt Corridor Dispatch",
        "lat": 24.8860,
        "lon": 67.1390,
    },
]
ALTERNATE_HOSPITALS = HOSPITALS[1:]
LOCATION_BY_ID = {item["id"]: item for item in DISPATCH_HUBS + HOSPITALS}


@dataclass
class UnderpassSensor:
    underpass_id: str
    name: str
    lat: float
    lon: float
    water_depth_cm: float
    drainage_factor: float = 0.85
    block_radius_m: float = 120.0
    threshold_cm: float = THRESHOLD_CM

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
    origin: dict[str, Any]
    destination: dict[str, Any]
    route_status: str
    is_rerouted: bool
    fallback_hospital_used: bool
    distance_km: float
    eta_minutes: float
    baseline_distance_km: float
    baseline_eta_minutes: float
    detour_delta_minutes: float
    blocked_underpasses: list[dict[str, Any]]
    caution_underpasses: list[dict[str, Any]]
    clear_underpasses: list[dict[str, Any]]
    path_nodes: list[Any]
    path_coords: list[list[float]]
    baseline_coords: list[list[float]]
    affected_edge_count: int


def _validate_nonnegative(value: float, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


class FloodRouter:
    """Load a cached road graph and compute flood-safe shortest-time routes."""

    def __init__(
        self,
        graph_path: str | Path = ROOT / "data" / "karachi_corridor.graphml",
        water_csv_path: str | Path = DATA_PATH,
        threshold_cm: float = THRESHOLD_CM,
    ) -> None:
        self.graph_path = Path(graph_path)
        self.water_csv_path = Path(water_csv_path)
        self.threshold_cm = _validate_nonnegative(threshold_cm, "threshold_cm")
        if self.threshold_cm == 0:
            raise ValueError("threshold_cm must be greater than zero")
        if not self.graph_path.exists():
            default_graph = ROOT / "data" / "karachi_corridor.graphml"
            if self.graph_path.resolve() == default_graph.resolve():
                fetch_osm_data()
            else:
                build_synthetic_fallback_graph(self.graph_path)
        if not self.water_csv_path.exists():
            generate_flood_data(output_path=self.water_csv_path)
        self.base_graph = ox.load_graphml(filepath=self.graph_path)
        if not isinstance(self.base_graph, nx.MultiDiGraph):
            raise TypeError("The cached road graph must be a NetworkX MultiDiGraph")
        if not self.base_graph:
            raise ValueError(f"The cached road graph is empty: {self.graph_path}")
        self._prepare_edge_index()
        self._working_graph = self.base_graph.copy()
        for _, _, _, data in self._working_graph.edges(keys=True, data=True):
            data["weight"] = float(data.get("travel_time", 10.0))
            data["flood_status"] = "CLEAR"
        self._modified_edges: set[tuple[Any, Any, Any]] = set()
        self._baseline_cache: dict[tuple[Any, Any], tuple[list[Any], list[list[float]], float, float]] = {}
        self._route_lock = threading.Lock()

    def _prepare_edge_index(self) -> None:
        self._node_ids = list(self.base_graph.nodes)
        self._node_lat = np.asarray(
            [float(self.base_graph.nodes[node]["y"]) for node in self._node_ids]
        )
        self._node_lon = np.asarray(
            [float(self.base_graph.nodes[node]["x"]) for node in self._node_ids]
        )
        self._edge_keys: list[tuple[Any, Any, Any]] = []
        midpoint_lat: list[float] = []
        midpoint_lon: list[float] = []
        start_lat: list[float] = []
        start_lon: list[float] = []
        end_lat: list[float] = []
        end_lon: list[float] = []
        for u, v, key, data in self.base_graph.edges(keys=True, data=True):
            u_data = self.base_graph.nodes[u]
            v_data = self.base_graph.nodes[v]
            lat1, lon1 = float(u_data["y"]), float(u_data["x"])
            lat2, lon2 = float(v_data["y"]), float(v_data["x"])
            geometry = data.get("geometry")
            if geometry is not None and not geometry.is_empty:
                midpoint = geometry.interpolate(0.5, normalized=True)
                mid_lon, mid_lat = midpoint.x, midpoint.y
            else:
                mid_lat, mid_lon = (lat1 + lat2) / 2, (lon1 + lon2) / 2
            self._edge_keys.append((u, v, key))
            midpoint_lat.append(mid_lat)
            midpoint_lon.append(mid_lon)
            start_lat.append(lat1)
            start_lon.append(lon1)
            end_lat.append(lat2)
            end_lon.append(lon2)
        self._edge_mid_lat = np.asarray(midpoint_lat)
        self._edge_mid_lon = np.asarray(midpoint_lon)
        self._edge_start_lat = np.asarray(start_lat)
        self._edge_start_lon = np.asarray(start_lon)
        self._edge_end_lat = np.asarray(end_lat)
        self._edge_end_lon = np.asarray(end_lon)

    @staticmethod
    def _haversine_m(
        lat: float,
        lon: float,
        other_lats: np.ndarray,
        other_lons: np.ndarray,
    ) -> np.ndarray:
        lat1 = np.radians(lat)
        lat2 = np.radians(other_lats)
        delta_lat = lat2 - lat1
        delta_lon = np.radians(other_lons - lon)
        value = (
            np.sin(delta_lat / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2
        )
        return 6_371_000 * 2 * np.arcsin(np.sqrt(np.clip(value, 0.0, 1.0)))

    def get_affected_edges(self, lat: float, lon: float, radius_m: float) -> list[tuple]:
        """Return directed road edges near a sensor, including either endpoint."""
        radius = _validate_nonnegative(radius_m, "radius_m")
        within_radius = (
            (self._haversine_m(lat, lon, self._edge_mid_lat, self._edge_mid_lon) <= radius)
            | (self._haversine_m(lat, lon, self._edge_start_lat, self._edge_start_lon) <= radius)
            | (self._haversine_m(lat, lon, self._edge_end_lat, self._edge_end_lon) <= radius)
        )
        return [
            self._edge_keys[index]
            for index in np.flatnonzero(within_radius)
        ]

    def _apply_flood_weights(
        self,
        graph: nx.MultiDiGraph,
        sensors: list[UnderpassSensor],
        modified_edges: set[tuple[Any, Any, Any]] | None = None,
    ) -> tuple[set[tuple[Any, Any, Any]], set[tuple[Any, Any, Any]], set[tuple[Any, Any, Any]]]:
        """Apply sensor weights to a graph, resetting only previously modified edges."""
        if modified_edges is None:
            for _, _, _, data in graph.edges(keys=True, data=True):
                data["weight"] = float(data.get("travel_time", 10.0))
                data["flood_status"] = "CLEAR"
            modified_edges = set()
        else:
            for u, v, key in modified_edges:
                data = graph[u][v][key]
                data["weight"] = float(data.get("travel_time", 10.0))
                data["flood_status"] = "CLEAR"
            modified_edges.clear()

        affected_edges: set[tuple[Any, Any, Any]] = set()
        closed_edges: set[tuple[Any, Any, Any]] = set()
        for sensor in sensors:
            depth = _validate_nonnegative(sensor.water_depth_cm, "water_depth_cm")
            sensor_edges = self.get_affected_edges(
                sensor.lat,
                sensor.lon,
                sensor.block_radius_m,
            )
            affected_edges.update(sensor_edges)
            if depth >= self.threshold_cm:
                closed_edges.update(sensor_edges)
                for u, v, key in sensor_edges:
                    data = graph[u][v][key]
                    data["weight"] = float("inf")
                    data["flood_status"] = "CLOSED"
            elif depth > 0:
                penalty = 1.0 + SLOWDOWN_FACTOR * (depth / self.threshold_cm)
                for u, v, key in sensor_edges:
                    data = graph[u][v][key]
                    if data["flood_status"] != "CLOSED":
                        base_time = float(data.get("travel_time", 10.0))
                        data["weight"] = max(data["weight"], base_time * penalty)
                        data["flood_status"] = "CAUTION"
        modified_edges.update(affected_edges)
        return affected_edges, closed_edges, modified_edges

    def build_weighted_graph(
        self,
        sensors: list[UnderpassSensor],
    ) -> tuple[nx.MultiDiGraph, int]:
        """Return an independent flood-weighted copy of the road graph."""
        graph = self.base_graph.copy()
        affected_edges, _, _ = self._apply_flood_weights(graph, sensors)
        return graph, len(affected_edges)

    @staticmethod
    def _location(value: tuple[float, float] | dict[str, Any], role: str) -> dict[str, Any]:
        if isinstance(value, dict):
            if "lat" not in value or "lon" not in value:
                raise ValueError(f"{role} must include lat and lon")
            return dict(value)
        lat, lon = value
        matched = next(
            (
                item
                for item in LOCATION_BY_ID.values()
                if math.isclose(lat, item["lat"], abs_tol=1e-6)
                and math.isclose(lon, item["lon"], abs_tol=1e-6)
            ),
            None,
        )
        if matched:
            return dict(matched)
        return {"id": role.upper(), "name": role.title(), "lat": float(lat), "lon": float(lon)}

    def _nearest_node(self, graph: nx.MultiDiGraph, location: dict[str, Any]) -> Any:
        distances = self._haversine_m(
            float(location["lat"]),
            float(location["lon"]),
            self._node_lat,
            self._node_lon,
        )
        return self._node_ids[int(np.argmin(distances))]

    def _extract_path_geometry(
        self,
        graph: nx.MultiDiGraph,
        nodes: list[Any],
        weight: str = "weight",
    ) -> tuple[list[list[float]], float, float]:
        coordinates: list[list[float]] = []
        distance_m = 0.0
        eta_seconds = 0.0
        for u, v in zip(nodes, nodes[1:]):
            parallel_edges = graph.get_edge_data(u, v)
            if not parallel_edges:
                continue
            key, data = min(
                parallel_edges.items(),
                key=lambda item: float(item[1].get(weight, float("inf"))),
            )
            del key
            distance_m += float(data.get("length", 0.0))
            eta_seconds += float(data.get(weight, data.get("travel_time", 0.0)))
            geometry = data.get("geometry")
            if geometry is not None and not geometry.is_empty:
                lines = list(geometry.geoms) if geometry.geom_type == "MultiLineString" else [geometry]
                segment: list[tuple[float, float]] = []
                for line in lines:
                    points = list(line.coords)
                    if segment and points and segment[-1] == points[0]:
                        segment.extend(points[1:])
                    else:
                        segment.extend(points)
                if len(segment) > 1:
                    u_data, v_data = graph.nodes[u], graph.nodes[v]
                    start_distance = (segment[0][0] - u_data["x"]) ** 2 + (
                        segment[0][1] - u_data["y"]
                    ) ** 2
                    end_distance = (segment[0][0] - v_data["x"]) ** 2 + (
                        segment[0][1] - v_data["y"]
                    ) ** 2
                    if start_distance > end_distance:
                        segment.reverse()
                    edge_coords = [[float(lat), float(lon)] for lon, lat in segment]
                else:
                    edge_coords = []
            else:
                edge_coords = [
                    [float(graph.nodes[u]["y"]), float(graph.nodes[u]["x"])],
                    [float(graph.nodes[v]["y"]), float(graph.nodes[v]["x"])],
                ]
            if coordinates and edge_coords and coordinates[-1] == edge_coords[0]:
                coordinates.extend(edge_coords[1:])
            else:
                coordinates.extend(edge_coords)
        return coordinates, distance_m / 1000, eta_seconds / 60

    @staticmethod
    def _sensor_lists(sensors: list[UnderpassSensor]) -> tuple[list[dict[str, Any]], ...]:
        categories: dict[str, list[dict[str, Any]]] = {
            "CLOSED": [],
            "CAUTION": [],
            "CLEAR": [],
        }
        for sensor in sensors:
            categories[sensor.status].append(asdict(sensor))
        return categories["CLOSED"], categories["CAUTION"], categories["CLEAR"]

    @_synchronized
    def find_safe_route(
        self,
        origin: tuple[float, float] | dict[str, Any] = DEFAULT_ORIGIN,
        destination: tuple[float, float] | dict[str, Any] = DEFAULT_DESTINATION,
        sensors: list[UnderpassSensor] | None = None,
        scenario_name: str = "custom",
        rainfall_mm: float = 0.0,
        allow_hospital_failover: bool = True,
    ) -> RouteResult:
        rainfall_mm = _validate_nonnegative(rainfall_mm, "rainfall_mm")
        sensors = sensors or []
        origin_info = self._location(origin, "origin")
        destination_info = self._location(destination, "destination")
        origin_node = self._nearest_node(self.base_graph, origin_info)
        baseline_destination_node = self._nearest_node(self.base_graph, destination_info)
        baseline_key = (origin_node, baseline_destination_node)
        cached_baseline = self._baseline_cache.get(baseline_key)
        if cached_baseline is None:
            baseline_nodes = nx.shortest_path(
                self.base_graph,
                origin_node,
                baseline_destination_node,
                weight="travel_time",
            )
            baseline_coords, baseline_distance, baseline_eta = self._extract_path_geometry(
                self.base_graph,
                baseline_nodes,
                weight="travel_time",
            )
            cached_baseline = (baseline_nodes, baseline_coords, baseline_distance, baseline_eta)
            self._baseline_cache[baseline_key] = cached_baseline
        baseline_nodes, baseline_coords, baseline_distance, baseline_eta = cached_baseline
        affected, closed_edges, self._modified_edges = self._apply_flood_weights(
            self._working_graph, sensors, self._modified_edges
        )
        affected_count = len(affected)
        active_graph = self._working_graph
        # Remove closed edges for the search: NetworkX Dijkstra will still relax
        # infinite-weight edges when they are the only way to reach a node.
        saved_closed_edges = [
            (u, v, key, dict(active_graph[u][v][key])) for u, v, key in closed_edges
        ]
        active_graph.remove_edges_from(closed_edges)

        selected_destination = destination_info
        selected_destination_node = baseline_destination_node
        fallback_used = False
        try:
            try:
                safe_nodes = nx.shortest_path(
                    active_graph,
                    origin_node,
                    selected_destination_node,
                    weight="weight",
                )
                route_status = "NORMAL_CLEAR"
            except nx.NetworkXNoPath:
                safe_nodes = []
                route_status = "NO_SAFE_PATH"
                if allow_hospital_failover:
                    candidates = []
                    for hospital in ALTERNATE_HOSPITALS:
                        hospital_node = self._nearest_node(self.base_graph, hospital)
                        try:
                            candidate_nodes = nx.shortest_path(
                                active_graph,
                                origin_node,
                                hospital_node,
                                weight="weight",
                            )
                        except nx.NetworkXNoPath:
                            continue
                        _, _, candidate_eta = self._extract_path_geometry(
                            active_graph,
                            candidate_nodes,
                        )
                        candidates.append((candidate_eta, hospital, hospital_node, candidate_nodes))
                    if candidates:
                        _, selected_destination, selected_destination_node, safe_nodes = min(
                            candidates,
                            key=lambda candidate: candidate[0],
                        )
                        fallback_used = True
                        route_status = "HOSPITAL_FAILOVER"
        finally:
            for u, v, key, data in saved_closed_edges:
                active_graph.add_edge(u, v, key=key, **data)

        if safe_nodes:
            safe_coords, safe_distance, safe_eta = self._extract_path_geometry(
                active_graph,
                safe_nodes,
            )
            rerouted = safe_nodes != baseline_nodes
            if not fallback_used:
                route_status = "SAFE_REROUTED" if rerouted else "NORMAL_CLEAR"
            detour_delta = round(safe_eta - baseline_eta, 2)
        else:
            safe_coords, safe_distance, safe_eta = [], 0.0, 0.0
            rerouted = True
            detour_delta = 0.0
        blocked, caution, clear = self._sensor_lists(sensors)
        return RouteResult(
            scenario_name=scenario_name,
            rainfall_mm=rainfall_mm,
            origin=origin_info,
            destination=selected_destination,
            route_status=route_status,
            is_rerouted=rerouted,
            fallback_hospital_used=fallback_used,
            distance_km=round(safe_distance, 3),
            eta_minutes=round(safe_eta, 2),
            baseline_distance_km=round(baseline_distance, 3),
            baseline_eta_minutes=round(baseline_eta, 2),
            detour_delta_minutes=detour_delta,
            blocked_underpasses=blocked,
            caution_underpasses=caution,
            clear_underpasses=clear,
            path_nodes=list(safe_nodes),
            path_coords=safe_coords,
            baseline_coords=baseline_coords,
            affected_edge_count=affected_count,
        )

    def simulate_rainfall(
        self,
        rainfall_mm: float,
        origin: tuple[float, float] | dict[str, Any] = DEFAULT_ORIGIN,
        destination: tuple[float, float] | dict[str, Any] = DEFAULT_DESTINATION,
        overrides: dict[str, float] | None = None,
        allow_hospital_failover: bool = True,
    ) -> tuple[RouteResult, list[UnderpassSensor]]:
        rainfall_mm = _validate_nonnegative(rainfall_mm, "rainfall_mm")
        overrides = overrides or {}
        sensors: list[UnderpassSensor] = []
        for item in UNDERPASSES:
            depth = min(120.0, round(rainfall_mm * item["drainage_factor"], 1))
            if item["underpass_id"] in overrides:
                depth = _validate_nonnegative(
                    overrides[item["underpass_id"]],
                    f"{item['underpass_id']} override",
                )
                if depth > 120:
                    raise ValueError("Manual water-depth overrides must not exceed 120 cm")
            sensors.append(
                UnderpassSensor(
                    underpass_id=item["underpass_id"],
                    name=item["underpass_name"],
                    lat=item["lat"],
                    lon=item["lon"],
                    water_depth_cm=depth,
                    drainage_factor=item["drainage_factor"],
                    block_radius_m=float(item["block_radius_m"]),
                    threshold_cm=self.threshold_cm,
                )
            )
        scenario_name = next(
            (name for name, value in SCENARIOS if math.isclose(rainfall_mm, value)),
            "custom",
        )
        result = self.find_safe_route(
            origin=origin,
            destination=destination,
            sensors=sensors,
            scenario_name=scenario_name,
            rainfall_mm=rainfall_mm,
            allow_hospital_failover=allow_hospital_failover,
        )
        return result, sensors

    def export_outputs(
        self,
        result: RouteResult,
        sensors: list[UnderpassSensor],
        output_dir: str | Path = ROOT / "outputs",
    ) -> dict[str, Path]:
        """Write the integration JSON, route GeoJSON, and standalone map."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "flood_routing_output.json"
        geojson_path = output_dir / "safe_route.geojson"
        html_path = output_dir / "preview_map.html"
        blocked_ids = {sensor["underpass_id"] for sensor in result.blocked_underpasses}
        underpass_details = []
        for sensor in sensors:
            underpass_details.append(
                {
                    "underpass_id": sensor.underpass_id,
                    "name": sensor.name,
                    "lat": sensor.lat,
                    "lon": sensor.lon,
                    "water_depth_cm": sensor.water_depth_cm,
                    "threshold_cm": self.threshold_cm,
                    "status": sensor.status,
                    "edge_weight": "Infinity" if sensor.underpass_id in blocked_ids else "Finite",
                }
            )
        payload = {
            "module": "flood_routing",
            "version": "1.0.0",
            "corridor": CORRIDOR_NAME,
            "threshold_cm": self.threshold_cm,
            "scenario_name": result.scenario_name,
            "rainfall_mm": result.rainfall_mm,
            "route_status": result.route_status,
            "is_rerouted": result.is_rerouted,
            "fallback_hospital_used": result.fallback_hospital_used,
            "origin": result.origin,
            "destination": result.destination,
            "metrics": {
                "safe_distance_km": result.distance_km,
                "safe_eta_minutes": result.eta_minutes,
                "baseline_distance_km": result.baseline_distance_km,
                "baseline_eta_minutes": result.baseline_eta_minutes,
                "detour_delta_minutes": result.detour_delta_minutes,
                "blocked_underpass_count": len(result.blocked_underpasses),
                "affected_edge_count": result.affected_edge_count,
            },
            "underpasses": underpass_details,
            "routes": {
                "safe_path_coords": result.path_coords,
                "baseline_path_coords": result.baseline_coords,
            },
        }
        json_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")

        features = []
        for name, coords, color in (
            ("safe_route", result.path_coords, "#16a34a"),
            ("baseline_route", result.baseline_coords, "#dc2626"),
        ):
            if len(coords) >= 2:
                features.append(
                    {
                        "type": "Feature",
                        "properties": {"route": name, "color": color},
                        "geometry": mapping(
                            LineString([(lon, lat) for lat, lon in coords])
                        ),
                    }
                )
        geojson_path.write_text(
            json.dumps(
                {"type": "FeatureCollection", "features": features},
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        center = [
            (result.origin["lat"] + result.destination["lat"]) / 2,
            (result.origin["lon"] + result.destination["lon"]) / 2,
        ]
        map_view = folium.Map(location=center, zoom_start=13, control_scale=True)
        if result.path_coords:
            folium.PolyLine(
                result.path_coords,
                color="#16a34a",
                weight=6,
                tooltip="Safe ambulance route",
            ).add_to(map_view)
        if result.is_rerouted and result.baseline_coords:
            folium.PolyLine(
                result.baseline_coords,
                color="#dc2626",
                weight=4,
                dash_array="8, 8",
                tooltip="Dry baseline route",
            ).add_to(map_view)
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
                    fill_opacity=0.12,
                ).add_to(map_view)
            folium.CircleMarker(
                [sensor.lat, sensor.lon],
                radius=7,
                color=color,
                fill=True,
                fill_color=color,
                popup=(
                    f"{sensor.name}: {sensor.water_depth_cm:.1f} cm — "
                    f"{sensor.status}"
                ),
            ).add_to(map_view)
        folium.Marker(
            [result.origin["lat"], result.origin["lon"]],
            tooltip=result.origin["name"],
            icon=folium.Icon(color="blue", icon="truck", prefix="fa"),
        ).add_to(map_view)
        folium.Marker(
            [result.destination["lat"], result.destination["lon"]],
            tooltip=result.destination["name"],
            icon=folium.Icon(color="red", icon="plus-square", prefix="fa"),
        ).add_to(map_view)
        plugins.Fullscreen().add_to(map_view)
        map_view.save(html_path)
        return {"json": json_path, "geojson": geojson_path, "map": html_path}


def compute_safe_route(
    rainfall_mm: float = 65.0,
    scenario: str | None = None,
    export: bool = True,
    origin: tuple[float, float] | dict[str, Any] = DEFAULT_ORIGIN,
    destination: tuple[float, float] | dict[str, Any] = DEFAULT_DESTINATION,
    overrides: dict[str, float] | None = None,
    allow_hospital_failover: bool = True,
) -> dict[str, Any]:
    """Convenience integration API; returns the JSON-compatible route contract."""
    router = FloodRouter()
    if scenario is not None:
        scenario_values = dict(SCENARIOS)
        if scenario not in scenario_values:
            raise ValueError(f"Unknown scenario {scenario!r}; choose from {sorted(scenario_values)}")
        rainfall_mm = scenario_values[scenario]
    result, sensors = router.simulate_rainfall(
        rainfall_mm,
        origin=origin,
        destination=destination,
        overrides=overrides,
        allow_hospital_failover=allow_hospital_failover,
    )
    paths = router.export_outputs(result, sensors) if export else {}
    if paths:
        return json.loads(paths["json"].read_text(encoding="utf-8"))
    with TemporaryDirectory() as temporary_directory:
        temporary_outputs = router.export_outputs(result, sensors, temporary_directory)
        return json.loads(temporary_outputs["json"].read_text(encoding="utf-8"))


def _parse_coordinate(value: str) -> tuple[float, float]:
    try:
        lat, lon = (float(part.strip()) for part in value.split(",", maxsplit=1))
    except (ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError("Coordinates must use 'latitude,longitude'") from error
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise argparse.ArgumentTypeError("Latitude/longitude is outside valid bounds")
    return lat, lon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[name for name, _ in SCENARIOS])
    parser.add_argument("--rainfall", type=float, default=65.0, help="Rainfall in mm")
    parser.add_argument("--origin", type=_parse_coordinate, default=DEFAULT_ORIGIN)
    parser.add_argument("--destination", type=_parse_coordinate, default=DEFAULT_DESTINATION)
    parser.add_argument("--export", action="store_true", help="Write JSON, GeoJSON, and HTML outputs")
    args = parser.parse_args()
    result = compute_safe_route(
        rainfall_mm=args.rainfall,
        scenario=args.scenario,
        export=args.export,
        origin=args.origin,
        destination=args.destination,
    )
    LOGGER.info(
        "%s: %.1f km, %.1f min (dry %.1f min; detour %+0.1f min)",
        result["route_status"],
        result["metrics"]["safe_distance_km"],
        result["metrics"]["safe_eta_minutes"],
        result["metrics"]["baseline_eta_minutes"],
        result["metrics"]["detour_delta_minutes"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()

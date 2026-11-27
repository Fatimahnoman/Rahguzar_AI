"""Focused verification of the flood data pipeline and routing contract."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from flood_routing import FloodRouter, UnderpassSensor, compute_safe_route
from scripts.generate_flood_data import SCENARIOS, UNDERPASSES

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def router() -> FloodRouter:
    return FloodRouter()


def test_graph_and_csv_generation(router: FloodRouter) -> None:
    graph = router.base_graph
    assert len(graph) > 100
    assert isinstance(graph, nx.MultiDiGraph)
    water_data = pd.read_csv(router.water_csv_path)
    assert len(water_data) == len(SCENARIOS) * len(UNDERPASSES)
    assert set(water_data["scenario_id"]) == {name for name, _ in SCENARIOS}
    assert water_data.groupby("scenario_id")["underpass_id"].nunique().eq(5).all()


def test_every_underpass_maps_to_road_edges(router: FloodRouter) -> None:
    for underpass in UNDERPASSES:
        edges = router.get_affected_edges(
            underpass["lat"],
            underpass["lon"],
            underpass["block_radius_m"],
        )
        assert edges, f"{underpass['underpass_id']} has no mapped road edges"


def test_exact_30cm_threshold_boundary(router: FloodRouter) -> None:
    underpass = UNDERPASSES[1]
    near_threshold = UnderpassSensor(
        underpass_id=underpass["underpass_id"],
        name=underpass["underpass_name"],
        lat=underpass["lat"],
        lon=underpass["lon"],
        water_depth_cm=29.9,
        block_radius_m=underpass["block_radius_m"],
    )
    closed = UnderpassSensor(
        **{
            **near_threshold.__dict__,
            "water_depth_cm": 30.0,
        }
    )
    cautious_graph, _ = router.build_weighted_graph([near_threshold])
    closed_graph, _ = router.build_weighted_graph([closed])
    affected = router.get_affected_edges(
        underpass["lat"],
        underpass["lon"],
        underpass["block_radius_m"],
    )
    assert affected
    assert all(
        math.isfinite(cautious_graph[u][v][key]["weight"])
        and cautious_graph[u][v][key]["flood_status"] == "CAUTION"
        for u, v, key in affected
    )
    assert all(
        closed_graph[u][v][key]["weight"] == float("inf")
        and closed_graph[u][v][key]["flood_status"] == "CLOSED"
        for u, v, key in affected
    )


def test_drigh_road_closure_reroutes_ambulance(router: FloodRouter) -> None:
    underpass = UNDERPASSES[0]
    sensor = UnderpassSensor(
        underpass_id=underpass["underpass_id"],
        name=underpass["underpass_name"],
        lat=underpass["lat"],
        lon=underpass["lon"],
        water_depth_cm=30.0,
        drainage_factor=underpass["drainage_factor"],
        block_radius_m=underpass["block_radius_m"],
    )
    affected = router.get_affected_edges(
        sensor.lat,
        sensor.lon,
        sensor.block_radius_m,
    )
    weighted_graph, _ = router.build_weighted_graph([sensor])
    assert affected
    assert all(
        weighted_graph[u][v][key]["weight"] == float("inf")
        for u, v, key in affected
    )

    result = router.find_safe_route(
        sensors=[sensor],
        allow_hospital_failover=False,
    )
    assert result.is_rerouted
    assert result.route_status == "SAFE_REROUTED"


def test_dry_scenario_uses_direct_corridor(router: FloodRouter) -> None:
    result, sensors = router.simulate_rainfall(0.0, allow_hospital_failover=False)
    assert not result.is_rerouted
    assert result.route_status == "NORMAL_CLEAR"
    assert result.blocked_underpasses == []
    assert all(sensor.water_depth_cm == 0 for sensor in sensors)


def test_heavy_monsoon_reroutes_around_flooded_underpasses(router: FloodRouter) -> None:
    result, sensors = router.simulate_rainfall(65.0, allow_hospital_failover=False)
    assert result.is_rerouted
    assert result.route_status == "SAFE_REROUTED"
    assert len(result.blocked_underpasses) == 5
    closed_edges = {
        edge
        for sensor in sensors
        if sensor.status == "CLOSED"
        for edge in router.get_affected_edges(
            sensor.lat,
            sensor.lon,
            sensor.block_radius_m,
        )
    }
    weighted_graph, _ = router.build_weighted_graph(sensors)
    for u, v in zip(result.path_nodes, result.path_nodes[1:]):
        available_edges = weighted_graph[u][v]
        selected_key = min(
            available_edges,
            key=lambda key: available_edges[key]["weight"],
        )
        assert (u, v, selected_key) not in closed_edges
        assert math.isfinite(available_edges[selected_key]["weight"])


def test_hospital_failover_when_primary_isolated(router: FloodRouter) -> None:
    primary = {
        "id": "HOSP-01",
        "name": "Jinnah Postgraduate Medical Centre (JPMC)",
        "lat": 24.8505,
        "lon": 67.0482,
    }
    blocking_sensor = UnderpassSensor(
        underpass_id="TEST-JPMC",
        name="JPMC access closure",
        lat=primary["lat"],
        lon=primary["lon"],
        water_depth_cm=30.0,
        block_radius_m=400.0,
    )
    result = router.find_safe_route(
        destination=primary,
        sensors=[blocking_sensor],
        allow_hospital_failover=True,
    )
    assert result.fallback_hospital_used
    assert result.route_status == "HOSPITAL_FAILOVER"
    assert result.destination["id"] in {"HOSP-02", "HOSP-03"}


def test_json_and_geojson_contract(router: FloodRouter, tmp_path: Path) -> None:
    result, sensors = router.simulate_rainfall(65.0)
    paths = router.export_outputs(result, sensors, tmp_path)
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert {
        "module",
        "version",
        "corridor",
        "threshold_cm",
        "scenario_name",
        "rainfall_mm",
        "route_status",
        "is_rerouted",
        "fallback_hospital_used",
        "origin",
        "destination",
        "metrics",
        "underpasses",
        "routes",
    } <= payload.keys()
    assert {"safe_eta_minutes", "blocked_underpass_count", "affected_edge_count"} <= payload[
        "metrics"
    ].keys()
    assert len(payload["underpasses"]) == 5
    geojson = json.loads(paths["geojson"].read_text(encoding="utf-8"))
    assert geojson["type"] == "FeatureCollection"
    assert all(
        feature["geometry"]["type"] == "LineString"
        and len(feature["geometry"]["coordinates"]) >= 2
        for feature in geojson["features"]
    )
    assert paths["map"].is_file()


def test_routing_latency_under_500ms(router: FloodRouter) -> None:
    start = time.perf_counter()
    router.simulate_rainfall(65.0, allow_hospital_failover=False)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"Cached route computation took {elapsed:.3f}s"

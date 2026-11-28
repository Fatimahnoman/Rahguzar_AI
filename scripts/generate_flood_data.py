"""Generate deterministic underpass telemetry scenarios for Karachi."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "underpass_water_levels.csv"

UNDERPASSES = [
    {
        "underpass_id": "UP-01",
        "underpass_name": "Drigh Road Underpass (Shahrah-e-Faisal)",
        "lat": 24.8870853,
        "lon": 67.1253538,
        "drainage_factor": 0.85,
        "block_radius_m": 130,
    },
    {
        "underpass_id": "UP-02",
        "underpass_name": "Karsaz Underpass (Shahrah-e-Faisal / Habib Ibrahim Rd)",
        "lat": 24.8726,
        "lon": 67.0908,
        "drainage_factor": 0.90,
        "block_radius_m": 130,
    },
    {
        "underpass_id": "UP-03",
        "underpass_name": "Shaheed-e-Millat Underpass (Tariq Rd Link)",
        "lat": 24.8758,
        "lon": 67.0655,
        "drainage_factor": 0.80,
        "block_radius_m": 110,
    },
    {
        "underpass_id": "UP-04",
        "underpass_name": "Nursery / PECHS Low-Lying Depression",
        "lat": 24.8618,
        "lon": 67.0652,
        "drainage_factor": 0.75,
        "block_radius_m": 120,
    },
    {
        "underpass_id": "UP-05",
        "underpass_name": "Baloch Colony Flyover Underpass",
        "lat": 24.8655,
        "lon": 67.0762,
        "drainage_factor": 0.70,
        "block_radius_m": 110,
    },
]

SCENARIOS = [
    ("dry_normal", 0.0),
    ("light_shower", 20.0),
    ("moderate_monsoon", 35.0),
    ("heavy_monsoon", 65.0),
    ("extreme_cloudburst", 100.0),
]
CSV_COLUMNS = [
    "scenario_id",
    "timestamp",
    "rainfall_mm",
    "underpass_id",
    "underpass_name",
    "lat",
    "lon",
    "drainage_factor",
    "block_radius_m",
    "water_depth_cm",
    "threshold_cm",
    "status",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def _status(depth_cm: float) -> str:
    if depth_cm >= 30.0:
        return "CLOSED"
    if depth_cm >= 15.0:
        return "CAUTION"
    return "CLEAR"


def _scenario_rows(timestamp: str | None = None) -> list[dict[str, object]]:
    timestamp = timestamp or datetime(2025, 6, 1, tzinfo=timezone.utc).isoformat()
    rows: list[dict[str, object]] = []
    for scenario_id, rainfall_mm in SCENARIOS:
        for underpass in UNDERPASSES:
            depth = min(120.0, round(rainfall_mm * underpass["drainage_factor"], 1))
            rows.append(
                {
                    "scenario_id": scenario_id,
                    "timestamp": timestamp,
                    "rainfall_mm": rainfall_mm,
                    **underpass,
                    "water_depth_cm": depth,
                    "threshold_cm": 30.0,
                    "status": _status(depth),
                }
            )
    return rows


def generate_flood_data(live: bool = False, output_path: Path = DATA_PATH) -> Path:
    """Generate the five deterministic scenarios and optionally append live rainfall."""
    rows = _scenario_rows()
    if live:
        url = "https://api.open-meteo.com/v1/forecast"
        try:
            response = requests.get(
                url,
                params={
                    "latitude": 24.8726,
                    "longitude": 67.0908,
                    "current": "precipitation",
                },
                timeout=10,
            )
            response.raise_for_status()
            rainfall = float(response.json()["current"]["precipitation"])
            now = datetime.now(timezone.utc).isoformat()
            for underpass in UNDERPASSES:
                depth = min(120.0, round(rainfall * underpass["drainage_factor"], 1))
                rows.append(
                    {
                        "scenario_id": "live_open_meteo",
                        "timestamp": now,
                        "rainfall_mm": rainfall,
                        **underpass,
                        "water_depth_cm": depth,
                        "threshold_cm": 30.0,
                        "status": _status(depth),
                    }
                )
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            LOGGER.warning(
                "Open-Meteo sync failed (%s); keeping deterministic offline scenarios.",
                error,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(output_path, index=False)
    LOGGER.info("Wrote %d flood telemetry rows to %s", len(rows), output_path)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Append live Open-Meteo rainfall data")
    args = parser.parse_args()
    generate_flood_data(live=args.live)

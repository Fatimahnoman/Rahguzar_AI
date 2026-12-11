import json
import os
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# Ensure project root is importable on Vercel
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flood_routing import DISPATCH_HUBS, HOSPITALS, SCENARIOS, UNDERPASSES, FloodRouter  # noqa: E402

OUTPUTS_DIR = ROOT / "outputs"
AUDIT_FILE = OUTPUTS_DIR / "safety_results.json"
POTHOLE_FILE = OUTPUTS_DIR / "pothole_output.json"

_router = None


def get_router():
    global _router
    if _router is None:
        _router = FloodRouter()
    return _router


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _origin_by_id(origin_id):
    for hub in DISPATCH_HUBS:
        if hub["id"] == origin_id:
            return hub
    return DISPATCH_HUBS[0]


def _destination_by_id(dest_id):
    for h in HOSPITALS:
        if h["id"] == dest_id:
            return h
    return HOSPITALS[0]


def meta_payload():
    return {
        "ok": True,
        "dispatch_hubs": DISPATCH_HUBS,
        "hospitals": HOSPITALS,
        "underpasses": UNDERPASSES,
        "scenarios": [{"name": name, "rainfall_mm": mm} for name, mm in SCENARIOS],
    }


def audits_payload():
    safety = _read_json(AUDIT_FILE) or []
    potholes = _read_json(POTHOLE_FILE) or {"potholes": []}
    return {"ok": True, "safety": safety, "potholes": potholes}


def simulate_payload(query):
    rainfall = float((query.get("rainfall_mm") or ["0"])[0])
    origin = _origin_by_id((query.get("origin_id") or [None])[0])
    destination = _destination_by_id((query.get("destination_id") or [None])[0])
    allow_failover = ((query.get("allow_failover") or ["1"])[0]).lower() not in {"0", "false", "no"}
    overrides = {}
    for key, vals in query.items():
        if key.startswith("override_") and vals:
            try:
                overrides[key.replace("override_", "", 1)] = float(vals[0])
            except ValueError:
                pass
    result, sensors = get_router().simulate_rainfall(
        rainfall_mm=rainfall,
        origin=origin,
        destination=destination,
        overrides=overrides,
        allow_hospital_failover=allow_failover,
    )
    return {
        "ok": True,
        "input": {
            "rainfall_mm": rainfall,
            "origin_id": origin["id"],
            "destination_id": destination["id"],
            "allow_failover": allow_failover,
            "overrides": overrides,
        },
        "result": {
            "scenario_name": result.scenario_name,
            "rainfall_mm": result.rainfall_mm,
            "route_status": result.route_status,
            "distance_km": result.distance_km,
            "eta_minutes": result.eta_minutes,
            "detour_delta_minutes": result.detour_delta_minutes,
            "baseline_distance_km": result.baseline_distance_km,
            "baseline_eta_minutes": result.baseline_eta_minutes,
            "blocked_underpasses": result.blocked_underpasses,
            "fallback_hospital_used": result.fallback_hospital_used,
            "origin": result.origin,
            "destination": result.destination,
            "path_coords": result.path_coords,
            "baseline_coords": result.baseline_coords,
        },
        "sensors": [
            {
                "underpass_id": s.underpass_id,
                "name": s.name,
                "lat": s.lat,
                "lon": s.lon,
                "water_depth_cm": s.water_depth_cm,
                "status": s.status,
                "block_radius_m": s.block_radius_m,
            }
            for s in sensors
        ],
    }


class handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            if path in ("/api/health", "/health", "/api/index", "/api"):
                body = {"ok": True, "service": "rahguzar-ai"}
            elif path == "/api/meta":
                body = meta_payload()
            elif path == "/api/audits":
                body = audits_payload()
            elif path == "/api/simulate":
                body = simulate_payload(qs)
            else:
                self.send_response(404)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"ok": False, "error": "not found", "path": path}).encode("utf-8"))
                return

            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            data = json.dumps({"ok": False, "error": str(e)}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

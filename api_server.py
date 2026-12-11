"""Lightweight local API bridge for Rahguzar AI frontend.
Serves real FloodRouter results and real audit JSON outputs without modifying backend logic.
"""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from flood_routing import DISPATCH_HUBS, HOSPITALS, SCENARIOS, UNDERPASSES, FloodRouter

ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = ROOT / "frontend"
OUTPUTS_DIR = ROOT / "outputs"
AUDIT_FILE = OUTPUTS_DIR / "safety_results.json"
POTHOLE_FILE = OUTPUTS_DIR / "pothole_output.json"

router = FloodRouter()


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _origin_by_id(origin_id: str | None):
    for hub in DISPATCH_HUBS:
        if hub["id"] == origin_id:
            return hub
    return DISPATCH_HUBS[0]


def _destination_by_id(dest_id: str | None):
    for h in HOSPITALS:
        if h["id"] == dest_id:
            return h
    return HOSPITALS[0]


def simulate_payload(query: dict[str, list[str]]):
    rainfall = float((query.get("rainfall_mm") or ["0"])[0])
    origin = _origin_by_id((query.get("origin_id") or [None])[0])
    destination = _destination_by_id((query.get("destination_id") or [None])[0])
    allow_failover = ((query.get("allow_failover") or ["1"])[0]).lower() not in {"0", "false", "no"}
    # manual overrides: override_UP01=55 etc
    overrides = {}
    for key, vals in query.items():
        if key.startswith("override_") and vals:
            try:
                overrides[key.replace("override_", "", 1)] = float(vals[0])
            except ValueError:
                pass
    result, sensors = router.simulate_rainfall(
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
            "path_coords": result.path_coords,  # [lat, lon]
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


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, body: bytes, content_type: str = "application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, obj):
        self._send(status, _json_bytes(obj), "application/json; charset=utf-8")

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            if path in {"/api/health", "/health"}:
                return self._send_json(200, {"ok": True, "service": "rahguzar-ai"})
            if path == "/api/meta":
                return self._send_json(200, meta_payload())
            if path == "/api/simulate":
                return self._send_json(200, simulate_payload(qs))
            if path == "/api/audits":
                return self._send_json(200, audits_payload())

            # serve outputs (annotated images, json)
            if path.startswith("/outputs/"):
                rel = path[len("/outputs/"):]
                target = (OUTPUTS_DIR / rel).resolve()
                if OUTPUTS_DIR.resolve() not in target.parents and target != OUTPUTS_DIR.resolve():
                    return self._send_json(403, {"ok": False, "error": "forbidden"})
                if not target.exists() or not target.is_file():
                    return self._send_json(404, {"ok": False, "error": "not found"})
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                return self._send(200, target.read_bytes(), ctype)

            # static frontend
            if path == "/":
                path = "/index.html"
            rel = path.lstrip("/")
            target = (FRONTEND_DIR / rel).resolve()
            if FRONTEND_DIR.resolve() not in target.parents and target != FRONTEND_DIR.resolve():
                return self._send_json(403, {"ok": False, "error": "forbidden"})
            if target.exists() and target.is_file():
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                return self._send(200, target.read_bytes(), ctype)

            return self._send_json(404, {"ok": False, "error": "not found"})
        except Exception as e:
            return self._send_json(500, {"ok": False, "error": str(e)})

    def log_message(self, format, *args):  # noqa: A003
        msg = format % args
        # Make logs clean and easy to read
        if "GET /health " in msg or "GET /api/health " in msg:
            print("[OK] Health check")
            return
        if "GET /v1/models " in msg:
            # common browser/tool probe; ignore to keep logs clean
            return
        if "GET / HTTP/1.1" in msg:
            print("[OK] Dashboard opened")
            return
        if "/api/meta" in msg:
            print("[OK] Loaded map options (origins/hospitals)")
            return
        if "/api/audits" in msg:
            print("[OK] Loaded safety + pothole audit data")
            return
        if "/api/simulate" in msg:
            print("[OK] Route simulation updated (real FloodRouter data)")
            return
        if "/outputs/" in msg:
            name = msg.split(" ")[1].rstrip('"').split("/")[-1]
            print(f"[OK] Loaded image/file: {name}")
            return
        if " 404 " in msg:
            print(f"[WARN] Not found: {msg}")
            return
        if " 500 " in msg:
            print(f"[ERROR] Server error: {msg}")
            return
        print(f"[INFO] {msg}")


def run(host: str = "127.0.0.1", port: int = 8000):
    FRONTEND_DIR.mkdir(exist_ok=True)
    server = ThreadingHTTPServer((host, port), Handler)
    print("")
    print("========================================")
    print("  Rahguzar AI is running")
    print(f"  Open in browser: http://{host}:{port}")
    print("  (Press Ctrl+C to stop)")
    print("========================================")
    print("")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped. Goodbye!")
    finally:
        server.server_close()


if __name__ == "__main__":
    run()

import json
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results
except ModuleNotFoundError as exc:
    if exc.name != "ultralytics":
        raise
    raise RuntimeError(
        "The 'ultralytics' package is required. Install it with: "
        "python -m pip install ultralytics"
    ) from exc

model = YOLO("yolov8n.pt")

# Project paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "bus_stops_input.json"
OUTPUT_FILE = BASE_DIR / "outputs" / "safety_results.json"

# Proposed scoring weights: total = 100
WEIGHTS = {
    "pedestrian_crossing": 30,
    "has_street_light": 30,
    "has_wheelchair_ramp": 25,
    "low_traffic": 15,
}
REQUIRED_FIELDS = ("id", "name", "lat", "lon", "image")

REQUIRED_FLAGS = (
    "has_zebra_crossing",
    "has_pedestrian_overpass",
    "has_street_light",
    "has_wheelchair_ramp",
    "low_traffic",
)


def get_image_path(image_path: str) -> Path:
    path = Path(image_path)
    print(f"Checking image path: {path}")
    return path if path.is_absolute() else BASE_DIR / path


def load_stops(path: Path) -> list[dict]:
  if not path.is_file():
    raise FileNotFoundError(f"Input JSON missing: {path}")

  with path.open(encoding="utf-8") as f:
    stops = json.load(f)

  if not isinstance(stops, list) or len(stops) != 5:
    raise ValueError("Expected exactly 5 bus-stop records")

  ids = set()

  for idx, stop in enumerate(stops, start=1):
    if not isinstance(stop, dict):
      raise ValueError(f"Record #{idx} must be a JSON object")

    for req_field in REQUIRED_FIELDS:
      if req_field not in stop or stop[req_field] in (None, ""):
        raise ValueError(f"Record #{idx} missing required field: {req_field}")

    stop_id = str(stop["id"])
    if stop_id in ids:
      raise ValueError(f"Duplicate ID: {stop_id}")
    ids.add(stop_id)

    if not isinstance(stop["lat"], (int, float)) or isinstance(
        stop["lat"], bool
    ):
      raise ValueError(f"{stop_id}: 'lat' must be a number")
    if not isinstance(stop["lon"], (int, float)) or isinstance(
        stop["lon"], bool
    ):
      raise ValueError(f"{stop_id}: 'lon' must be a number")

    for field in REQUIRED_FLAGS:
      if type(stop.get(field)) is not bool:
        raise ValueError(f"{stop_id}: '{field}' must be true or false")

    if not isinstance(stop["image"], str) or not stop["image"].strip():
      raise ValueError(f"{stop_id}: image path must be a non-empty string")

    image_path = get_image_path(stop["image"])
    if not image_path.is_file():
      raise FileNotFoundError(f"{stop_id}: image missing: {image_path}")

  return stops


def brightness_proxy(image_path: str) -> float:
    img = cv2.imread(str(get_image_path(image_path)))

    if img is None:
        raise ValueError(f"Unreadable image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return round(float(np.mean(gray)), 1)


def compute_score(stop: dict) -> int:
    score = 0

    # Crossing points are awarded only once.
    if (
        stop["has_zebra_crossing"]
        or stop["has_pedestrian_overpass"]
    ):
        score += WEIGHTS["pedestrian_crossing"]

    if stop["has_street_light"]:
        score += WEIGHTS["has_street_light"]

    if stop["has_wheelchair_ramp"]:
        score += WEIGHTS["has_wheelchair_ramp"]

    if stop["low_traffic"]:
        score += WEIGHTS["low_traffic"]

    return score


def compute_after_score(
    stop: dict,
) -> tuple[int, list[str]]:

    proposed = stop.copy()
    recommendations = []

    if not (
        stop["has_zebra_crossing"]
        or stop["has_pedestrian_overpass"]
    ):
        proposed["has_zebra_crossing"] = True
        recommendations.append(
            "Assess and provide a suitable pedestrian crossing"
        )

    if not stop["has_street_light"]:
        proposed["has_street_light"] = True
        recommendations.append(
            "Install suitable pedestrian lighting"
        )

    if not stop["has_wheelchair_ramp"]:
        proposed["has_wheelchair_ramp"] = True
        recommendations.append(
            "Provide an accessible wheelchair ramp"
        )

    if not stop["low_traffic"]:
        proposed["low_traffic"] = True
        recommendations.append(
            "Assess traffic calming and crossing safety"
        )

    if not recommendations:
        recommendations.append(
            "Maintain existing pedestrian infrastructure"
        )

    return compute_score(proposed), recommendations

def detect_activity(image_path: str) -> dict:
    path = get_image_path(image_path)

    results = model.predict(
        source=str(path),
        conf=0.40,
        verbose=False
    )

    counts = {
        "person": 0,
        "car": 0,
        "bus": 0,
        "motorcycle": 0,
        "truck": 0,
    }

    for result in results:
        if not isinstance(result, Results):
            raise TypeError(
                f"Expected Ultralytics Results, got {type(result).__name__}"
            )
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls.item())
            label = result.names[class_id]

            if label in counts:
                counts[label] += 1

    vehicle_count = (
        counts["car"] + counts["bus"] + counts["motorcycle"] + counts["truck"]
    )

    return {
        "object_counts": counts,
        "vehicle_count": vehicle_count,
        "detection_model": "yolov8n",
        "confidence_threshold": 0.40,
    }

def run_audit() -> None:
    stops = load_stops(INPUT_FILE)
    results = []

    for stop in stops:
        before_score = compute_score(stop)
        after_score, recommendations = compute_after_score(stop)
        activity = detect_activity(stop["image"])
        results.append({
            "id": stop["id"],
            "name": stop["name"],
            "lat": stop["lat"],
            "lon": stop["lon"],
            "image": stop["image"],
            "has_pedestrian_overpass": (
                stop["has_pedestrian_overpass"]
            ),
            "has_zebra_crossing": stop["has_zebra_crossing"],
            "brightness_proxy": brightness_proxy(stop["image"]),
            "before_score": before_score,
            "after_score": after_score,
            "score_type": "manual_flag_based",
            "recommendations": recommendations,
            "activity": activity,
        })

        print(
        f"{stop['name']}: Before = {before_score}, Projected After ="
        f" {after_score}, Vehicles = {activity['vehicle_count']}"
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} audit records to {OUTPUT_FILE}")

if __name__ == "__main__":
    run_audit()
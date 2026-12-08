import json
from pathlib import Path

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

# Project paths
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "potholes_input.json"
OUTPUT_FILE = BASE_DIR / "outputs" / "pothole_output.json"
ANNOTATED_DIR = BASE_DIR / "outputs" / "pothole_annotated"
MODEL_PATH = BASE_DIR / "yolov8n.pt"

# Proposed scoring weights: total = 100
WEIGHTS = {
    "surface_damage": 40,
    "detected_anomalies": 20,
    "traffic_exposure": 20,
    "ambulance_corridor": 10,
    "hospital_or_school": 10,
}
REQUIRED_FIELDS = (
    "id",
    "road_name",
    "lat",
    "lon",
    "image",
    "is_ambulance_corridor",
    "near_hospital_or_school",
)
REQUIRED_FLAGS = ("is_ambulance_corridor", "near_hospital_or_school")
TRAFFIC_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
)

_MODEL = None
_MODEL_CHECKED = False


def resolve_path(image_path: str) -> Path:
    path = Path(image_path)
    return path if path.is_absolute() else BASE_DIR / path


def load_segments(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSON missing: {path}")

    try:
        with path.open(encoding="utf-8") as f:
            segments = json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed JSON in {path}: line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(segments, list) or len(segments) != 5:
        raise ValueError("Expected exactly 5 pothole corridor records")

    ids = set()

    for idx, segment in enumerate(segments, start=1):
        if not isinstance(segment, dict):
            raise ValueError(f"Record #{idx} must be a JSON object")

        for req_field in REQUIRED_FIELDS:
            if req_field not in segment or segment[req_field] in (None, ""):
                raise ValueError(
                    f"Record #{idx} missing required field: {req_field}"
                )

        segment_id = str(segment["id"])
        if segment_id in ids:
            raise ValueError(f"Duplicate ID: {segment_id}")
        ids.add(segment_id)

        for coord in ("lat", "lon"):
            value = segment[coord]
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{segment_id}: '{coord}' must be a number")

        for field in REQUIRED_FLAGS:
            if type(segment[field]) is not bool:
                raise ValueError(f"{segment_id}: '{field}' must be true or false")

        if not isinstance(segment["image"], str) or not segment["image"].strip():
            raise ValueError(f"{segment_id}: image path must be a non-empty string")

        image_path = resolve_path(segment["image"])
        if not image_path.is_file():
            raise FileNotFoundError(f"{segment_id}: image missing: {image_path}")

    return segments


def load_traffic_model():
    global _MODEL, _MODEL_CHECKED

    if _MODEL_CHECKED:
        return _MODEL

    _MODEL_CHECKED = True

    if YOLO is None:
        print("Warning: 'ultralytics' is unavailable; traffic exposure defaults to 0.")
        return None

    if not MODEL_PATH.is_file():
        print(
            f"Warning: YOLO model missing at {MODEL_PATH}; "
            "traffic exposure defaults to 0."
        )
        return None

    try:
        _MODEL = YOLO(str(MODEL_PATH))
    except Exception as exc:
        print(f"Warning: failed to load YOLO model: {exc}")
        _MODEL = None

    return _MODEL


def count_traffic(image_path: Path) -> int:
    model = load_traffic_model()

    if model is None:
        return 0

    try:
        results = model.predict(source=str(image_path), conf=0.35, verbose=False)
    except Exception as exc:
        print(f"Warning: traffic detection failed for {image_path.name}: {exc}")
        return 0

    count = 0

    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue

        names = getattr(result, "names", {})

        for box in boxes:
            class_id = int(box.cls.item())
            label = names.get(class_id, str(class_id))
            if label in TRAFFIC_CLASSES:
                count += 1

    return count


def analyze_surface(
    image_path: Path, output_name: str
) -> tuple[int, float, str]:
    img = cv2.imread(str(image_path))

    if img is None:
        raise ValueError(f"Unreadable image: {image_path}")

    height, width = img.shape[:2]
    road_top = int(height * 0.55)
    road_region = img[road_top:height, :]

    gray = cv2.cvtColor(road_region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Potholes and broken patches appear darker than intact asphalt.
    threshold_value = max(int(np.mean(blurred) - 1.2 * np.std(blurred)), 30)
    _, mask = cv2.threshold(
        blurred, threshold_value, 255, cv2.THRESH_BINARY_INV
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    region_area = road_region.shape[0] * road_region.shape[1]
    min_area = max(int(region_area * 0.0008), 120)
    max_area = int(region_area * 0.2)

    anomalies = []
    damage_area = 0.0

    for contour in contours:
        area = cv2.contourArea(contour)

        if not min_area <= area <= max_area:
            continue

        _, _, box_width, box_height = cv2.boundingRect(contour)

        if box_height == 0:
            continue

        aspect_ratio = box_width / box_height
        if not 0.2 <= aspect_ratio <= 5.0:
            continue

        anomalies.append(contour)
        damage_area += area

    surface_damage_pct = round(damage_area / region_area * 100.0, 2)

    annotated = img.copy()
    cv2.rectangle(
        annotated,
        (0, road_top),
        (width - 1, height - 1),
        (255, 140, 0),
        2,
    )

    for index, contour in enumerate(anomalies, start=1):
        shifted = contour + np.array([[0, road_top]])
        x, y, box_width, box_height = cv2.boundingRect(shifted)

        cv2.rectangle(
            annotated,
            (x, y),
            (x + box_width, y + box_height),
            (0, 0, 255),
            2,
        )
        cv2.drawContours(annotated, [shifted], -1, (0, 0, 255), 1)

        label_y = y - 8 if y > 20 else y + box_height + 16
        cv2.putText(
            annotated,
            f"anomaly {index}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        f"Detected anomalies: {len(anomalies)}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"Surface damage: {surface_damage_pct:.2f}%",
        (12, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ANNOTATED_DIR / output_name

    if not cv2.imwrite(str(output_path), annotated):
        raise ValueError(f"Failed to write annotated image: {output_path}")

    return (
        len(anomalies),
        surface_damage_pct,
        output_path.relative_to(BASE_DIR).as_posix(),
    )


def compute_priority(
    segment: dict, anomalies: int, damage_pct: float, traffic_count: int
) -> int:
    damage_component = min(damage_pct / 10.0, 1.0) * WEIGHTS["surface_damage"]
    anomaly_component = (
        min(anomalies / 4.0, 1.0) * WEIGHTS["detected_anomalies"]
    )
    traffic_component = (
        min(traffic_count / 10.0, 1.0) * WEIGHTS["traffic_exposure"]
    )

    context_component = 0.0
    if segment["is_ambulance_corridor"]:
        context_component += WEIGHTS["ambulance_corridor"]
    if segment["near_hospital_or_school"]:
        context_component += WEIGHTS["hospital_or_school"]

    total = (
        damage_component
        + anomaly_component
        + traffic_component
        + context_component
    )

    return int(round(min(total, 100.0)))


def severity_for(priority_score: int) -> str:
    if priority_score >= 80:
        return "CRITICAL"
    if priority_score >= 60:
        return "HIGH"
    if priority_score >= 40:
        return "MODERATE"
    return "LOW"


def recommended_action(severity: str, segment: dict) -> str:
    if severity == "CRITICAL":
        action = (
            "Immediate lane closure and emergency patching; install warning "
            "barriers and reflective signage"
        )
    elif severity == "HIGH":
        action = (
            "Schedule urgent patching within 48 hours and add temporary "
            "warning signage"
        )
    elif severity == "MODERATE":
        action = (
            "Plan routine pothole repair and re-inspect after the next rainfall"
        )
    else:
        action = (
            "Monitor surface condition and include in the next maintenance cycle"
        )

    if segment["is_ambulance_corridor"] and severity in ("CRITICAL", "HIGH"):
        action += "; prioritize as an ambulance access route"

    return action


def run_audit() -> None:
    segments = load_segments(INPUT_FILE)
    results = []

    for segment in segments:
        image_path = resolve_path(segment["image"])
        anomalies, damage_pct, annotated_image = analyze_surface(
            image_path, image_path.name
        )
        traffic_count = count_traffic(image_path)
        priority_score = compute_priority(
            segment, anomalies, damage_pct, traffic_count
        )
        severity = severity_for(priority_score)

        results.append(
            {
                "id": segment["id"],
                "road_name": segment["road_name"],
                "lat": segment["lat"],
                "lon": segment["lon"],
                "image": segment["image"],
                "annotated_image": annotated_image,
                "detected_anomalies": anomalies,
                "surface_damage_pct": damage_pct,
                "traffic_exposure_count": traffic_count,
                "priority_score": priority_score,
                "severity": severity,
                "recommended_action": recommended_action(severity, segment),
            }
        )

        print(
            f"{segment['road_name']}: Anomalies = {anomalies}, Damage ="
            f" {damage_pct:.2f}%, Traffic = {traffic_count}, Priority ="
            f" {priority_score} ({severity})"
        )

    results.sort(key=lambda item: (-item["priority_score"], item["id"]))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "module": "vision_road_audit",
        "corridor": "Shahrah-e-Faisal Emergency & Transit Corridor, Karachi",
        "potholes": results,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {len(results)} pothole audit records to {OUTPUT_FILE}")


if __name__ == "__main__":
    run_audit()

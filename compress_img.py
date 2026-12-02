from pathlib import Path
import cv2

INPUT_FOLDER = Path("data/bus_stops")
OUTPUT_FOLDER = Path("data/bus_stops_compressed")

MAX_WIDTH = 1280
MAX_HEIGHT = 1280
JPEG_QUALITY = 80

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

for img_path in INPUT_FOLDER.iterdir():
    if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    img = cv2.imread(str(img_path))

    if img is None:
        print(f"Could not read: {img_path.name}")
        continue

    h, w = img.shape[:2]

    # Resize only when necessary
    scale = min(MAX_WIDTH / w, MAX_HEIGHT / h, 1.0)

    if scale < 1:
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))

        img = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

    # Save as compressed JPEG
    output_path = OUTPUT_FOLDER / f"{img_path.stem}.jpg"

    success = cv2.imwrite(
        str(output_path),
        img,
        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
    )

    if not success:
        print(f"Failed to save: {img_path.name}")
        continue

    original_kb = img_path.stat().st_size / 1024
    compressed_kb = output_path.stat().st_size / 1024

    print(
        f"{img_path.name}: "
        f"{original_kb:.1f} KB -> {compressed_kb:.1f} KB"
    )
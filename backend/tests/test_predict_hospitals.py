"""Manual smoke script to verify POST /api/predict against a running backend."""

import os
from pathlib import Path
import requests


def main():
    base_url = os.getenv("API_BASE_URL", "http://127.0.0.1:5000").rstrip("/")
    sample_dir = Path(os.getenv("SAMPLE_IMAGE_DIR", str(Path(__file__).resolve().parent.parent / "uploads")))
    sample_file = next(
        (p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}),
        None,
    ) if sample_dir.exists() else None

    if not sample_file:
        print(f"No sample PNG/JPG found in {sample_dir}")
        return

    print("Testing with sample file:", sample_file)
    with open(sample_file, "rb") as fp:
        r = requests.post(
            f"{base_url}/api/predict",
            files={"file": fp},
            data={"city": "Hyderabad", "speciality": "Oncology"},
            timeout=60,
        )
    print("Predict Status:", r.status_code)
    data = r.json()
    hospitals = data.get("recommended_hospitals", [])
    print(f"Returned {len(hospitals)} recommended hospitals:")
    for h in hospitals:
        print(f"  - {h.get('name')} ({h.get('distance_km')} km, {h.get('phone')}) - Match: {h.get('hospital_match_score')}%")


if __name__ == "__main__":
    main()


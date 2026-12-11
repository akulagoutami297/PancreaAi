"""Tests for Problem 2 (JSON round-tripping, follow_up_guidance) and Problem 3 (privacy)."""

from __future__ import annotations

import json
import logging
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from database import db
from recommendation import hospital_finder


class DBAndPrivacyTests(unittest.TestCase):
    def setUp(self):
        self._orig_store = list(db._MEMORY_STORE)
        self._orig_counter = db._ID_COUNTER
        db._MEMORY_STORE.clear()
        db._ID_COUNTER = 1

    def tearDown(self):
        db._MEMORY_STORE[:] = self._orig_store
        db._ID_COUNTER = self._orig_counter

    def test_in_memory_roundtrip_types_and_double_encoded_json_tolerance(self):
        with patch.object(db, "_get_supabase", return_value=None), patch.object(
            db, "_get_psycopg2_conn", return_value=None
        ), patch.dict(os.environ, {"STORE_PRECISE_LOCATION": "false"}):
            # Pass native containers as well as double-encoded JSON strings
            double_encoded_precautions = json.dumps(json.dumps(["Avoid tobacco."]))
            single_encoded_hospitals = json.dumps([{"name": "City Oncology"}])
            guidance_dict = {
                "case_summary": "Summary",
                "follow_up_recommendations": ["Schedule GI/HPB follow-up."],
            }
            inserted = db.insert_scan(
                filename="scan_01.png",
                prediction="Tumour Present",
                confidence=0.88,
                tumour_pixels=120,
                image_path=r"C:\Users\some_user\uploads\abc_scan_01.png",
                risk_level="High",
                ai_summary="Summary",
                precautions=double_encoded_precautions,  # type: ignore[arg-type]
                recommended_hospitals=single_encoded_hospitals,  # type: ignore[arg-type]
                clinical_guidance=json.dumps(guidance_dict),  # type: ignore[arg-type]
                risk_assessment=json.dumps({"risk_level": "High"}),  # type: ignore[arg-type]
                explainability={"summary": "Notes"},
                rag_sources=[{"url": "https://www.cancer.gov/types/pancreatic"}],
                confidence_interpretation=json.dumps({"status": "High"}),  # type: ignore[arg-type]
                follow_up_guidance=[],
                latitude=17.385044,
                longitude=78.486671,
                city="Hyderabad",
                state="Telangana",
                country="India",
            )

            self.assertEqual(inserted["image_path"], "abc_scan_01.png")
            self.assertNotIn("Users", inserted["image_path"])
            self.assertEqual(inserted["latitude"], 17.39)
            self.assertEqual(inserted["longitude"], 78.49)
            self.assertEqual(inserted["city"], "Hyderabad")
            self.assertEqual(inserted["state"], "Telangana")

            all_scans = db.get_all_scans()
            fetched = db.get_scan_by_id(inserted["id"])
            for row in (inserted, all_scans[0], fetched):
                assert row is not None
                self.assertIsInstance(row["precautions"], list)
                self.assertEqual(row["precautions"], ["Avoid tobacco."])
                self.assertIsInstance(row["recommended_hospitals"], list)
                self.assertEqual(row["recommended_hospitals"], [{"name": "City Oncology"}])
                self.assertIsInstance(row["clinical_guidance"], dict)
                self.assertIsInstance(row["risk_assessment"], dict)
                self.assertIsInstance(row["explainability"], dict)
                self.assertIsInstance(row["rag_sources"], list)
                self.assertIsInstance(row["confidence_interpretation"], dict)
                self.assertIsInstance(row["follow_up_guidance"], list)
                self.assertEqual(row["follow_up_guidance"], ["Schedule GI/HPB follow-up."])

    def test_store_precise_location_env_flag_preserves_coordinates_when_true(self):
        with patch.object(db, "_get_supabase", return_value=None), patch.object(
            db, "_get_psycopg2_conn", return_value=None
        ), patch.dict(os.environ, {"STORE_PRECISE_LOCATION": "true"}):
            row = db.insert_scan(
                filename="scan_02.png",
                prediction="No Tumour Detected",
                confidence=0.12,
                tumour_pixels=0,
                image_path="rel_id_02.png",
                latitude=17.385044,
                longitude=78.486671,
            )
            self.assertEqual(row["latitude"], 17.385044)
            self.assertEqual(row["longitude"], 78.486671)

    def test_hospital_search_does_not_log_coordinates_at_info_level(self):
        specialist = {
            "name": "Hyderabad Oncology Centre",
            "address": "Hyderabad, Telangana",
            "state": "Telangana",
            "latitude": 17.385,
            "longitude": 78.487,
            "distance_km": 3.0,
            "travel_time_min": 15,
            "rating": 4.6,
            "review_count": 100,
            "phone": "123",
            "website": "https://example.com",
            "directions_url": "https://www.openstreetmap.org",
            "speciality": "Oncology; Pancreatic Surgery",
            "specialities": ["Oncology", "Pancreatic Surgery"],
            "source": "fixture",
        }
        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", return_value=(specialist,)), self.assertLogs(
            "recommendation.hospital_finder", level=logging.INFO
        ) as logs:
            hospital_finder.find_hospitals(
                city="Hyderabad",
                state="Telangana",
                latitude=17.38504,
                longitude=78.48667,
            )

        info_text = "\n".join(logs.output)
        self.assertNotIn("17.38504", info_text)
        self.assertNotIn("78.48667", info_text)


if __name__ == "__main__":
    unittest.main()

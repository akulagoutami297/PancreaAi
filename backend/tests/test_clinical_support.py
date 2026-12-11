import builtins
import base64
import io
import json
import os
import sys
import tempfile
from types import ModuleType
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from clinical_service import enrich_result
from recommendation.hospital_finder import find_hospitals
from recommendation.ranking import rank_hospitals
from utils.pdf_report import generate_pdf_report
from utils.risk_engine import risk_level


class ClinicalSupportTests(unittest.TestCase):
    def test_gemini_guidance_uses_configured_model_and_json_mode(self):
        payload = {
            "case_summary": "Review with a clinician.",
            "risk_interpretation": "Confidence score is a screening heuristic only.",
            "next_steps": ["Consult a radiologist or specialist."],
            "lifestyle_precautions": ["Avoid smoking pending specialist evaluation."],
            "dietary_suggestions": ["Discuss diet with your clinician."],
            "follow_up_recommendations": ["Arrange follow-up appointment."],
            "citations": [],
            "disclaimer": "This is informational only and is not a medical diagnosis or treatment recommendation. Consult a qualified healthcare professional.",
        }
        client = Mock()
        client.models.generate_content.return_value.text = json.dumps(payload)

        google_module = ModuleType("google")
        google_module.__path__ = []
        genai_module = ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        types_module = ModuleType("google.genai.types")
        types_module.GenerateContentConfig = Mock(side_effect=lambda **kwargs: kwargs)
        types_module.HttpOptions = Mock(side_effect=lambda **kwargs: kwargs)
        google_module.genai = genai_module

        from llm import clinical_assistant
        clinical_assistant._get_gemini_client.cache_clear()
        clinical_assistant._generate_guidance_cached.cache_clear()
        try:
            with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test"}), patch.dict(
                sys.modules,
                {"google": google_module, "google.genai": genai_module, "google.genai.types": types_module},
            ):
                result = clinical_assistant.generate_guidance({"diagnosis": "Review needed"}, ["evidence"])
        finally:
            clinical_assistant._get_gemini_client.cache_clear()
            clinical_assistant._generate_guidance_cached.cache_clear()

        self.assertEqual(result["case_summary"], payload["case_summary"])
        self.assertEqual(result["provider"], "gemini")
        self.assertIn("informational only", result["disclaimer"])
        call = client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], "gemini-test")
        self.assertEqual(call["config"]["response_mime_type"], "application/json")

    def test_guidance_uses_offline_fallback_without_gemini_key(self):
        from llm.clinical_assistant import generate_guidance

        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            result = generate_guidance({"diagnosis": "Tumour Present"}, [])

        self.assertEqual(result["provider"], "offline-safe-fallback")
        self.assertIn("informational only", result["disclaimer"])

    def test_configurable_risk_bands(self):
        self.assertEqual(risk_level(0.39), "Low")
        self.assertEqual(risk_level(0.40), "Medium")
        self.assertEqual(risk_level(0.70), "High")
        self.assertEqual(risk_level(0.86), "Critical")

    def test_offline_enrichment_is_safe_and_ranked(self):
        result = enrich_result({"prediction": "Tumour Present", "confidence_pct": 65, "area_mm2": 24.5, "coverage_pct": 2.3})
        self.assertEqual(result["risk_level"], "Medium")
        self.assertEqual(result["recommended_hospitals"], [])
        self.assertIsNone(result["hospital_search_radius_km"])
        self.assertIn("RAG Retrieval", result["timings"])
        self.assertIn("Gemini Response Generation", result["timings"])
        self.assertIn("Clinical Risk Assessment", result["timings"])
        self.assertIn("informational only", result["medical_disclaimer"])

    def test_supported_specialty_and_coordinates(self):
        specialist = {
            "name": "Madurai Cancer Institute", "address": "Madurai", "latitude": 9.93, "longitude": 78.12,
            "distance_km": 4.0, "travel_time_min": 20, "rating": 4.4, "review_count": 120,
            "phone": "123", "website": "https://example.com", "directions_url": "https://www.openstreetmap.org",
            "speciality": "Cancer Institute; Oncology; Surgical Oncology",
            "specialities": ["Cancer Institute", "Oncology", "Surgical Oncology"], "source": "fixture",
        }
        nearby_specialists = tuple({**specialist, "name": f"Madurai Cancer Institute {index}"} for index in range(5))
        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", return_value=nearby_specialists) as overpass:
            hospitals = find_hospitals(latitude=9.93, longitude=78.12, speciality="Surgical Oncology")
        self.assertEqual(len(hospitals), 5)
        self.assertIn("Madurai Cancer Institute", hospitals[0]["name"])
        self.assertIn("distance_km", hospitals[0])
        overpass.assert_called_once()

    def test_hospital_search_requires_detected_coordinates(self):
        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached") as overpass:
            self.assertEqual(find_hospitals(city="Thiruvilliputhur, Tamil Nadu"), [])
        overpass.assert_not_called()

    def test_live_search_expands_radius_and_returns_top_five(self):
        def hospital(name, distance, radius):
            return {
                "name": name, "address": "Tamil Nadu", "latitude": 9.93, "longitude": 78.12,
                "distance_km": distance, "travel_time_min": 30, "rating": 4.2, "review_count": 50,
                "phone": "123", "website": "https://example.com", "directions_url": "https://www.openstreetmap.org",
                "speciality": "Oncology; Surgical Oncology", "specialities": ["Oncology", "Surgical Oncology"],
                "search_radius_km": radius, "source": "fixture",
            }

        def search(lat, lon, radius, speciality):
            if speciality == "Tertiary Care":
                return ()
            if radius == 50:
                return tuple(hospital(f"Nearby {index}", 10 + index, 50) for index in range(2))
            if radius == 100:
                return tuple(hospital(f"Regional {index}", 55 + index, 100) for index in range(4))
            return ()

        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", side_effect=search) as overpass:
            hospitals = find_hospitals(latitude=9.93, longitude=78.12, city="Madurai")
        self.assertEqual([call.args[2] for call in overpass.call_args_list[:3]], [25, 50, 100])
        self.assertEqual(len(hospitals), 5)
        self.assertTrue(all(hospital["distance_km"] <= 100 for hospital in hospitals))
        self.assertEqual(hospitals[0]["search_radius_km"], 100)

    def test_limited_specialists_are_filled_with_nearby_major_hospitals(self):
        hospitals = [
            {"name": "Regional Cancer Hospital", "distance_km": 8, "specialities": ["Oncology"], "speciality": "Oncology"},
            {"name": "Oncology Hospital", "distance_km": 12, "specialities": ["Oncology"], "speciality": "Oncology"},
            {"name": "Government Medical College Hospital", "distance_km": 3},
            {"name": "Large Tertiary Hospital", "distance_km": 5},
            {"name": "General Hospital", "distance_km": 7},
        ]
        for hospital in hospitals:
            hospital.update({"latitude": 9.93, "longitude": 78.12, "address": "Tamil Nadu", "source": "fixture"})

        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", return_value=hospitals) as overpass:
            recommendations = find_hospitals(latitude=9.93, longitude=78.12)

        self.assertEqual(len(recommendations), 5)
        self.assertEqual(overpass.call_count, 1)
        self.assertEqual(overpass.call_args.args[2], 25)

    def test_overpass_failure_stops_search_and_marks_hospitals_unavailable(self):
        from recommendation.hospital_finder import get_hospital_search_status

        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached",
                   side_effect=TimeoutError("Overpass timed out")) as overpass:
            hospitals = find_hospitals(latitude=9.93, longitude=78.12, city="Madurai")
        self.assertEqual(hospitals, [])
        self.assertEqual(overpass.call_count, 1)
        self.assertEqual(overpass.call_args.args[2], 25)
        status = get_hospital_search_status(9.93, 78.12)
        self.assertEqual(status["search_radius_km"], 25)
        self.assertEqual(status["hospital_search_status"], "unavailable")
        self.assertIn("temporarily unavailable", status["warning"])

    def test_tertiary_fallback_waits_for_full_500_km_search(self):
        tertiary = {
            "name": "Regional University Hospital", "address": "Tamil Nadu", "latitude": 9.93, "longitude": 78.12,
            "distance_km": 10, "travel_time_min": 20, "rating": 4.0, "review_count": 20,
            "phone": "123", "website": "https://example.com", "directions_url": "https://www.openstreetmap.org",
            "speciality": "Tertiary Care", "specialities": ["Tertiary Care"], "source": "fixture",
        }

        def search(lat, lon, radius, speciality):
            return (tertiary,) if radius == 500 else ()

        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", side_effect=search) as overpass:
            hospitals = find_hospitals(latitude=9.93, longitude=78.12)
        searched_radii = [call.args[2] for call in overpass.call_args_list if call.args[3] != "Tertiary Care"]
        self.assertEqual(searched_radii, [25, 50, 100, 200, 500])
        self.assertEqual(hospitals[0]["recommendation_category"], "Tertiary Care Alternatives")
        self.assertEqual(
            hospitals[0]["search_warning"],
            "No dedicated pancreatic tumour centres found nearby.\nShowing nearest oncology and tertiary-care hospitals.",
        )
        from recommendation.hospital_finder import get_hospital_search_status
        status = get_hospital_search_status(9.93, 78.12)
        self.assertEqual(status["data_source"], "OpenStreetMap Overpass")
        self.assertEqual(status["number_returned"], 1)
        self.assertIn("hospital_search_time_s", status)

    def test_missing_specialty_metadata_is_kept_in_nearest_hospital_fallback(self):
        nearby = {
            "name": "City General Hospital", "address": "Tamil Nadu", "state": "Tamil Nadu",
            "latitude": 9.93, "longitude": 78.12, "distance_km": 12, "rating": 4.1,
            "speciality": "", "specialities": [], "source": "fixture",
        }

        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached",
                   side_effect=lambda lat, lon, radius, speciality: (nearby,) if radius == 500 else ()):
            hospitals = find_hospitals(latitude=9.93, longitude=78.12, state="Tamil Nadu")

        self.assertEqual(hospitals[0]["name"], "City General Hospital")
        self.assertEqual(hospitals[0]["hospital_tier"], 4)
        self.assertGreaterEqual(hospitals[0]["hospital_match_score"], 0)
        self.assertIn("No dedicated pancreatic tumour centres found nearby.", hospitals[0]["search_warning"])

    def test_in_state_live_specialist_suppresses_out_of_state_results(self):
        results = (
            {"name": "Madurai Cancer Centre", "address": "Madurai, Tamil Nadu", "state": "Tamil Nadu", "distance_km": 20, "speciality": "Oncology", "specialities": ["Oncology"], "rating": 3.5, "review_count": 10},
            {"name": "Hyderabad Cancer Centre", "address": "Hyderabad, Telangana", "state": "Telangana", "distance_km": 50, "speciality": "Oncology", "specialities": ["Oncology"], "rating": 5.0, "review_count": 1000},
        )
        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached", return_value=results):
            hospitals = find_hospitals(latitude=9.93, longitude=78.12, state="Tamil Nadu")
        self.assertEqual([hospital["name"] for hospital in hospitals], ["Madurai Cancer Centre"])

    def test_pancreatic_care_ranking_prioritizes_relevance_over_distance(self):
        ranked = rank_hospitals([
            {"name": "Nearby General", "speciality": "General Hospital", "distance_km": 2, "rating": 5},
            {"name": "Pancreatic Care Centre", "speciality": "Oncology; Gastroenterology", "distance_km": 20, "rating": 4},
        ])
        self.assertEqual(ranked[0]["name"], "Pancreatic Care Centre")
        self.assertEqual(ranked[0]["recommendation_category"], "Highly Recommended")
        self.assertGreater(ranked[0]["recommendation_confidence"], ranked[1]["recommendation_confidence"])
        self.assertIn("Oncology Services", ranked[0]["recommendation_reasons"])
        self.assertIn("Gastroenterology Department", ranked[0]["recommendation_reasons"])

    def test_hospital_score_uses_specialty_rating_reviews_and_distance_weights(self):
        ranked = rank_hospitals([{
            "name": "Pancreatic Centre", "speciality": "Pancreatic Surgery", "distance_km": 0,
            "search_radius_km": 100, "rating": 5, "review_count": 1000,
        }])
        self.assertEqual(ranked[0]["recommendation_score"], 100.0)
        weighted = rank_hospitals([{
            "name": "Cancer Oncology Gastroenterology Centre", "speciality": "Cancer; Oncology; Gastroenterology",
            "distance_km": 0, "rating": 5,
        }])[0]
        self.assertEqual(weighted["hospital_match_score"], 100.0)
        self.assertEqual(weighted["hospital_match_components"]["gastroenterology_services"], 20.0)

    def test_hospital_priority_tiers_rank_specialists_before_tertiary_fallbacks(self):
        ranked = rank_hospitals([
            {"name": "Government Medical College Hospital", "distance_km": 1},
            {"name": "Multi-speciality Hospital with Oncology", "speciality": "Oncology", "distance_km": 40},
            {"name": "Surgical Oncology Centre", "speciality": "Surgical Oncology", "distance_km": 80},
        ])
        self.assertEqual([hospital["hospital_tier"] for hospital in ranked], [1, 2, 3])

    def test_multispeciality_hospitals_rank_ahead_of_unknown_fallbacks(self):
        ranked = rank_hospitals([
            {"name": "Nearby Clinic", "distance_km": 1, "rating": 5},
            {"name": "Regional Multi-speciality Hospital", "distance_km": 20, "rating": 3},
        ])
        self.assertEqual(ranked[0]["name"], "Regional Multi-speciality Hospital")
        self.assertEqual(ranked[0]["hospital_tier"], 3)

    def test_overpass_search_includes_clinics_medical_centres_and_osm_ratings(self):
        from recommendation.hospital_finder import _fetch_overpass_hospitals_cached

        empty_response = Mock()
        empty_response.status_code = 200
        empty_response.json.return_value = {"elements": []}
        fallback_response = Mock()
        fallback_response.status_code = 200
        fallback_response.json.return_value = {
            "elements": [{
                "type": "node", "id": 123, "lat": 11.111, "lon": 22.222,
                "tags": {
                    "name": "Community Medical Centre", "amenity": "clinic", "healthcare": "clinic",
                    "stars": "4.5", "rating:count": "120",
                },
            }],
        }
        with patch("recommendation.hospital_finder.requests.post", side_effect=[empty_response, fallback_response]) as post:
            hospitals = _fetch_overpass_hospitals_cached(11.111, 22.222, 50, "Oncology")

        query = post.call_args.kwargs["data"]["data"]
        self.assertEqual(post.call_count, 2)
        self.assertIn('["amenity"="hospital"]', query)
        self.assertIn('["amenity"="clinic"]', query)
        self.assertIn('["healthcare"="hospital"]', query)
        self.assertIn("medical_centre", query)
        self.assertIn("medical centre", query)
        self.assertEqual(hospitals[0]["rating"], 4.5)
        self.assertEqual(hospitals[0]["review_count"], 120)
        cached = _fetch_overpass_hospitals_cached(11.111, 22.222, 50, "Gastroenterology")
        self.assertEqual(cached[0]["name"], hospitals[0]["name"])
        self.assertEqual(post.call_count, 2)

    def test_overpass_fails_over_after_request_timeout(self):
        from requests.exceptions import Timeout
        from recommendation.hospital_finder import OVERPASS_ENDPOINTS, _fetch_overpass_hospitals_cached

        response = Mock()
        response.status_code = 200
        response.json.return_value = {"elements": [{
            "type": "node", "id": 456, "lat": 12.3456, "lon": 21.1234,
            "tags": {"name": "Regional Oncology Hospital", "amenity": "hospital"},
        }]}
        with patch("recommendation.hospital_finder.requests.post", side_effect=[Timeout("fixture timeout"), response]) as post:
            hospitals = _fetch_overpass_hospitals_cached(12.3456, 21.1234, 200, "Oncology")
        self.assertEqual(post.call_count, 2)
        self.assertEqual([call.args[0] for call in post.call_args_list], list(OVERPASS_ENDPOINTS))
        self.assertEqual(hospitals[0]["name"], "Regional Oncology Hospital")

    def test_expired_hospital_cache_is_served_when_refresh_fails(self):
        import time
        from recommendation.hospital_finder import CACHE_TTL_SECONDS, _SEARCH_CACHE, _cache_load

        key = ("stale-cache-fixture", 12.34, 56.78, 25)
        stale = ({"name": "Cached Regional Hospital"},)
        _SEARCH_CACHE[key] = (time.monotonic() - CACHE_TTL_SECONDS - 1, stale)

        def failed_refresh():
            raise TimeoutError("Overpass unavailable")

        try:
            hospitals = _cache_load(key, failed_refresh)
            self.assertEqual(hospitals[0]["name"], "Cached Regional Hospital")
        finally:
            _SEARCH_CACHE.pop(key, None)

    def test_nominatim_reverse_lookup_is_cached_by_coordinate(self):
        from recommendation.hospital_finder import _nominatim_address, reverse_geocode

        _nominatim_address.cache_clear()
        location = Mock()
        location.raw = {"address": {"city": "Madurai", "state": "Tamil Nadu", "country": "India"}}
        with patch("geopy.geocoders.Nominatim") as nominatim:
            nominatim.return_value.reverse.return_value = location
            first = reverse_geocode(9.93101, 78.12002)
            second = reverse_geocode(9.93102, 78.12003)
        nominatim.assert_called_once()
        self.assertEqual(first["city"], second["city"])
        _nominatim_address.cache_clear()

    def test_prediction_returns_stage_timings_without_loaded_models(self):
        import cv2
        import numpy as np
        from inference import predict_pipeline

        image = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        success, encoded = cv2.imencode(".png", image)
        self.assertTrue(success)
        progress = []
        with patch.object(predict_pipeline, "_cnn_predict", return_value=None), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=None
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=None):
            result = predict_pipeline.predict(encoded.tobytes(), "fixture.png", progress_callback=lambda *event: progress.append(event))
        for stage in ("File Loading", "Image Preprocessing", "Feature Analysis", "ROI Extraction", "CNN Classification", "Swin Transformer Localisation", "nnU-Net Segmentation", "Visualization Generation", "Total Inference"):
            self.assertIn(stage, result["timings"])
            self.assertGreaterEqual(result["timings"][stage], 0)
        self.assertTrue(base64.b64decode(result["original_b64"]).startswith(b"\xff\xd8"))
        self.assertEqual(result["tumour_pixels"], 0)
        self.assertEqual(result["area_mm2"], 0.0)
        self.assertEqual(result["coverage_pct"], 0.0)
        self.assertFalse(result["segmentation_available"])
        self.assertIsNone(result["bbox"])
        self.assertEqual(result["seg_b64"], result["original_b64"])
        self.assertEqual(result["bbox_b64"], result["original_b64"])
        self.assertIn(("CNN Classification", "started", None), progress)
        self.assertTrue(any(event[0] == "ROI Extraction" and event[1] == "completed" for event in progress))

    def test_different_synthetic_masks_give_different_pixel_counts_and_plausibility_guards(self):
        import cv2
        import numpy as np
        from inference import predict_pipeline

        image = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        img_bytes = encoded.tobytes()

        # Synthetic Mask A: disk r=8 inside ROI + stray outside-ROI blob + smaller r=3 ROI component
        mask_a = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(mask_a, (120, 130), 8, 255, -1)
        cv2.circle(mask_a, (165, 130), 3, 255, -1)
        cv2.circle(mask_a, (20, 20), 15, 255, -1)  # outside pancreas ROI -> ignored

        # Synthetic Mask B: larger disk r=14 inside ROI
        mask_b = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(mask_b, (120, 130), 14, 255, -1)

        probs_high = np.ones((256, 256), dtype=np.float32) * 0.92
        swin_box = [0.24, 0.34, 0.72, 0.68]

        with patch.object(predict_pipeline, "_cnn_predict", return_value=0.95), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=swin_box
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=mask_a), patch.object(
            predict_pipeline, "_nnunet_predict_proba", return_value=probs_high
        ):
            res_a = predict_pipeline.predict(img_bytes, "mask_a.png")

        with patch.object(predict_pipeline, "_cnn_predict", return_value=0.95), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=swin_box
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=mask_b), patch.object(
            predict_pipeline, "_nnunet_predict_proba", return_value=probs_high
        ):
            res_b = predict_pipeline.predict(img_bytes, "mask_b.png")

        self.assertTrue(res_a["segmentation_available"])
        self.assertTrue(res_b["segmentation_available"])
        self.assertGreater(res_a["tumour_pixels"], 0)
        self.assertGreater(res_b["tumour_pixels"], res_a["tumour_pixels"])
        self.assertNotEqual(res_a["tumour_pixels"], res_b["tumour_pixels"])
        self.assertEqual(res_a["area_mm2"], round(res_a["tumour_pixels"] * 0.49, 2))
        self.assertEqual(res_b["area_mm2"], round(res_b["tumour_pixels"] * 0.49, 2))
        self.assertEqual(res_a["bbox"], [0.24, 0.34, 0.72, 0.68])
        self.assertNotEqual(res_a["seg_b64"], res_a["original_b64"])
        self.assertNotEqual(res_a["bbox_b64"], res_a["original_b64"])

        # 1) Plausibility check: oversized (>8% of ROI) -> zeros & segmentation_available=False
        mask_big = np.zeros((256, 256), dtype=np.uint8)
        mask_big[85:175, 65:190] = 255
        with patch.object(predict_pipeline, "_cnn_predict", return_value=0.95), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=None
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=mask_big), patch.object(
            predict_pipeline, "_nnunet_predict_proba", return_value=probs_high
        ):
            res_big = predict_pipeline.predict(img_bytes, "mask_big.png")
        self.assertFalse(res_big["segmentation_available"])
        self.assertEqual((res_big["tumour_pixels"], res_big["area_mm2"], res_big["coverage_pct"]), (0, 0.0, 0.0))
        self.assertIsNone(res_big["bbox"])
        self.assertEqual(res_big["seg_b64"], res_big["original_b64"])
        self.assertEqual(res_big["bbox_b64"], res_big["original_b64"])

        # 2) Plausibility check: low mean probability -> zeros & segmentation_available=False
        probs_low = np.ones((256, 256), dtype=np.float32) * 0.52
        with patch.object(predict_pipeline, "_cnn_predict", return_value=0.95), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=swin_box
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=mask_a), patch.object(
            predict_pipeline, "_nnunet_predict_proba", return_value=probs_low
        ):
            res_low_prob = predict_pipeline.predict(img_bytes, "mask_low_prob.png")
        self.assertFalse(res_low_prob["segmentation_available"])
        self.assertEqual((res_low_prob["tumour_pixels"], res_low_prob["area_mm2"], res_low_prob["coverage_pct"]), (0, 0.0, 0.0))

        # 3) Negative scan -> zeros & segmentation_available=False
        with patch.object(predict_pipeline, "_cnn_predict", return_value=0.05), patch.object(
            predict_pipeline, "_swin_predict_bbox", return_value=swin_box
        ), patch.object(predict_pipeline, "_nnunet_predict_mask", return_value=mask_a), patch.object(
            predict_pipeline, "_nnunet_predict_proba", return_value=probs_high
        ):
            res_neg = predict_pipeline.predict(img_bytes, "mask_neg.png")
        self.assertFalse(res_neg["is_tumour"])
        self.assertFalse(res_neg["segmentation_available"])
        self.assertEqual((res_neg["tumour_pixels"], res_neg["area_mm2"], res_neg["coverage_pct"]), (0, 0.0, 0.0))

    def test_background_analysis_job_submission_and_status(self):
        import app as web_module

        original_testing = web_module.app.config.get("TESTING")
        web_module.app.config["TESTING"] = True
        try:
            with tempfile.TemporaryDirectory() as temp_dir, patch.object(web_module, "UPLOAD_DIR", Path(temp_dir)), patch.object(
                web_module._ANALYSIS_EXECUTOR, "submit"
            ):
                client = web_module.app.test_client()
                response = client.post(
                    "/api/analysis",
                    data={"file": (io.BytesIO(b"test-image-bytes"), "scan.png")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 202)
                job_id = response.get_json()["job_id"]
                status = client.get(f"/api/analysis/{job_id}")
                self.assertEqual(status.status_code, 200)
                self.assertEqual(status.get_json()["status"], "queued")
                self.assertEqual(status.get_json()["stage"], "Queued")
        finally:
            web_module._ANALYSIS_CAPACITY.release()
            web_module.app.config["TESTING"] = original_testing

    def test_diagnosis_job_publishes_before_deferred_clinical_enrichment(self):
        import app as web_module

        job_id = "deferred-clinical-fixture"
        initial_result = {"prediction": "No Tumour Detected", "risk_level": "Low", "hospital_search_status": "pending", "timings": {}}
        with web_module._ANALYSIS_JOBS_LOCK:
            web_module._ANALYSIS_JOBS[job_id] = {"status": "queued", "timings": {}}
        self.assertTrue(web_module._ANALYSIS_CAPACITY.acquire(blocking=False))
        try:
            with patch.object(web_module, "_perform_analysis", return_value=initial_result), patch.object(
                web_module._CLINICAL_EXECUTOR, "submit"
            ) as submit:
                web_module._run_analysis_job(job_id, b"fixture", "fixture.png", Path("fixture.png"), {}, 0, 0)
            submit.assert_called_once()
            job = web_module._ANALYSIS_JOBS[job_id]
            self.assertEqual(job["status"], "completed")
            self.assertEqual(job["clinical_status"], "pending")
            self.assertIs(job["result"], initial_result)
        finally:
            with web_module._ANALYSIS_JOBS_LOCK:
                web_module._ANALYSIS_JOBS.pop(job_id, None)

    def test_pdf_is_available_from_analysis_job_before_database_save(self):
        import app as web_module

        job_id = "pdf-before-db-fixture"
        result = {
            "prediction": "No Tumour Detected", "confidence": 0.2, "confidence_pct": 20,
            "tumour_pixels": 3, "filename": "fixture.png", "recommended_hospitals": [],
        }
        with web_module._ANALYSIS_JOBS_LOCK:
            web_module._ANALYSIS_JOBS[job_id] = {"status": "completed", "result": result}
        try:
            with patch("utils.pdf_report.generate_pdf_report", return_value=b"%PDF fixture"):
                response = web_module.app.test_client().get(f"/api/analysis/{job_id}/report")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.mimetype, "application/pdf")
        finally:
            with web_module._ANALYSIS_JOBS_LOCK:
                web_module._ANALYSIS_JOBS.pop(job_id, None)

    def test_cached_faiss_loader_reads_existing_index(self):
        from rag import retriever

        fake_index = object()
        fake_faiss = ModuleType("faiss")
        fake_faiss.read_index = Mock(return_value=fake_index)
        retriever._load_faiss_index.cache_clear()
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                index_dir = Path(temp_dir)
                (index_dir / "medical.faiss").write_bytes(b"index")
                with patch.object(retriever, "INDEX_DIR", index_dir), patch.dict(sys.modules, {"faiss": fake_faiss}):
                    self.assertIs(retriever._load_faiss_index(), fake_index)
                    fake_faiss.read_index.assert_called_once_with(str(index_dir / "medical.faiss"))
        finally:
            retriever._load_faiss_index.cache_clear()

    def test_progressive_radius_expands_until_specialist_threshold(self):
        with patch("recommendation.hospital_finder._fetch_overpass_hospitals_cached") as fetch:
            def _fake(lat, lon, radius_km, requested_speciality):
                if radius_km == 25:
                    return (
                        {"name": "City General", "address": "City", "latitude": lat, "longitude": lon, "distance_km": 4.2, "travel_time_min": 15, "rating": 3.8, "phone": "1", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "General Hospital", "specialities": ["General Hospital"], "source": "OpenStreetMap Overpass", "match_reason": "Nearby hospital", "search_radius_km": 25},
                        {"name": "Metro Clinic", "address": "City", "latitude": lat, "longitude": lon, "distance_km": 6.1, "travel_time_min": 18, "rating": 3.7, "phone": "2", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "General Hospital", "specialities": ["General Hospital"], "source": "OpenStreetMap Overpass", "match_reason": "Nearby hospital", "search_radius_km": 25},
                        {"name": "District Care", "address": "City", "latitude": lat, "longitude": lon, "distance_km": 9.9, "travel_time_min": 22, "rating": 3.6, "phone": "3", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "General Hospital", "specialities": ["General Hospital"], "source": "OpenStreetMap Overpass", "match_reason": "Nearby hospital", "search_radius_km": 25},
                        {"name": "Regional Clinic", "address": "City", "latitude": lat, "longitude": lon, "distance_km": 11.8, "travel_time_min": 26, "rating": 3.5, "phone": "4", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "General Hospital", "specialities": ["General Hospital"], "source": "OpenStreetMap Overpass", "match_reason": "Nearby hospital", "search_radius_km": 25},
                        {"name": "Public Hospital", "address": "City", "latitude": lat, "longitude": lon, "distance_km": 14.5, "travel_time_min": 29, "rating": 3.4, "phone": "5", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "General Hospital", "specialities": ["General Hospital"], "source": "OpenStreetMap Overpass", "match_reason": "Nearby hospital", "search_radius_km": 25},
                    )
                if radius_km == 50:
                    return (
                        {"name": "Cancer Centre East", "address": "East", "latitude": lat, "longitude": lon, "distance_km": 42.0, "travel_time_min": 60, "rating": 4.7, "phone": "6", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "Cancer Centre; Oncology", "specialities": ["Cancer Centre", "Oncology"], "source": "OpenStreetMap Overpass", "match_reason": "Cancer centre", "search_radius_km": 50},
                        {"name": "Oncology Institute", "address": "East", "latitude": lat, "longitude": lon, "distance_km": 45.0, "travel_time_min": 62, "rating": 4.5, "phone": "7", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "Oncology", "specialities": ["Oncology"], "source": "OpenStreetMap Overpass", "match_reason": "Oncology", "search_radius_km": 50},
                        {"name": "HPB Centre", "address": "East", "latitude": lat, "longitude": lon, "distance_km": 48.0, "travel_time_min": 64, "rating": 4.6, "phone": "8", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "HPB Surgery", "specialities": ["HPB Surgery"], "source": "OpenStreetMap Overpass", "match_reason": "HPB Surgery", "search_radius_km": 50},
                        {"name": "Surgical Oncology Unit", "address": "East", "latitude": lat, "longitude": lon, "distance_km": 49.0, "travel_time_min": 66, "rating": 4.4, "phone": "9", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "Surgical Oncology", "specialities": ["Surgical Oncology"], "source": "OpenStreetMap Overpass", "match_reason": "Surgical Oncology", "search_radius_km": 50},
                        {"name": "Gastro Centre", "address": "East", "latitude": lat, "longitude": lon, "distance_km": 49.5, "travel_time_min": 70, "rating": 4.3, "phone": "10", "website": "https://example.com", "directions_url": "https://example.com", "speciality": "Gastroenterology; Oncology", "specialities": ["Gastroenterology", "Oncology"], "source": "OpenStreetMap Overpass", "match_reason": "Gastroenterology", "search_radius_km": 50},
                    )
                return ()
            fetch.side_effect = _fake
            hospitals = find_hospitals(latitude=17.385, longitude=78.487, speciality="Oncology", limit=5)
        self.assertGreaterEqual(sum(1 for hospital in hospitals if hospital.get("specialty_match_score", 0) >= 80), 5)
        self.assertTrue(any(hospital.get("search_radius_km") == 50 for hospital in hospitals))

    def test_enrichment_adds_rich_clinical_output(self):
        result = enrich_result({"prediction": "Tumour Present", "confidence_pct": 78, "area_mm2": 42.5, "coverage_pct": 6.1})
        self.assertIn("confidence_interpretation", result)
        self.assertIn("risk_assessment", result)
        self.assertIn("explainability", result)
        self.assertIn("clinical_guidance", result)
        self.assertIn("rag_sources", result)

    def test_enrichment_keeps_location_metadata(self):
        with patch("clinical_service.find_hospitals", return_value=[]):
            result = enrich_result(
                {"prediction": "Tumour Present", "confidence_pct": 78, "area_mm2": 42.5, "coverage_pct": 6.1},
                {"latitude": 17.385, "longitude": 78.487, "city": "Hyderabad", "state": "Telangana", "country": "India"},
            )
        self.assertIn("location_metadata", result)
        self.assertEqual(result["location_metadata"]["city"], "Hyderabad")

    def test_pdf_is_generated(self):
        pdf = generate_pdf_report(
            {"filename": "fixture.png", "id": 1},
            {
                "prediction": "No Tumour Detected", "confidence_pct": 20, "risk_level": "Low",
                "hospital_search_radius_km": 100,
                "recommended_hospitals": [{
                    "name": "Tamil Nadu Cancer Institute", "address": "Madurai, Tamil Nadu", "distance_km": 50,
                    "phone": "123", "rating": 4.5, "review_count": 50,
                    "recommendation_reasons": ["Oncology Department"], "search_radius_km": 100,
                }],
            },
        )
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_early_pdf_contains_guidance_before_deferred_enrichment(self):
        from clinical_service import enrich_result_core
        from utils import pdf_report

        result = enrich_result_core(
            {"prediction": "No Tumour Detected", "confidence": 0.2, "confidence_pct": 20, "tumour_pixels": 0, "features": {}},
            {"latitude": 9.93, "longitude": 78.12},
        )
        captured_lists = {}
        original_append = pdf_report._append_list

        def capture_list(story, title, items, *styles):
            captured_lists[title] = list(items)
            return original_append(story, title, items, *styles)

        with patch.object(pdf_report, "_append_list", side_effect=capture_list):
            pdf = generate_pdf_report({"filename": "fixture.png", "id": "fixture"}, result)

        self.assertTrue(pdf.startswith(b"%PDF"))
        for section in ("Next steps", "Lifestyle precautions", "Dietary suggestions", "Follow-up guidance", "Risk drivers"):
            self.assertTrue(captured_lists[section], section)

    def test_pdf_falls_back_when_reportlab_is_unavailable(self):
        original_import = builtins.__import__

        def _blocked_reportlab_import(name, *args, **kwargs):
            if name.startswith("reportlab"):
                raise ImportError("reportlab not installed")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_blocked_reportlab_import):
            pdf = generate_pdf_report({"filename": "fixture.png", "id": 1}, {"prediction": "No Tumour Detected", "confidence_pct": 20, "risk_level": "Low", "recommended_hospitals": []})
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_report_images_use_readable_dimensions(self):
        from PIL import Image

        image_buffer = io.BytesIO()
        Image.new("RGB", (256, 256), "black").save(image_buffer, format="PNG")
        image_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")

        from reportlab.lib.units import cm
        from reportlab.lib.utils import ImageReader
        from reportlab.platypus import Image as RLImage
        from utils.pdf_report import _image

        image = _image(image_data, RLImage, ImageReader, 16.5 * cm, 18.5 * cm)
        self.assertGreater(image.drawWidth, 15 * cm)
        self.assertGreater(image.drawHeight, 15 * cm)

    def test_backend_health_cors_and_upload_validation(self):
        import app as web_module

        client = web_module.app.test_client()
        health = client.get("/health", headers={"Origin": "http://localhost:5001"})
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.get_json()["status"], "ok")
        self.assertEqual(health.headers.get("Access-Control-Allow-Origin"), "http://localhost:5001")

        missing = client.post("/api/predict")
        self.assertEqual(missing.status_code, 400)

        bad_ext = client.post("/api/predict", data={"file": (io.BytesIO(b"x"), "notes.txt")}, content_type="multipart/form-data")
        self.assertEqual(bad_ext.status_code, 400)

        empty_file = client.post("/api/predict", data={"file": (io.BytesIO(b""), "scan.png")}, content_type="multipart/form-data")
        self.assertEqual(empty_file.status_code, 400)

        with patch.object(web_module, "MAX_UPLOAD_BYTES", 4):
            oversized = client.post("/api/predict", data={"file": (io.BytesIO(b"12345"), "scan.png")}, content_type="multipart/form-data")
        self.assertEqual(oversized.status_code, 413)

    def test_backend_hospitals_and_doc_pdfs(self):
        import app as web_module

        client = web_module.app.test_client()
        bad_hosp = client.post("/api/hospitals", json={})
        self.assertEqual(bad_hosp.status_code, 400)

        specialist = {
            "name": "Hyderabad Oncology Centre", "address": "Hyderabad", "latitude": 17.385, "longitude": 78.487,
            "distance_km": 3.0, "travel_time_min": 15, "rating": 4.6, "review_count": 100,
            "phone": "123", "website": "https://example.com", "directions_url": "https://www.openstreetmap.org",
            "speciality": "Oncology; Pancreatic Surgery", "specialities": ["Oncology", "Pancreatic Surgery"],
            "search_radius_km": 25, "source": "fixture",
        }
        with patch("app.find_hospitals", return_value=[specialist]):
            resp = client.post("/api/hospitals", json={"latitude": 17.385, "longitude": 78.487, "speciality": "Oncology"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["count"], 1)
        self.assertEqual(resp.get_json()["hospitals"][0]["name"], "Hyderabad Oncology Centre")

        expl = client.get("/api/report/explanation")
        self.assertEqual(expl.status_code, 200)
        self.assertEqual(expl.mimetype, "application/pdf")
        self.assertTrue(expl.data.startswith(b"%PDF"))

        steps = client.get("/api/report/steps")
        self.assertEqual(steps.status_code, 200)
        self.assertEqual(steps.mimetype, "application/pdf")
        self.assertTrue(steps.data.startswith(b"%PDF"))

    def test_ensure_model_file_downloads_from_hf_hub(self):
        from inference import predict_pipeline

        def fake_hf_download(*, repo_id, filename, revision, local_dir, token=None):
            out = Path(local_dir) / filename
            out.write_bytes(b"weights-payload")
            return str(out)

        with tempfile.TemporaryDirectory() as tmp_dir:
            target = Path(tmp_dir) / "resnet18_classifier.pth"
            with patch.dict(
                os.environ,
                {
                    "HF_MODEL_REPO_ID": "srikanth2210/pancreaai-models",
                    "HF_MODEL_REVISION": "main",
                    "HF_TOKEN": "hf_dummy_token",
                    "AUTO_DOWNLOAD_MODELS": "true",
                },
            ), patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_download) as dl_mock:
                ok = predict_pipeline._ensure_model_file(target, "CNN_MODEL_URL", "resnet18_classifier.pth")
                self.assertTrue(ok)
                self.assertEqual(target.read_bytes(), b"weights-payload")
                dl_mock.assert_called_once()
                self.assertEqual(dl_mock.call_args.kwargs["repo_id"], "srikanth2210/pancreaai-models")
                self.assertEqual(dl_mock.call_args.kwargs["filename"], "resnet18_classifier.pth")
                self.assertEqual(dl_mock.call_args.kwargs["token"], "hf_dummy_token")

                # Existing file is skipped without re-downloading
                dl_mock.reset_mock()
                ok_cached = predict_pipeline._ensure_model_file(target, "CNN_MODEL_URL", "resnet18_classifier.pth")
                self.assertTrue(ok_cached)
                dl_mock.assert_not_called()

            # Public repo with HF_TOKEN unset and *_URL unset omits token argument
            target_public = Path(tmp_dir) / "swin_localizer.pth"
            with patch.dict(
                os.environ,
                {
                    "HF_MODEL_REPO_ID": "srikanth2210/pancreaai-models",
                    "HF_MODEL_REVISION": "main",
                    "AUTO_DOWNLOAD_MODELS": "true",
                    "HF_TOKEN": "",
                    "SWIN_MODEL_URL": "",
                },
            ), patch("huggingface_hub.hf_hub_download", side_effect=fake_hf_download) as dl_pub:
                ok_pub = predict_pipeline._ensure_model_file(target_public, "SWIN_MODEL_URL", "swin_localizer.pth")
                self.assertTrue(ok_pub)
                self.assertEqual(target_public.read_bytes(), b"weights-payload")
                self.assertNotIn("token", dl_pub.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()

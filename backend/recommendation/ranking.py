"""Disease-aware hospital ranking for pancreatic tumour care."""

from __future__ import annotations

import math


SPECIALTY_SCORES = {
    "pancreatic surgery": 100.0,
    "pancreatic": 100.0,
    "gastro surgical oncology": 100.0,
    "surgical oncology": 100.0,
    "hpb surgery": 100.0,
    "cancer institute": 95.0,
    "cancer centre": 95.0,
    "cancer center": 95.0,
    "cancer hospital": 95.0,
    "oncology": 90.0,
    "gastroenterology": 90.0,
    "tertiary care": 15.0,
    "multi-speciality": 5.0,
}

_PANCREATIC_TERMS = {
    "oncology": "Oncology Services",
    "surgical oncology": "Oncology Services",
    "cancer centre": "Cancer Treatment Facilities",
    "hpb surgery": "HPB Surgery Unit",
    "gastro surgical oncology": "Gastro Surgical Oncology Services",
    "gastroenterology": "Gastroenterology Department",
    "cancer institute": "Cancer Institute",
    "cancer centre": "Cancer Centre",
    "cancer center": "Cancer Center",
    "pancreatic surgery": "Pancreatic Surgery Services",
}


def _specialties(hospital: dict) -> set[str]:
    values = hospital.get("specialities") or hospital.get("specialty_list")
    if not values:
        values = str(hospital.get("speciality", "")).split(";")
    return {str(item).strip().lower() for item in values if str(item).strip()}


def _hospital_text(hospital: dict, specialties: set[str]) -> str:
    return " ".join((str(hospital.get("name", "")), str(hospital.get("speciality", "")), *specialties)).lower()


def _hospital_tier(hospital: dict, specialties: set[str]) -> int:
    text = _hospital_text(hospital, specialties)
    if any(term in text for term in ("cancer hospital", "oncology hospital", "cancer institute", "surgical oncology centre", "surgical oncology center", "cancer centre", "cancer center")):
        return 1
    if "oncology" in text and any(term in text for term in ("multi-speciality", "multispeciality", "multi specialty", "multispecialty")):
        return 2
    if any(term in text for term in ("tertiary", "medical college", "government hospital", "govt hospital", "teaching hospital", "university hospital", "referral hospital", "multi-speciality", "multispeciality", "multi specialty", "multispecialty")):
        return 3
    return 4


def _specialty_score(hospital: dict) -> float:
    specialties = _specialties(hospital)
    text = " ".join(specialties)
    return max((score for term, score in SPECIALTY_SCORES.items() if term in text), default=5.0)


def _hospital_match_components(hospital: dict, specialties: set[str]) -> dict[str, float]:
    text = _hospital_text(hospital, specialties)
    oncology_score = 30.0 if "oncology" in text else 0.0
    cancer_score = 25.0 if "cancer" in text else 0.0
    gastro_score = 20.0 if "gastroenterology" in text else 0.0
    rating = max(0.0, min(5.0, float(hospital.get("rating", 0) or 0)))
    distance = max(0.0, float(hospital.get("distance_km", 0) or 0))
    distance_score = max(0.0, 10.0 * (1.0 - distance / 500.0))
    return {
        "oncology_services": oncology_score,
        "cancer_services": cancer_score,
        "gastroenterology_services": gastro_score,
        "rating": round(rating / 5.0 * 15.0, 1),
        "distance": round(distance_score, 1),
    }


def _distance_score(distance_km: float, search_radius_km: float) -> float:
    if search_radius_km <= 0:
        return 100.0
    return max(0.0, min(100.0, 100.0 * (1.0 - distance_km / search_radius_km)))


def _review_score(review_count: int) -> float:
    return min(100.0, 100.0 * math.log1p(max(0, review_count)) / math.log1p(1000))


def _recommendation_reasons(specialties: set[str]) -> list[str]:
    reasons = []
    for specialty, reason in _PANCREATIC_TERMS.items():
        if specialty in specialties and reason not in reasons:
            reasons.append(reason)
    if "oncology" in specialties or "surgical oncology" in specialties or "cancer centre" in specialties:
        reasons.append("Suitable for Pancreatic Tumour Evaluation")
    if not reasons:
        reasons.append("Nearby alternative; confirm pancreatic tumour services before attending")
    return reasons


def rank_hospitals(hospitals: list[dict], speciality: str = "Oncology", condition: str = "pancreatic_tumour") -> list[dict]:
    """Rank live hospital results by specialty, rating, review volume, and distance."""
    del speciality  # Retained for API compatibility; disease relevance drives this ranking.

    for hospital in hospitals:
        specialties = _specialties(hospital)
        specialty_score = _specialty_score(hospital) if condition == "pancreatic_tumour" else (100.0 if hospital.get("speciality_match") else 5.0)
        rating = max(0.0, min(5.0, float(hospital.get("rating", 0) or 0)))
        review_count = max(0, int(hospital.get("review_count", 0) or 0))
        distance = max(0.0, float(hospital.get("distance_km", 0) or 0))
        search_radius = float(hospital.get("search_radius_km", 500) or 500)
        rating_score = (rating / 5.0) * 100.0
        review_score = _review_score(review_count)
        distance_score = _distance_score(distance, search_radius)
        match_components = _hospital_match_components(hospital, specialties)
        hospital_match_score = round(sum(match_components.values()), 1)
        hospital_tier = _hospital_tier(hospital, specialties)
        recommendation_score = round(
            (specialty_score / 100.0 * 50.0)
            + (rating_score / 100.0 * 20.0)
            + (review_score / 100.0 * 15.0)
            + (distance_score / 100.0 * 15.0),
            1,
        )

        if specialty_score >= 80 and recommendation_score >= 60:
            category = "Highly Recommended"
        elif specialty_score >= 60 and recommendation_score >= 45:
            category = "Recommended"
        else:
            category = "Tertiary Care Alternatives" if specialty_score >= 15 else "Low-Relevance Alternative"

        reason = "; ".join(_recommendation_reasons(specialties))
        if specialty_score < 50:
            reason = "No dedicated pancreatic tumour centre was available; included as a nearby hospital alternative. Confirm services before attending."

        hospital.update({
            "speciality_match": specialty_score >= 65,
            "specialty_match_score": round(specialty_score, 1),
            "hospital_match_score": hospital_match_score,
            "hospital_match_components": match_components,
            "hospital_tier": hospital_tier,
            "rating_score": round(rating_score, 1),
            "review_score": round(review_score, 1),
            "distance_score": round(distance_score, 1),
            "recommendation_score": recommendation_score,
            "recommendation_confidence": recommendation_score,
            "recommendation_category": category,
            "recommendation_reasons": _recommendation_reasons(specialties),
            "selection_reason": reason,
            "ranking_basis": "Hospital tier, then oncology 30%, cancer 25%, gastroenterology 20%, rating 15%, distance 10%",
        })

    return sorted(
        hospitals,
        key=lambda item: (
            int(item.get("hospital_tier", 4)),
            -float(item.get("hospital_match_score", 0)),
            -float(item.get("recommendation_score", 0)),
            float(item.get("distance_km", 0) or 0),
            str(item.get("name", "")),
        ),
    )

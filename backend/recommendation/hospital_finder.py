"""Location-aware hospital discovery using OpenStreetMap and Nominatim."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from functools import lru_cache
from urllib.parse import quote_plus

from .ranking import rank_hospitals
from .curated_hospitals import CURATED_HOSPITALS, KNOWN_CITIES

logger = logging.getLogger(__name__)

try:
    import requests
except ImportError:  # pragma: no cover - optional dependency
    requests = None

try:
    from geopy.distance import geodesic
except ImportError:  # pragma: no cover - fallback path
    geodesic = None

SEARCH_RADII_KM = (25, 50, 100, 200, 500)
CACHE_TTL_SECONDS = 24 * 60 * 60
MAX_SEARCH_CACHE_ENTRIES = 512
NOMINATIM_TIMEOUT_SECONDS = 3
OVERPASS_TIMEOUT_SECONDS = 5
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
_SEARCH_CACHE: dict[tuple, tuple[float, tuple[dict, ...]]] = {}
_SEARCH_CACHE_LOCK = threading.Lock()
_SEARCH_LOAD_LOCKS: dict[tuple, threading.Lock] = {}
_OVERPASS_DIAGNOSTICS: dict[tuple, dict] = {}
_SEARCH_STATUS: dict[tuple, tuple[float, dict]] = {}


def _normalize_speciality(speciality: str | None) -> str:
    return speciality.strip() if speciality and speciality.strip() else "Oncology"


def _safe_float(value) -> float | None:
    if value in (None, "", "null"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _travel_time_minutes(distance_km: float) -> int:
    if distance_km <= 0:
        return 10
    return max(10, int(round((distance_km / 35) * 60)))


def _directions_url(latitude: float | None, longitude: float | None, destination_latitude: float, destination_longitude: float) -> str:
    if latitude is None or longitude is None:
        return f"https://www.openstreetmap.org/?mlat={destination_latitude}&mlon={destination_longitude}#map=14/{destination_latitude}/{destination_longitude}"
    return f"https://www.openstreetmap.org/directions?engine=fossgis_osrm_car&route={latitude},{longitude};{destination_latitude},{destination_longitude}"


def _build_address(tags: dict) -> str:
    parts = [
        tags.get("addr:housenumber"),
        tags.get("addr:street"),
        tags.get("addr:city") or tags.get("addr:town") or tags.get("addr:village"),
        tags.get("addr:state"),
        tags.get("addr:country"),
    ]
    cleaned = [str(part).strip() for part in parts if str(part or "").strip()]
    if cleaned:
        return ", ".join(cleaned)
    return "Address unavailable"


def _infer_specialties(tags: dict, name: str) -> list[str]:
    text = " ".join(
        [
            name or "",
            tags.get("name") or "",
            tags.get("operator") or "",
            tags.get("healthcare:speciality") or "",
            tags.get("medical_specialty") or "",
            tags.get("speciality") or "",
            " ".join(str(value) for value in tags.values() if value),
        ]
    ).lower()

    specialties = set()

    if any(token in text for token in ("oncology", "cancer", "pancreatic cancer", "tumour centre", "tumor centre")):
        specialties.add("Oncology")
    if "gastroenterology" in text or "gastro oncology" in text or "gastro-oncology" in text:
        specialties.add("Gastroenterology")
    if "surgical oncology" in text or ("surgical" in text and "oncology" in text):
        specialties.add("Surgical Oncology")
    if "pancreatic" in text or "pancreas surgery" in text:
        specialties.add("Pancreatic Surgery")
    if "radiology" in text:
        specialties.add("Radiology")
    if any(token in text for token in ("hpb", "hepato-pancreato-biliary", "hepatopancreatobiliary")):
        specialties.add("HPB Surgery")
    if any(token in text for token in ("advanced imaging", "pet-ct", "pet ct", "mri", "diagnostic imaging")):
        specialties.add("Advanced Imaging")
    if any(token in text for token in ("cancer centre", "cancer center", "cancer hospital", "cancer institute")):
        specialties.add("Cancer Institute")
    if "gastro surgical oncology" in text or "gastro-surgical oncology" in text:
        specialties.add("Gastro Surgical Oncology")
    if any(token in text for token in ("tertiary care", "university hospital", "referral hospital", "medical college hospital")):
        specialties.add("Tertiary Care")

    return sorted(specialties)


def _speciality_match(requested: str, hospital_specialties: list[str]) -> bool:
    del requested
    return _specialty_priority(hospital_specialties) >= 0.65


def _specialty_priority(specialties: list[str] | set[str]) -> float:
    text = " ".join(str(item).lower() for item in specialties)
    if any(term in text for term in ("pancreatic", "gastro surgical oncology", "surgical oncology", "hpb surgery")):
        return 1.0
    if any(term in text for term in ("cancer institute", "cancer centre", "cancer center", "cancer hospital")):
        return 0.95
    if "oncology" in text or "gastroenterology" in text:
        return 0.9
    if "tertiary care" in text:
        return 0.15
    return 0.0


def _hospital_key(hospital: dict) -> str:
    name = re.sub(r"[^a-z0-9]+", "", str(hospital.get("name", "")).lower())
    latitude = round(float(hospital.get("latitude", 0) or 0), 2)
    longitude = round(float(hospital.get("longitude", 0) or 0), 2)
    return f"{name}:{latitude}:{longitude}"


def _is_specialist_hospital(hospital: dict) -> bool:
    specialties = [str(item).strip().lower() for item in (hospital.get("specialities") or hospital.get("speciality_list") or []) if str(item).strip()]
    if not specialties:
        specialties = [str(part).strip().lower() for part in str(hospital.get("speciality", "")).split(";") if str(part).strip()]
    if not specialties:
        specialties = _infer_specialties({}, str(hospital.get("name", "")))
    return _specialty_priority(specialties) >= 0.65


def _format_distance(distance_km: float) -> float:
    return round(float(distance_km), 1)


def _distance_between(origin: tuple[float, float], destination: tuple[float, float]) -> float:
    if geodesic:
        return geodesic(origin, destination).km

    lat1, lon1 = map(math.radians, origin)
    lat2, lon2 = map(math.radians, destination)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def _bbox_for_radius(latitude: float, longitude: float, radius_km: int) -> tuple[float, float, float, float]:
    latitude_delta = radius_km / 111.32
    longitude_delta = radius_km / (111.32 * max(math.cos(math.radians(latitude)), 0.01))
    return (
        latitude - latitude_delta,
        longitude - longitude_delta,
        latitude + latitude_delta,
        longitude + longitude_delta,
    )


def _cache_load(key: tuple, loader) -> tuple[dict, ...]:
    now = time.monotonic()
    with _SEARCH_CACHE_LOCK:
        cached = _SEARCH_CACHE.get(key)
        if cached and now - cached[0] < CACHE_TTL_SECONDS:
            return tuple(dict(item) for item in cached[1])
        stale = cached
        load_lock = _SEARCH_LOAD_LOCKS.setdefault(key, threading.Lock())

    try:
        with load_lock:
            with _SEARCH_CACHE_LOCK:
                cached = _SEARCH_CACHE.get(key)
                if cached and time.monotonic() - cached[0] < CACHE_TTL_SECONDS:
                    return tuple(dict(item) for item in cached[1])
                stale = cached or stale
            try:
                result = tuple(loader())
            except Exception:
                if stale:
                    with _SEARCH_CACHE_LOCK:
                        _SEARCH_CACHE[key] = (time.monotonic(), stale[1])
                    logger.warning("Hospital cache stale-refresh failed; serving cached results key=%s count=%s", key, len(stale[1]))
                    return tuple(dict(item) for item in stale[1])
                raise
            with _SEARCH_CACHE_LOCK:
                _SEARCH_CACHE[key] = (time.monotonic(), tuple(dict(item) for item in result))
                while len(_SEARCH_CACHE) > MAX_SEARCH_CACHE_ENTRIES:
                    oldest_key = min(_SEARCH_CACHE, key=lambda cache_key: _SEARCH_CACHE[cache_key][0])
                    _SEARCH_CACHE.pop(oldest_key, None)
            return tuple(dict(item) for item in result)
    finally:
        with _SEARCH_CACHE_LOCK:
            if _SEARCH_LOAD_LOCKS.get(key) is load_lock:
                _SEARCH_LOAD_LOCKS.pop(key, None)


def _set_search_status(key: tuple, status: dict) -> None:
    with _SEARCH_CACHE_LOCK:
        _SEARCH_STATUS[key] = (time.monotonic(), dict(status))
        while len(_SEARCH_STATUS) > 512:
            oldest_key = min(_SEARCH_STATUS, key=lambda item: _SEARCH_STATUS[item][0])
            _SEARCH_STATUS.pop(oldest_key, None)


def get_hospital_search_status(latitude: float | None, longitude: float | None) -> dict:
    if latitude is None or longitude is None:
        return {"search_radius_km": 0, "warning": "Live hospital search requires detected GPS coordinates."}
    key = (round(float(latitude), 4), round(float(longitude), 4))
    with _SEARCH_CACHE_LOCK:
        cached = _SEARCH_STATUS.get(key)
        return dict(cached[1]) if cached else {}


def _hospital_record(name: str, address: str, latitude: float, longitude: float, origin: tuple[float, float],
                     specialties: list[str], rating: float = 0.0, review_count: int = 0,
                     phone: str = "Not available", website: str = "", source: str = "", state: str = "") -> dict:
    distance = _distance_between(origin, (latitude, longitude))
    directions = _directions_url(origin[0], origin[1], latitude, longitude)
    match_score = _specialty_priority(specialties)
    reasons = []
    specialty_text = " ".join(specialties).lower()
    if "oncology" in specialty_text or "cancer" in specialty_text:
        reasons.append("Oncology Department")
    if "gastroenterology" in specialty_text:
        reasons.append("Gastroenterology Services")
    if "surgical oncology" in specialty_text or "hpb surgery" in specialty_text or "gastro surgical oncology" in specialty_text:
        reasons.append("Surgical Oncology Unit")
    if "pancreatic" in specialty_text:
        reasons.append("Pancreatic Surgery Services")
    if match_score >= 0.65:
        reasons.append("Suitable for Pancreatic Tumour Evaluation")

    return {
        "name": name,
        "address": address or "Address unavailable",
        "state": state,
        "latitude": latitude,
        "longitude": longitude,
        "distance_km": _format_distance(distance),
        "travel_time_min": _travel_time_minutes(distance),
        "rating": round(max(0.0, min(5.0, rating)), 1),
        "review_count": max(0, int(review_count or 0)),
        "phone": phone or "Not available",
        "website": website or f"https://www.openstreetmap.org/search?query={quote_plus(name)}",
        "directions_url": directions,
        "speciality": "; ".join(specialties),
        "specialities": specialties,
        "speciality_match_score": match_score,
        "recommendation_reasons": reasons,
        "source": source,
    }


def _fetch_overpass_hospitals_cached(latitude: float, longitude: float, radius_km: int, requested_speciality: str) -> tuple[dict, ...]:
    if requests is None:
        raise RuntimeError("requests is required for live hospital discovery.")
    del requested_speciality
    cache_key = ("overpass", round(latitude, 4), round(longitude, 4), radius_km)

    def load():
        search_terms = (
            "pancreatic", "oncology", "cancer", "gastroenterology", "gastro oncology", "gastro-oncology",
            "surgical oncology", "hpb", "hepato-pancreato-biliary", "medical college", "tertiary",
            "government hospital", "multi-speciality", "multispeciality",
        )
        keyword_regex = "|".join(re.escape(word) for word in search_terms)
        query = f"""
        [out:json][timeout:5];
        (
          nwr(around:{radius_km * 1000},{latitude},{longitude})["amenity"="hospital"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["healthcare"="hospital"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["healthcare:speciality"~"{keyword_regex}",i];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["medical_specialty"~"{keyword_regex}",i];
        );
        out center tags;
        """
        fallback_query = f"""
        [out:json][timeout:5];
        (
          nwr(around:{radius_km * 1000},{latitude},{longitude})["amenity"="hospital"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["healthcare"="hospital"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["amenity"="clinic"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["healthcare"="clinic"];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["healthcare"~"medical_centre|medical_center",i];
          nwr(around:{radius_km * 1000},{latitude},{longitude})["name"~"medical centre|medical center",i];
        );
        out center tags;
        """
        headers = {"User-Agent": "PancreaAI/1.0", "Accept": "application/json"}

        def request_query(query_text: str, query_kind: str) -> tuple[list[dict], int, str]:
            failures = []
            for request_url in OVERPASS_ENDPOINTS:
                logger.debug("Overpass request: gps=%s,%s radius_km=%s url=%s query_type=%s query=%s",
                             latitude, longitude, radius_km, request_url, query_kind, query_text)
                try:
                    response = requests.post(request_url, data={"data": query_text}, headers=headers, timeout=OVERPASS_TIMEOUT_SECONDS)
                    status_code = int(getattr(response, "status_code", 0) or 0)
                    logger.info("Overpass response: radius_km=%s query_type=%s status_code=%s", radius_km, query_kind, status_code)
                    response.raise_for_status()
                    return response.json().get("elements", []), status_code, request_url
                except Exception as exc:
                    failures.append(exc)
                    logger.warning("Overpass request failed: radius_km=%s query_type=%s url=%s error=%s",
                                   radius_km, query_kind, request_url, exc)
            raise RuntimeError(
                f"All OpenStreetMap Overpass endpoints failed for {query_kind} at {radius_km} km."
            ) from failures[-1]

        elements, status_code, request_url = request_query(query, "specialist-and-hospital")
        query_kind = "specialist-and-hospital"
        if not elements:
            logger.info("Overpass primary query returned zero elements; retrying clinic/medical-centre tags radius_km=%s", radius_km)
            fallback_elements, fallback_status, fallback_url = request_query(fallback_query, "clinic-and-medical-centre-fallback")
            if fallback_elements:
                elements = fallback_elements
                status_code = fallback_status
                request_url = fallback_url
                query_kind = "clinic-and-medical-centre-fallback"
        _OVERPASS_DIAGNOSTICS[cache_key] = {
            "request_url": request_url,
            "query": fallback_query if query_kind.endswith("fallback") else query,
            "response_status_code": status_code,
            "query_type": query_kind,
            "raw_hospitals": len(elements),
        }
        hospitals = []
        logger.info("Hospital search radius=%s km source=OpenStreetMap Overpass raw hospitals found before filtering=%s", radius_km, len(elements))
        seen_elements: set[tuple] = set()
        for entry in elements:
            tags = entry.get("tags") or {}
            name = tags.get("name") or tags.get("operator")
            center = entry.get("center") or {}
            lat = entry.get("lat", center.get("lat"))
            lon = entry.get("lon", center.get("lon"))
            if not name or lat is None or lon is None:
                logger.debug("Overpass hospital rejected: element_id=%s reason=missing name or coordinates", entry.get("id"))
                continue
            element_key = (entry.get("type"), entry.get("id"))
            if element_key in seen_elements:
                logger.debug("Overpass hospital rejected: element_id=%s reason=duplicate element", entry.get("id"))
                continue
            seen_elements.add(element_key)
            specialties = _infer_specialties(tags, name)
            record = _hospital_record(
                name, _build_address(tags), float(lat), float(lon), (latitude, longitude), specialties,
                rating=_safe_float(tags.get("stars") or tags.get("rating")) or 0.0,
                review_count=int(_safe_float(tags.get("rating:count") or tags.get("reviews")) or 0),
                phone=tags.get("phone") or tags.get("contact:phone") or "Not available",
                website=tags.get("website") or tags.get("contact:website") or tags.get("url") or "",
                source="OpenStreetMap Overpass",
                state=tags.get("addr:state", ""),
            )
            if record["distance_km"] <= radius_km:
                hospitals.append(record)
            else:
                logger.debug("Overpass hospital rejected: name=%s reason=outside radius distance_km=%.1f radius_km=%s", name, record["distance_km"], radius_km)
        _OVERPASS_DIAGNOSTICS[cache_key]["after_filtering"] = len(hospitals)
        logger.info("Hospital search radius=%s km source=OpenStreetMap Overpass hospitals remaining after filtering=%s", radius_km, len(hospitals))
        return hospitals

    logger.info("Hospital search source=OpenStreetMap Overpass radius_km=%s", radius_km)
    return _cache_load(cache_key, load)


@lru_cache(maxsize=512)
def _nominatim_address(latitude: float, longitude: float) -> dict:
    from geopy.geocoders import Nominatim

    geolocator = Nominatim(user_agent="pancreaai", timeout=NOMINATIM_TIMEOUT_SECONDS)
    location = geolocator.reverse((latitude, longitude), exactly_one=True, language="en")
    if not location:
        return {}
    address = (location.raw or {}).get("address") or {}
    return {
        "city": address.get("city") or address.get("town") or address.get("village") or address.get("municipality") or "",
        "state": address.get("state") or address.get("state_district"),
        "country": address.get("country"),
    }


def geocode_city(city_name: str | None) -> dict | None:
    if not city_name or not str(city_name).strip():
        return None
    cleaned = str(city_name).strip()
    key = re.sub(r"[^a-z0-9]+", "", cleaned.lower())
    for known_key, data in KNOWN_CITIES.items():
        known_clean = re.sub(r"[^a-z0-9]+", "", known_key.lower())
        if known_clean == key or known_clean in key or key in known_clean:
            return dict(data)

    try:
        from geopy.geocoders import Nominatim
        geolocator = Nominatim(user_agent="pancreaai_geocode", timeout=NOMINATIM_TIMEOUT_SECONDS)
        location = geolocator.geocode(cleaned, language="en", addressdetails=True)
        if location and location.latitude is not None and location.longitude is not None:
            raw_addr = (location.raw or {}).get("address") or {}
            detected_city = (
                raw_addr.get("city")
                or raw_addr.get("town")
                or raw_addr.get("village")
                or raw_addr.get("municipality")
                or raw_addr.get("county")
                or cleaned
            )
            return {
                "city": detected_city,
                "state": raw_addr.get("state") or raw_addr.get("state_district"),
                "country": raw_addr.get("country"),
                "latitude": float(location.latitude),
                "longitude": float(location.longitude),
            }
    except Exception as exc:
        logger.warning("Nominatim forward geocode failed: city=%s error=%s", cleaned, exc)

    return None


def get_curated_fallback_hospitals(latitude: float, longitude: float, speciality: str = "Oncology",
                                   state: str | None = None, limit: int = 5) -> list[dict]:
    requested_speciality = _normalize_speciality(speciality)
    records = []
    origin = (latitude, longitude)
    for item in CURATED_HOSPITALS:
        h_lat = float(item["latitude"])
        h_lon = float(item["longitude"])
        specialties = list(item.get("specialities") or [])
        rec = _hospital_record(
            name=item["name"],
            address=item["address"],
            latitude=h_lat,
            longitude=h_lon,
            origin=origin,
            specialties=specialties,
            rating=float(item.get("rating", 4.7) or 4.7),
            review_count=int(item.get("review_count", 500) or 500),
            phone=str(item.get("phone", "Not available") or "Not available"),
            website=str(item.get("website", "") or ""),
            source="PancreaAI Specialist Registry",
            state=str(item.get("state", "") or ""),
        )
        rec["search_radius_km"] = min(
            (r for r in SEARCH_RADII_KM if rec["distance_km"] <= r),
            default=max(SEARCH_RADII_KM, default=500),
        )
        records.append(rec)

    local_records = [item for item in records if _same_state(str(item.get("state") or item.get("address", "")), state or "")]
    pool = local_records or records
    ranked = rank_hospitals(pool, requested_speciality)[:min(5, limit)]
    return ranked


def reverse_geocode(latitude: float | None, longitude: float | None, city: str | None = None,
                    state: str | None = None, country: str | None = None) -> dict:
    metadata = {
        "city": city.strip() if city else "",
        "state": state,
        "country": country,
        "latitude": _safe_float(latitude),
        "longitude": _safe_float(longitude),
    }

    if metadata["latitude"] is None or metadata["longitude"] is None:
        if metadata["city"]:
            geo = geocode_city(metadata["city"])
            if geo:
                metadata["latitude"] = geo.get("latitude")
                metadata["longitude"] = geo.get("longitude")
                metadata["city"] = metadata["city"] or geo.get("city")
                metadata["state"] = metadata["state"] or geo.get("state")
                metadata["country"] = metadata["country"] or geo.get("country")
        return metadata

    if metadata["city"] and metadata["state"] and metadata["country"]:
        return metadata

    lookup_started = time.perf_counter()
    try:
        address = _nominatim_address(round(float(metadata["latitude"]), 4), round(float(metadata["longitude"]), 4))
        metadata.update(
            {
                "city": metadata["city"] or address.get("city") or "",
                "state": metadata["state"] or address.get("state"),
                "country": metadata["country"] or address.get("country"),
            }
        )
        logger.debug("Nominatim reverse geocode: gps=%s,%s duration_s=%.4f cached_entries=%s",
                     metadata["latitude"], metadata["longitude"], time.perf_counter() - lookup_started, _nominatim_address.cache_info().currsize)
    except Exception as exc:
        logger.warning("Nominatim reverse geocoding failed: timeout_s=%s error=%s",
                       NOMINATIM_TIMEOUT_SECONDS, exc)

    return metadata


def _same_state(hospital_state: str, user_state: str) -> bool:
    normalize = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())
    hospital_value = normalize(hospital_state)
    user_value = normalize(user_state)
    return bool(hospital_value and user_value and (hospital_value == user_value or hospital_value in user_value or user_value in hospital_value))


def find_hospitals(city: str = "", speciality: str = "Oncology", latitude: float | None = None, longitude: float | None = None, limit: int = 5, state: str | None = None, use_fallback: bool = False) -> list[dict]:
    search_started = time.perf_counter()
    requested_speciality = _normalize_speciality(speciality)
    if (latitude is None or longitude is None) and city and use_fallback:
        geo = geocode_city(city)
        if geo and geo.get("latitude") is not None and geo.get("longitude") is not None:
            latitude = geo["latitude"]
            longitude = geo["longitude"]
            if not state:
                state = geo.get("state")

    if latitude is None or longitude is None:
        logger.warning("Hospital search skipped: browser GPS coordinates are missing; detected_location=%s", city or "unknown")
        return []

    latitude, longitude = float(latitude), float(longitude)
    status_key = (round(latitude, 4), round(longitude, 4))
    provisional_hospitals: list[dict] = []
    _set_search_status(status_key, {"search_radius_km": 0, "warning": None, "provisional_hospitals": []})
    detected_location = f"{latitude:.5f},{longitude:.5f} ({city or 'GPS location'})"
    logger.debug("Detected Location: %s", detected_location)
    logger.info("Hospital search started for city=%s", city or "unspecified")
    results_by_id: dict[str, dict] = {}
    final_radius = SEARCH_RADII_KM[-1]
    source_failures: list[str] = []
    logger.info("Hospital search mode=OpenStreetMap Overpass; no paid place-search API is required")

    for radius_km in SEARCH_RADII_KM:
        final_radius = radius_km
        _set_search_status(status_key, {
            "search_radius_km": radius_km,
            "warning": None,
            "hospital_search_status": "searching",
            "provisional_hospitals": provisional_hospitals,
        })
        logger.debug("Hospital search GPS coordinates: %s; Search radius: %s km", detected_location, radius_km)
        logger.info("Hospital search radius: %s km", radius_km)
        radius_sources = ["OpenStreetMap Overpass"]
        try:
            records = list(_fetch_overpass_hospitals_cached(latitude, longitude, radius_km, requested_speciality))
            logger.info("Hospital search radius=%s km source=OpenStreetMap Overpass raw hospitals found=%s", radius_km, len(records))
        except Exception as exc:
            logger.warning("OpenStreetMap Overpass search failed at %s km: %s", radius_km, exc)
            source_failures.append("OpenStreetMap Overpass")
            break

        current_results: dict[str, dict] = {}
        for item in records:
            if float(item.get("distance_km", 0) or 0) > radius_km:
                logger.debug("Hospital rejected: source=OpenStreetMap Overpass name=%s reason=outside radius distance_km=%s radius_km=%s", item.get("name"), item.get("distance_km"), radius_km)
                continue
            key = _hospital_key(item)
            item["search_radius_km"] = radius_km
            current_results[key] = item

        specialist_count = sum(_is_specialist_hospital(item) for item in current_results.values())
        diagnostic_key = ("overpass", round(latitude, 4), round(longitude, 4), radius_km)
        diagnostic = dict(_OVERPASS_DIAGNOSTICS.get(diagnostic_key) or {})
        raw_hospital_count = int(diagnostic.get("raw_hospitals", len(records)))
        filtered_hospital_count = max(0, raw_hospital_count - len(current_results))
        logger.info(
            "Hospital search diagnostics: radius=%s km source=%s url=%s status_code=%s raw_hospitals=%s hospitals_remaining_after_filtering=%s filtered=%s query_type=%s",
            radius_km,
            " + ".join(radius_sources) if radius_sources else "No live source returned results",
            diagnostic.get("request_url", "https://overpass-api.de/api/interpreter"),
            diagnostic.get("response_status_code", "not available"),
            raw_hospital_count,
            len(current_results),
            filtered_hospital_count,
            diagnostic.get("query_type", "cache-or-request-failed"),
        )
        for item in current_results.values():
            logger.debug("Hospital candidate: name=%s specialties=%s specialist_match=%s distance_km=%s source=%s",
                         item.get("name"), item.get("specialities") or item.get("speciality") or "missing",
                         _is_specialist_hospital(item), item.get("distance_km"), item.get("source"))
        for key, item in current_results.items():
            existing = results_by_id.get(key)
            if existing is None or _specialty_priority(item.get("specialities", [])) > _specialty_priority(existing.get("specialities", [])):
                results_by_id[key] = item
        total_specialists = sum(_is_specialist_hospital(item) for item in results_by_id.values())
        partial_pool = list(results_by_id.values())
        partial_local = [item for item in partial_pool if _same_state(str(item.get("state") or item.get("address", "")), state or "")]
        provisional_hospitals = rank_hospitals(partial_local or partial_pool, requested_speciality)[:min(5, limit)]
        has_pancreatic_centre = any(
            "pancreatic" in (str(item.get("name", "")) + " " + str(item.get("speciality", ""))).lower()
            or any("pancreatic" in str(value).lower() for value in item.get("specialities", []))
            for item in provisional_hospitals
        )
        partial_warning = None if has_pancreatic_centre else "No dedicated pancreatic tumour centres found nearby.\nShowing nearest oncology and tertiary-care hospitals."
        _set_search_status(status_key, {
            "search_radius_km": radius_km,
            "warning": partial_warning,
            "hospital_search_status": "searching",
            "provisional_hospitals": provisional_hospitals,
            "number_of_hospitals_found": len(results_by_id),
            "number_returned": len(provisional_hospitals),
            "data_source": "OpenStreetMap Overpass",
            "hospital_search_time_s": round(time.perf_counter() - search_started, 4),
        })
        required_count = min(5, limit)
        if total_specialists >= required_count or (total_specialists > 0 and len(results_by_id) >= required_count):
            break
        final_radius = radius_km

    all_hospitals = list(results_by_id.values())
    local_hospitals = [item for item in all_hospitals if _same_state(str(item.get("state") or item.get("address", "")), state or "")]
    hospitals = local_hospitals or all_hospitals

    ranked = rank_hospitals(hospitals, requested_speciality)[:min(5, limit)]
    warning = None
    has_pancreatic_centre = any(
        "pancreatic" in (str(item.get("name", "")) + " " + str(item.get("speciality", ""))).lower()
        or any("pancreatic" in str(value).lower() for value in item.get("specialities", []))
        for item in ranked
    )
    if ranked and not has_pancreatic_centre:
        warning = "No dedicated pancreatic tumour centres found nearby.\nShowing nearest oncology and tertiary-care hospitals."
    elif not ranked:
        if use_fallback:
            fallback_records = get_curated_fallback_hospitals(latitude, longitude, requested_speciality, state=state, limit=limit)
            if fallback_records:
                ranked = fallback_records
                source_failures.clear()
                has_pancreatic_centre = any(
                    "pancreatic" in (str(item.get("name", "")) + " " + str(item.get("speciality", ""))).lower()
                    or any("pancreatic" in str(value).lower() for value in item.get("specialities", []))
                    for item in ranked
                )
                warning = None if has_pancreatic_centre else "No dedicated pancreatic tumour centres found nearby.\nShowing nearest oncology and tertiary-care hospitals."
        if not ranked:
            warning = "Hospital recommendations are temporarily unavailable.\nDiagnostic analysis remains unaffected." if source_failures else "No hospitals were found within 500 km of the detected GPS location."
    search_duration = round(time.perf_counter() - search_started, 4)
    final_diagnostic_key = ("overpass", round(latitude, 4), round(longitude, 4), final_radius)
    final_diagnostic = dict(_OVERPASS_DIAGNOSTICS.get(final_diagnostic_key) or {})
    final_raw_count = int(final_diagnostic.get("raw_hospitals", len(results_by_id)))
    used_fallback_registry = any(item.get("source") == "PancreaAI Specialist Registry" for item in ranked)
    data_source_label = "PancreaAI Curated Specialist Registry" if used_fallback_registry else "OpenStreetMap Overpass"
    _set_search_status(status_key, {
        "search_radius_km": final_radius,
        "warning": warning,
        "hospital_search_status": "completed" if ranked else "unavailable",
        "hospital_search_time_s": search_duration,
        "number_of_hospitals_found": len(ranked) if used_fallback_registry else len(results_by_id),
        "number_filtered": 0 if used_fallback_registry else max(0, final_raw_count - len(results_by_id)),
        "number_returned": len(ranked),
        "data_source": data_source_label,
        "request_url": final_diagnostic.get("request_url", "https://overpass-api.de/api/interpreter"),
        "overpass_query": final_diagnostic.get("query"),
        "response_status_code": final_diagnostic.get("response_status_code"),
        "source_failures": sorted(set(source_failures)),
        "provisional_hospitals": ranked,
    })
    for rank, hospital in enumerate(ranked, start=1):
        hospital["search_warning"] = warning
        hospital["search_radius_km"] = max(final_radius, int(hospital.get("search_radius_km", final_radius)))
        logger.info("Final hospital displayed: rank=%s name=%s tier=%s match_score=%s services=%s recommendation_score=%s reason=%s distance_km=%s",
                    rank,
                    hospital.get("name"), hospital.get("hospital_tier"), hospital.get("hospital_match_score"),
                    hospital.get("hospital_match_components"), hospital.get("recommendation_score"),
                    hospital.get("selection_reason"), hospital.get("distance_km"))
    used_sources = ", ".join(sorted({str(item.get("source", "unknown")) for item in ranked})) or "OpenStreetMap Overpass"
    logger.info("Hospital search complete: city=%s radius_km=%s search_s=%.4f hospitals_found=%s hospitals_filtered=%s hospitals_returned=%s source=%s",
                city or "unspecified", final_radius, search_duration, len(results_by_id),
                max(0, final_raw_count - len(results_by_id)), len(ranked), used_sources)
    return ranked

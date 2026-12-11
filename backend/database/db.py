"""
Database Layer — PostgreSQL via Supabase.
Provides: insert_scan(), get_all_scans(), get_scan_by_id(), test_connection()
All credentials are loaded from environment variables.
"""

import os
import copy
import json
import logging
import threading
from functools import lru_cache
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)
_POSTGRES_POOL = None
_POSTGRES_POOL_LOCK = threading.Lock()


class _PooledConnection:
    def __init__(self, connection, pool):
        self._connection = connection
        self._pool = pool

    def __getattr__(self, name):
        return getattr(self._connection, name)

    def close(self):
        if self._connection is not None:
            try:
                self._connection.rollback()
            except Exception:
                pass
            self._pool.putconn(self._connection)
            self._connection = None

# Load backend .env file if present (never overriding real environment variables)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

# ── Credentials ───────────────────────────────────────────────────────────────
# Read strictly from environment variables; empty values trigger safe in-memory fallback.

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "").strip()
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()


# ── Client Factory ────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_supabase():
    """Return a Supabase client or None if credentials are missing."""
    if not SUPABASE_URL or not SUPABASE_KEY:
        logger.warning("Supabase credentials not set.")
        return None
    try:
        from supabase import create_client
        from supabase.lib.client_options import ClientOptions
        timeout_seconds = float(os.getenv("SUPABASE_TIMEOUT_SECONDS", "2"))
        options = ClientOptions(postgrest_client_timeout=timeout_seconds)
        client = create_client(SUPABASE_URL, SUPABASE_KEY, options=options)
        logger.info("Supabase client created successfully.")
        return client
    except Exception as exc:
        logger.warning(f"Supabase client error: {exc}")
        return None


def _get_psycopg2_conn():
    """Return a psycopg2 connection or None."""
    global _POSTGRES_POOL
    if not DATABASE_URL:
        logger.warning("DATABASE_URL not set.")
        return None
    try:
        from psycopg2.pool import ThreadedConnectionPool
        with _POSTGRES_POOL_LOCK:
            if _POSTGRES_POOL is None:
                pool_size = max(1, int(os.getenv("DATABASE_POOL_SIZE", "8")))
                connect_timeout = max(1, int(os.getenv("DATABASE_CONNECT_TIMEOUT_SECONDS", "2")))
                _POSTGRES_POOL = ThreadedConnectionPool(1, pool_size, DATABASE_URL, connect_timeout=connect_timeout)
        conn = _POSTGRES_POOL.getconn()
        logger.info("PostgreSQL connected via psycopg2.")
        return _PooledConnection(conn, _POSTGRES_POOL)
    except Exception as exc:
        logger.warning(f"psycopg2 connection error: {exc}")
        return None


# ── Connection Test ───────────────────────────────────────────────────────────

def test_connection() -> Dict:
    """
    Test both Supabase and PostgreSQL connections.
    Call this to verify your DB credentials are working.

    Returns a dict with the connection status of each method.

    Usage:
        from pancreatic_tumor_detection.database.db import test_connection
        result = test_connection()
        print(result["message"])
    """
    results = {
        "supabase":   False,
        "postgresql": False,
        "fallback":   True,
        "message":    ""
    }

    # ── Test Supabase ─────────────────────────────────────────────────────
    sb = _get_supabase()
    if sb:
        try:
            sb.table("scans").select("id").limit(1).execute()
            results["supabase"] = True
            results["message"] += "✅ Supabase connected successfully. "
        except Exception as exc:
            results["message"] += f"❌ Supabase query failed: {exc}. "
    else:
        results["message"] += "❌ Supabase client could not be created. "

    # ── Test PostgreSQL ───────────────────────────────────────────────────
    conn = _get_psycopg2_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            conn.close()
            results["postgresql"] = True
            results["message"] += "✅ PostgreSQL connected successfully. "
        except Exception as exc:
            results["message"] += f"❌ PostgreSQL query failed: {exc}. "
    else:
        results["message"] += "❌ PostgreSQL not connected. "

    if not results["supabase"] and not results["postgresql"]:
        results["message"] += "⚠️  Using in-memory fallback — data will be lost on restart."

    return results


_JSON_LIST_FIELDS = ("precautions", "recommended_hospitals", "rag_sources", "follow_up_guidance")
_JSON_DICT_FIELDS = ("clinical_guidance", "risk_assessment", "explainability", "confidence_interpretation")


def _decode_json_field(value, expected_type):
    """Decode JSONB/text values (including double-encoded JSON strings) into list or dict."""
    default = [] if expected_type is list else {}
    if value is None:
        return default
    current = value
    for _ in range(3):
        if isinstance(current, expected_type):
            return copy.deepcopy(current)
        if isinstance(current, str):
            stripped = current.strip()
            if not stripped:
                return default
            try:
                current = json.loads(stripped)
            except (ValueError, TypeError):
                return default
        else:
            break
    return copy.deepcopy(current) if isinstance(current, expected_type) else default


def _sanitize_stored_coordinate(value: Optional[float]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    store_precise = os.getenv("STORE_PRECISE_LOCATION", "false").strip().lower() in ("1", "true", "yes")
    return numeric if store_precise else round(numeric, 2)


def _sanitize_stored_image_path(image_path: Optional[str]) -> str:
    raw = str(image_path or "").strip()
    if not raw:
        return ""
    if os.path.isabs(raw) or (len(raw) >= 2 and raw[1] == ":"):
        return Path(raw).name
    return raw.replace("\\", "/")


def _normalize_scan_record(record: Dict) -> Dict:
    """Ensure all JSON fields are native Python list/dict and follow_up_guidance is populated."""
    normalized = dict(record)
    for field in _JSON_LIST_FIELDS:
        normalized[field] = _decode_json_field(normalized.get(field), list)
    for field in _JSON_DICT_FIELDS:
        normalized[field] = _decode_json_field(normalized.get(field), dict)

    if not normalized["follow_up_guidance"]:
        cg = normalized.get("clinical_guidance") or {}
        recs = cg.get("follow_up_recommendations")
        if isinstance(recs, list) and recs:
            normalized["follow_up_guidance"] = copy.deepcopy(recs)

    return normalized


# ── In-Memory Fallback ────────────────────────────────────────────────────────
# Used automatically when database is unreachable.
_MEMORY_STORE: List[Dict] = []
_ID_COUNTER = 1


def _memory_insert(record: Dict) -> Dict:
    global _ID_COUNTER
    stored = _normalize_scan_record(record)
    stored["id"] = _ID_COUNTER
    _ID_COUNTER += 1
    _MEMORY_STORE.append(copy.deepcopy(stored))
    return copy.deepcopy(stored)


def _memory_all() -> List[Dict]:
    return [_normalize_scan_record(r) for r in reversed(_MEMORY_STORE)]


def _memory_by_id(scan_id: int) -> Optional[Dict]:
    for r in _MEMORY_STORE:
        if r["id"] == scan_id:
            return _normalize_scan_record(r)
    return None


# ── Public API ────────────────────────────────────────────────────────────────

def insert_scan(filename: str,
                prediction: str,
                confidence: float,
                tumour_pixels: int,
                image_path: str,
                risk_level: Optional[str] = None,
                ai_summary: Optional[str] = None,
                precautions: Optional[list] = None,
                recommended_hospitals: Optional[list] = None,
                clinical_guidance: Optional[dict] = None,
                risk_assessment: Optional[dict] = None,
                explainability: Optional[dict] = None,
                rag_sources: Optional[list] = None,
                confidence_interpretation: Optional[dict] = None,
                follow_up_guidance: Optional[list] = None,
                latitude: Optional[float] = None,
                longitude: Optional[float] = None,
                city: Optional[str] = None,
                state: Optional[str] = None,
                country: Optional[str] = None) -> Dict:
    """
    Insert a scan result record.
    Priority: Supabase → psycopg2 → in-memory fallback.
    Returns the inserted record dict with 'id'.
    """
    record = _normalize_scan_record({
        "filename":      filename,
        "upload_date":   datetime.utcnow().isoformat(),
        "prediction":    prediction,
        "confidence":    round(float(confidence), 4),
        "tumour_pixels": int(tumour_pixels),
        "image_path":    _sanitize_stored_image_path(image_path),
        "risk_level": risk_level,
        "ai_summary": ai_summary,
        "precautions": precautions,
        "recommended_hospitals": recommended_hospitals,
        "clinical_guidance": clinical_guidance,
        "risk_assessment": risk_assessment,
        "explainability": explainability,
        "rag_sources": rag_sources,
        "confidence_interpretation": confidence_interpretation,
        "follow_up_guidance": follow_up_guidance,
        "latitude": _sanitize_stored_coordinate(latitude),
        "longitude": _sanitize_stored_coordinate(longitude),
        "city": city,
        "state": state,
        "country": country,
    })

    # 1. Try Supabase
    sb = _get_supabase()
    if sb:
        try:
            resp = sb.table("scans").insert(record).execute()
            if resp.data:
                logger.info(f"Inserted via Supabase: ID={resp.data[0].get('id')}")
                return _normalize_scan_record(resp.data[0])
        except Exception as exc:
            logger.warning(f"Supabase insert failed: {exc}")

    # 2. Try direct PostgreSQL
    conn = _get_psycopg2_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO scans (filename, upload_date, prediction,
                                       confidence, tumour_pixels, image_path,
                                       risk_level, ai_summary, precautions,
                                       recommended_hospitals, clinical_guidance,
                                       risk_assessment, explainability,
                                       rag_sources, confidence_interpretation,
                                       follow_up_guidance, latitude, longitude,
                                       city, state, country)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb,
                            %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb,
                            %s::jsonb, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (record["filename"], record["upload_date"],
                     record["prediction"], record["confidence"],
                     record["tumour_pixels"], record["image_path"],
                     record["risk_level"], record["ai_summary"],
                     json.dumps(record["precautions"]),
                     json.dumps(record["recommended_hospitals"]),
                     json.dumps(record["clinical_guidance"]),
                     json.dumps(record["risk_assessment"]),
                     json.dumps(record["explainability"]),
                     json.dumps(record["rag_sources"]),
                     json.dumps(record["confidence_interpretation"]),
                     json.dumps(record["follow_up_guidance"]),
                     record.get("latitude"),
                     record.get("longitude"),
                     record.get("city"),
                     record.get("state"),
                     record.get("country"))
                )
                scan_id = cur.fetchone()[0]
                conn.commit()
                record["id"] = scan_id
                logger.info(f"Inserted via psycopg2: ID={scan_id}")
                return _normalize_scan_record(record)
        except Exception as exc:
            logger.warning(f"psycopg2 insert failed: {exc}")
        finally:
            conn.close()

    # 3. In-memory fallback
    logger.warning("Falling back to in-memory store for insert_scan.")
    return _memory_insert(record)


def get_all_scans() -> List[Dict]:
    """Retrieve all scan records, newest first."""

    # 1. Try Supabase
    sb = _get_supabase()
    if sb:
        try:
            resp = sb.table("scans").select("*").order("upload_date", desc=True).execute()
            return [_normalize_scan_record(r) for r in (resp.data or [])]
        except Exception as exc:
            logger.warning(f"Supabase select failed: {exc}")

    # 2. Try PostgreSQL
    conn = _get_psycopg2_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM scans ORDER BY upload_date DESC")
                cols = [desc[0] for desc in cur.description]
                return [_normalize_scan_record(dict(zip(cols, row))) for row in cur.fetchall()]
        except Exception as exc:
            logger.warning(f"psycopg2 select failed: {exc}")
        finally:
            conn.close()

    # 3. In-memory fallback
    return _memory_all()


def get_scan_by_id(scan_id: int) -> Optional[Dict]:
    """Retrieve a single scan record by ID."""

    # 1. Try Supabase
    sb = _get_supabase()
    if sb:
        try:
            resp = sb.table("scans").select("*").eq("id", scan_id).single().execute()
            return _normalize_scan_record(resp.data) if resp.data else None
        except Exception as exc:
            logger.warning(f"Supabase get_by_id failed: {exc}")

    # 2. Try PostgreSQL
    conn = _get_psycopg2_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM scans WHERE id = %s", (scan_id,))
                row = cur.fetchone()
                if row:
                    cols = [desc[0] for desc in cur.description]
                    return _normalize_scan_record(dict(zip(cols, row)))
        except Exception as exc:
            logger.warning(f"psycopg2 get_by_id failed: {exc}")
        finally:
            conn.close()

    # 3. In-memory fallback
    return _memory_by_id(scan_id)


def create_table_if_not_exists():
    """
    Create the scans table in PostgreSQL if it doesn't exist.
    Run once on first setup, or use Supabase SQL Editor directly.
    """
    ddl = """
    CREATE TABLE IF NOT EXISTS scans (
        id            SERIAL PRIMARY KEY,
        filename      VARCHAR(255),
        upload_date   TIMESTAMP DEFAULT NOW(),
        prediction    VARCHAR(50),
        confidence    FLOAT,
        tumour_pixels INTEGER,
        image_path    VARCHAR(500),
        risk_level    VARCHAR(50),
        ai_summary    TEXT,
        precautions   JSONB,
        recommended_hospitals JSONB,
        clinical_guidance JSONB,
        risk_assessment JSONB,
        explainability JSONB,
        rag_sources JSONB,
        confidence_interpretation JSONB,
        follow_up_guidance JSONB,
        latitude      DOUBLE PRECISION,
        longitude     DOUBLE PRECISION,
        city          VARCHAR(255),
        state         VARCHAR(255),
        country       VARCHAR(255)
    );
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS risk_level VARCHAR(50);
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS ai_summary TEXT;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS precautions JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS recommended_hospitals JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS clinical_guidance JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS risk_assessment JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS explainability JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS rag_sources JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS confidence_interpretation JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS follow_up_guidance JSONB;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS latitude DOUBLE PRECISION;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS longitude DOUBLE PRECISION;
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS city VARCHAR(255);
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS state VARCHAR(255);
    ALTER TABLE scans ADD COLUMN IF NOT EXISTS country VARCHAR(255);
    """
    conn = _get_psycopg2_conn()
    if conn:
        try:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()
            logger.info("✅ Scans table verified/created.")
        except Exception as exc:
            logger.warning(f"Table creation error: {exc}")
        finally:
            conn.close()
    else:
        logger.warning("Cannot create table — no DB connection. "
                       "Create it manually in Supabase SQL Editor.")


def get_dashboard_stats() -> Dict:
    """Aggregate statistics for the Doctor Dashboard."""
    scans = get_all_scans()
    total = len(scans)

    def is_positive(scan):
        prediction = (scan.get("prediction") or "").lower()
        return "tumour present" in prediction or "positive" in prediction

    tumour_count = sum(1 for s in scans if is_positive(s))
    negative_count = total - tumour_count
    detection_rate = (tumour_count / total * 100) if total else 0.0

    avg_confidence = (
        sum(float(s.get("confidence", 0)) for s in scans) / total
    ) if total else 0.0

    avg_area = (
        sum(float(s.get("area_mm2", 0) or 0) for s in scans) / total
    ) if total else 0.0

    avg_coverage = (
        sum(float(s.get("coverage_pct", 0) or 0) for s in scans) / total
    ) if total else 0.0

    risk_breakdown = {"Low": 0, "Medium": 0, "High": 0, "Critical": 0, "Unclassified": 0}
    for scan in scans:
        risk_label = (scan.get("risk_level") or "Unclassified").strip()
        if risk_label not in risk_breakdown:
            risk_breakdown["Unclassified"] += 1
        else:
            risk_breakdown[risk_label] += 1

    confidence_bands = {"Below 50%": 0, "50-75%": 0, "Above 75%": 0}
    for scan in scans:
        confidence_pct = float(scan.get("confidence", 0) or 0) * 100
        if confidence_pct < 50:
            confidence_bands["Below 50%"] += 1
        elif confidence_pct <= 75:
            confidence_bands["50-75%"] += 1
        else:
            confidence_bands["Above 75%"] += 1

    high_risk_count = risk_breakdown.get("High", 0) + risk_breakdown.get("Critical", 0)

    today = datetime.utcnow().date()
    day_labels = [(today - timedelta(days=offset)).isoformat() for offset in range(6, -1, -1)]
    scans_by_day = []
    for day in day_labels:
        scans_by_day.append({"label": day, "count": 0})

    count_by_day = Counter()
    for scan in scans:
        upload_date = scan.get("upload_date")
        if not upload_date:
            continue
        try:
            parsed_date = datetime.fromisoformat(upload_date).date().isoformat()
        except Exception:
            continue
        if parsed_date in day_labels:
            count_by_day[parsed_date] += 1

    for entry in scans_by_day:
        entry["count"] = count_by_day.get(entry["label"], 0)

    return {
        "total_scans": total,
        "tumour_count": tumour_count,
        "negative_count": negative_count,
        "detection_rate": round(detection_rate, 1),
        "avg_confidence": round(avg_confidence * 100, 1),
        "avg_area_mm2": round(avg_area, 1),
        "avg_coverage_pct": round(avg_coverage, 1),
        "high_risk_count": high_risk_count,
        "risk_breakdown": risk_breakdown,
        "confidence_bands": confidence_bands,
        "scans_by_day": scans_by_day,
        "recent_scans": scans[:8],
    }
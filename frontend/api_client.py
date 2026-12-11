"""Single HTTP client module for all frontend -> backend communication."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping

import requests

logger = logging.getLogger(__name__)


class BackendAPIError(Exception):
    """Raised when the backend service is unreachable or returns an error response."""

    def __init__(self, message: str, status_code: int = 502, payload: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.payload = payload or {}


@dataclass(frozen=True)
class BinaryDownload:
    content: bytes
    content_type: str
    content_disposition: str | None = None
    filename: str | None = None


class BackendAPIClient:
    """HTTP client wrapper configured strictly from API_BASE_URL."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        session: requests.Session | None = None,
    ):
        raw_url = (
            base_url
            or os.getenv("API_BASE_URL")
            or os.getenv("BACKEND_URL")
            or "http://127.0.0.1:5000"
        ).strip()
        if not raw_url:
            raise ValueError("API_BASE_URL must not be empty.")
        self.base_url = raw_url.rstrip("/")
        self.timeout_seconds = float(
            timeout_seconds if timeout_seconds is not None else os.getenv("API_TIMEOUT_SECONDS", "120")
        )
        self.short_timeout_seconds = min(15.0, self.timeout_seconds)
        self._session = session or requests.Session()

    def _url(self, path: str) -> str:
        clean_path = path if path.startswith("/") else f"/{path}"
        return f"{self.base_url}{clean_path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> requests.Response:
        url = self._url(path)
        effective_timeout = timeout if timeout is not None else self.timeout_seconds
        try:
            response = self._session.request(method, url, timeout=effective_timeout, **kwargs)
        except requests.Timeout as exc:
            logger.warning("Backend request timed out (%s %s): %s", method, url, exc)
            raise BackendAPIError(
                "The analysis backend took too long to respond. Please try again shortly.",
                status_code=504,
            ) from exc
        except requests.RequestException as exc:
            logger.warning("Backend unreachable (%s %s): %s", method, url, exc)
            raise BackendAPIError(
                f"Backend service is currently unavailable ({self.base_url}). Please ensure the backend server is running.",
                status_code=503,
            ) from exc

        if response.status_code >= 400:
            error_payload: dict[str, Any] = {}
            message = f"Backend returned HTTP {response.status_code}."
            try:
                parsed = response.json()
                if isinstance(parsed, dict):
                    error_payload = parsed
                    message = parsed.get("error") or parsed.get("message") or message
            except ValueError:
                pass
            raise BackendAPIError(message, status_code=response.status_code, payload=error_payload)

        return response

    def _json(self, method: str, path: str, *, timeout: float | None = None, **kwargs: Any) -> dict[str, Any]:
        response = self._request(method, path, timeout=timeout, **kwargs)
        try:
            data = response.json()
        except ValueError as exc:
            raise BackendAPIError("Backend returned an invalid JSON response.", status_code=502) from exc
        if not isinstance(data, dict):
            raise BackendAPIError("Unexpected backend response format.", status_code=502)
        return data

    def health(self) -> dict[str, Any]:
        return self._json("GET", "/health", timeout=self.short_timeout_seconds)

    def predict(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None = None,
        form_data: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        files = {
            "file": (filename, file_bytes, content_type or "application/octet-stream"),
        }
        return self._json(
            "POST",
            "/api/predict",
            files=files,
            data=dict(form_data or {}),
            timeout=self.timeout_seconds,
        )

    def start_analysis(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        content_type: str | None = None,
        form_data: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        files = {
            "file": (filename, file_bytes, content_type or "application/octet-stream"),
        }
        return self._json(
            "POST",
            "/api/analysis",
            files=files,
            data=dict(form_data or {}),
            timeout=self.timeout_seconds,
        )

    def get_analysis_status(self, job_id: str) -> dict[str, Any]:
        return self._json("GET", f"/api/analysis/{job_id}", timeout=self.short_timeout_seconds)

    def get_hospitals(self, payload: Mapping[str, Any], method: str = "POST") -> dict[str, Any]:
        if method.upper() == "GET":
            return self._json("GET", "/api/hospitals", params=dict(payload), timeout=30.0)
        return self._json("POST", "/api/hospitals", json=dict(payload), timeout=30.0)

    def lookup_location(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._json("POST", "/api/location", json=dict(payload), timeout=self.short_timeout_seconds)

    def get_history(self) -> dict[str, Any]:
        return self._json("GET", "/api/history", timeout=self.short_timeout_seconds)

    def get_scan(self, scan_id: int) -> dict[str, Any]:
        return self._json("GET", f"/api/scan/{scan_id}", timeout=self.short_timeout_seconds)

    def get_stats(self) -> dict[str, Any]:
        return self._json("GET", "/api/stats", timeout=self.short_timeout_seconds)

    def download_pdf(self, path: str, default_filename: str) -> BinaryDownload:
        response = self._request("GET", path, timeout=60.0)
        return BinaryDownload(
            content=response.content,
            content_type=response.headers.get("Content-Type", "application/pdf"),
            content_disposition=response.headers.get("Content-Disposition"),
            filename=default_filename,
        )

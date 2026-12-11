"""Deprecated legacy ingest entrypoint — forwards cleanly to web-source ingestion."""

import json
from .ingest_web import ingest

if __name__ == "__main__":
    print(json.dumps(ingest(), indent=2))

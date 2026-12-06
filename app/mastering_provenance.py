"""
Mastering Provenance Registry Client for lyrics-sync.

Queries the FreeMusiers Simple Mastering service (`POST /api/provenance/match`)
using both exact SHA-256 and raw Chromaprint (`fpcalc -raw`) acoustic fingerprints.
Works identically for a local mastering container (e.g. http://fm-master-worker:5000)
and a remote mastering server over HTTPS.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

from app.audio_fingerprint import compute_file_sha256, generate_raw_audio_fingerprint

logger = logging.getLogger(__name__)


def _get_registry_config() -> tuple[str, str, float]:
    url = os.getenv("MASTERING_PROVENANCE_URL", "").strip().rstrip("/")
    api_key = os.getenv("MASTERING_PROVENANCE_API_KEY", "").strip()
    try:
        timeout = float(os.getenv("MASTERING_PROVENANCE_TIMEOUT", "4.0"))
    except ValueError:
        timeout = 4.0
    return url, api_key, timeout


def lookup_mastered_provenance(
    audio_path: str,
    duration_sec: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Checks whether `audio_path` matches an AI-approved mastered track in the
    mastering service's SQLite provenance registry.

    Returns the match payload dict (`matched=True`, `match_type`, `similarity`, `record`)
    on a hit, or `None` if not configured, not matched, or unreachable.
    """
    base_url, api_key, timeout = _get_registry_config()
    if not base_url:
        return None

    sha256 = compute_file_sha256(audio_path)
    raw_info = generate_raw_audio_fingerprint(audio_path)
    raw_fp = raw_info.get("raw_fingerprint")
    dur = duration_sec if duration_sec is not None else raw_info.get("duration_sec")

    if not sha256 and not raw_fp:
        return None

    endpoint = f"{base_url}/api/provenance/match"
    body = json.dumps(
        {
            "sha256": sha256,
            "raw_fingerprint": raw_fp,
            "duration_sec": dur,
            "require_ai_approved": True,
        }
    ).encode("utf-8")

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if data.get("matched") and data.get("record"):
            return data
        return None
    except urllib.error.HTTPError as exc:
        logger.warning("Mastering provenance lookup HTTP %s from %s", exc.code, endpoint)
        return None
    except Exception as exc:
        logger.warning("Mastering provenance lookup failed (%s): %s", endpoint, exc)
        return None

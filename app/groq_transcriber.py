"""
Optional Groq Whisper cloud transcription backend (`whisper-large-v3`).

Designed to be strictly opt-in and fail-open:
- Disabled automatically when GROQ_API_KEY is unset or ENABLE_GROQ_TRANSCRIBE=false.
- Sends the already-isolated, conditioned 16 kHz mono vocal WAV to Groq's
  OpenAI-compatible `/audio/transcriptions` endpoint using `whisper-large-v3`
  (full 32-layer decoder) with `verbose_json` segment metadata.
- Returns `(segments, info)` duck-typed to match `faster-whisper` so all
  downstream confidence filters, Gemini low-confidence rescue, phantom-line
  stripping, and Ollama polishing work identically.
- Fails open cleanly (returns `None`) on HTTP 429, network errors, timeouts,
  or oversized files (> 24 MB), letting the caller fall back to local
  `faster-whisper`.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "whisper-large-v3"
DEFAULT_GROQ_TIMEOUT = 45.0
CONNECT_TIMEOUT_SECONDS = 5.0
# Groq free tier enforces a 25 MB file size cap; leave a 1 MB safety margin.
MAX_GROQ_FILE_BYTES = 24 * 1024 * 1024

# Groq verbose_json often returns full English language names ("english", "german").
_LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "german": "de",
    "spanish": "es",
    "french": "fr",
    "italian": "it",
    "portuguese": "pt",
    "dutch": "nl",
    "polish": "pl",
    "russian": "ru",
    "japanese": "ja",
    "korean": "ko",
    "chinese": "zh",
    "turkish": "tr",
    "swedish": "sv",
    "norwegian": "no",
    "danish": "da",
    "finnish": "fi",
    "arabic": "ar",
    "hindi": "hi",
    "ukrainian": "uk",
    "czech": "cs",
    "greek": "el",
    "romanian": "ro",
    "hungarian": "hu",
}


@dataclass
class GroqSegment:
    """Segment object duck-typed to match faster-whisper's Segment interface."""

    start: float
    end: float
    text: str
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    compression_ratio: Optional[float] = None


@dataclass
class GroqTranscriptionInfo:
    """Metadata object duck-typed to match faster-whisper's TranscriptionInfo."""

    language: Optional[str] = None
    language_probability: Optional[float] = None


def is_groq_transcribe_enabled() -> bool:
    """Return True only when GROQ_API_KEY is configured and not explicitly disabled."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        return False
    flag = os.environ.get("ENABLE_GROQ_TRANSCRIBE", "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _get_groq_config() -> Tuple[str, str, str, float]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    base_url = (
        os.environ.get("GROQ_API_BASE_URL", DEFAULT_GROQ_BASE_URL).strip().rstrip("/")
        or DEFAULT_GROQ_BASE_URL
    )
    model = os.environ.get("GROQ_WHISPER_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    try:
        timeout = float(os.environ.get("GROQ_TIMEOUT_SECONDS", str(DEFAULT_GROQ_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_GROQ_TIMEOUT
    timeout = max(10.0, min(timeout, 120.0))
    return api_key, base_url, model, timeout


def _normalize_language_code(raw_language: Optional[str]) -> Optional[str]:
    if not raw_language:
        return None
    cleaned = raw_language.strip().lower()
    if not cleaned:
        return None
    if cleaned in _LANGUAGE_NAME_TO_CODE:
        return _LANGUAGE_NAME_TO_CODE[cleaned]
    if len(cleaned) == 2 and cleaned.isalpha():
        return cleaned
    return cleaned


def _optional_float(value) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def transcribe_with_groq(
    audio_path: str,
    *,
    language: Optional[str] = None,
    job_id: Optional[str] = None,
) -> Optional[Tuple[List[GroqSegment], GroqTranscriptionInfo]]:
    """
    Transcribe *audio_path* using Groq's hosted Whisper API (`whisper-large-v3`).

    Always fails open: returns `None` if disabled, file missing/too large,
    rate-limited (HTTP 429), timed out, or any transport/schema error occurs.
    """
    if not is_groq_transcribe_enabled():
        return None
    if not audio_path or not os.path.isfile(audio_path):
        return None

    file_size = os.path.getsize(audio_path)
    if file_size <= 0 or file_size > MAX_GROQ_FILE_BYTES:
        logger.warning(
            "[sync] job=%s stage=groq_transcribe_skipped reason=file_size_out_of_bounds bytes=%d",
            job_id or "-",
            file_size,
        )
        return None

    api_key, base_url, model_name, timeout_sec = _get_groq_config()
    endpoint = f"{base_url}/audio/transcriptions"
    filename = Path(audio_path).name

    form_data = {
        "model": model_name,
        "response_format": "verbose_json",
        "temperature": "0.0",
    }
    if language:
        norm_lang = _normalize_language_code(language)
        if norm_lang:
            form_data["language"] = norm_lang

    started = time.monotonic()
    try:
        timeout = httpx.Timeout(timeout=timeout_sec, connect=CONNECT_TIMEOUT_SECONDS)
        headers = {"Authorization": f"Bearer {api_key}"}
        with open(audio_path, "rb") as audio_file:
            files = {"file": (filename, audio_file, "audio/wav")}
            with httpx.Client(timeout=timeout) as client:
                response = client.post(
                    endpoint,
                    headers=headers,
                    data=form_data,
                    files=files,
                )

        if response.status_code == 429:
            elapsed = time.monotonic() - started
            logger.warning(
                "[sync] job=%s stage=groq_transcribe_rate_limited model=%s status=429 elapsed=%.1fs (falling back to local)",
                job_id or "-",
                model_name,
                elapsed,
            )
            return None

        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected non-dict JSON response from Groq")

        raw_segments = payload.get("segments")
        segments: List[GroqSegment] = []
        if isinstance(raw_segments, list) and raw_segments:
            for seg in raw_segments:
                if not isinstance(seg, dict):
                    continue
                text = str(seg.get("text") or "").strip()
                if not text:
                    continue
                segments.append(
                    GroqSegment(
                        start=float(seg.get("start") or 0.0),
                        end=float(seg.get("end") or 0.0),
                        text=text,
                        avg_logprob=_optional_float(seg.get("avg_logprob")),
                        no_speech_prob=_optional_float(seg.get("no_speech_prob")),
                        compression_ratio=_optional_float(seg.get("compression_ratio")),
                    )
                )
        else:
            fallback_text = str(payload.get("text") or "").strip()
            if fallback_text:
                duration = _optional_float(payload.get("duration")) or 0.0
                segments.append(GroqSegment(start=0.0, end=duration, text=fallback_text))

        detected_lang = _normalize_language_code(payload.get("language")) or _normalize_language_code(language)
        info = GroqTranscriptionInfo(
            language=detected_lang,
            language_probability=1.0 if detected_lang else None,
        )
        elapsed = time.monotonic() - started
        logger.info(
            "[sync] job=%s stage=groq_transcribe_done model=%s segments=%d language=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            len(segments),
            detected_lang or "unknown",
            elapsed,
        )
        return segments, info
    except Exception as exc:
        elapsed = time.monotonic() - started
        logger.warning(
            "[sync] job=%s stage=groq_transcribe_skipped model=%s error=%s elapsed=%.1fs (falling back to local)",
            job_id or "-",
            model_name,
            exc,
            elapsed,
        )
        return None

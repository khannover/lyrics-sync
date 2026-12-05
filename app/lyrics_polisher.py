"""
Optional LLM post-processor for Whisper-transcribed song lyrics.

Supports two backends (strictly opt-in and fail-open):
1. OpenAI-compatible API (default: Hetzner Inference API at
   `https://inference.hetzner.com/v1`, model `zai-org/GLM-5.3-Flash`) when
   `HETZNER_INFERENCE_TOKEN` or `LYRICS_LLM_API_KEY` is set.
2. Ollama (`/api/chat`) when `OLLAMA_URL` is set (also used as fallback if the
   OpenAI-compatible backend hits a cap/error and `OLLAMA_URL` is configured).

Enforces strict similarity, word-count, and refusal guardrails so the LLM can
only repair ASR mishearings / chorus consistency and can never rewrite,
translate, censor, or truncate the lyrics.
"""

from __future__ import annotations

import logging
import os
import re
import time
from difflib import SequenceMatcher
from typing import Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_MODEL = "gemma4:31b-cloud"
DEFAULT_OLLAMA_TIMEOUT = 30.0
DEFAULT_OPENAI_BASE_URL = "https://inference.hetzner.com/v1"
DEFAULT_OPENAI_MODEL = "zai-org/GLM-5.3-Flash"
DEFAULT_OPENAI_TIMEOUT = 30.0
CONNECT_TIMEOUT_SECONDS = 3.0

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_REFUSAL_RE = re.compile(
    r"^(?:"
    r"i(?:'m| am)?\s+(?:sorry|unable|not able)|"
    r"i\s+can(?:'t|not)\s+(?:assist|help|process|fulfill|provide|comply)|"
    r"as\s+an\s+ai\b|"
    r"sorry,?\s+i\s+can(?:'t|not)"
    r")",
    re.IGNORECASE,
)
_PREAMBLE_LINE_RE = re.compile(
    r"^(?:here\s+(?:is|are)\s+the\s+(?:corrected|cleaned|polished)\s+lyrics|corrected\s+lyrics)\s*:?\s*$",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

_SYSTEM_PROMPT = (
    "You are a precision song-lyrics ASR proofreader. "
    "You receive raw automatic speech recognition (Whisper) output from an isolated singing vocal track.\n"
    "Rules (strictly mandatory):\n"
    "1. Fix ONLY obvious phonetic ASR mishearings, split/merged words, punctuation, and capitalization.\n"
    "2. Make repeated chorus/hook lines consistent when the same phrase was transcribed cleanly elsewhere in the song.\n"
    "3. Keep the EXACT original language(s) — NEVER translate.\n"
    "4. Keep ALL repetitions, ad-libs, slang, and explicit/profane words verbatim — NEVER censor or rewrite stylistically.\n"
    "5. NEVER invent new lines, NEVER delete verses, and NEVER add section labels like [Verse] or [Chorus] that were not present.\n"
    "6. Output ONLY the cleaned lyrics text — no preamble, no explanations, no markdown code fences."
)


def _is_polish_flag_enabled() -> bool:
    flag = os.environ.get("ENABLE_LYRICS_LLM_POLISH", "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _get_openai_compat_config() -> Optional[Tuple[str, str, str, float]]:
    api_key = (
        os.environ.get("LYRICS_LLM_API_KEY", "").strip()
        or os.environ.get("HETZNER_INFERENCE_TOKEN", "").strip()
    )
    if not api_key:
        return None
    base_url = (
        os.environ.get("LYRICS_LLM_BASE_URL", DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        or DEFAULT_OPENAI_BASE_URL
    )
    model = (
        os.environ.get("LYRICS_LLM_MODEL", DEFAULT_OPENAI_MODEL).strip()
        or DEFAULT_OPENAI_MODEL
    )
    try:
        timeout = float(
            os.environ.get("LYRICS_LLM_TIMEOUT_SECONDS", str(DEFAULT_OPENAI_TIMEOUT))
        )
    except ValueError:
        timeout = DEFAULT_OPENAI_TIMEOUT
    timeout = max(5.0, min(timeout, 120.0))
    return api_key, base_url, model, timeout


def is_llm_polish_enabled() -> bool:
    """Return True when an LLM backend (Hetzner/OpenAI-compat or Ollama) is configured and enabled."""
    if not _is_polish_flag_enabled():
        return False
    if _get_openai_compat_config() is not None:
        return True
    return bool(os.environ.get("OLLAMA_URL", "").strip())


def _get_ollama_config() -> Tuple[str, str, float]:
    url = os.environ.get("OLLAMA_URL", "").strip().rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    try:
        timeout = float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", str(DEFAULT_OLLAMA_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_OLLAMA_TIMEOUT
    timeout = max(5.0, min(timeout, 120.0))
    return url, model, timeout


def _clean_llm_output(raw_output: str) -> str:
    text = _THINK_BLOCK_RE.sub("", raw_output or "").strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    lines = text.splitlines()
    if lines and _PREAMBLE_LINE_RE.match(lines[0].strip()):
        text = "\n".join(lines[1:]).strip()
    return text


def _normalize_for_similarity(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").casefold()))


def _validate_polished_lyrics(original: str, candidate: str) -> Tuple[bool, str]:
    """Verify that the LLM output is a safe, faithful cleanup of *original*."""
    if not candidate or not candidate.strip():
        return False, "empty_output"

    first_non_empty = next((ln.strip() for ln in candidate.splitlines() if ln.strip()), "")
    if _REFUSAL_RE.match(first_non_empty):
        return False, "refusal_detected"

    orig_norm = _normalize_for_similarity(original)
    cand_norm = _normalize_for_similarity(candidate)
    orig_words = orig_norm.split()
    cand_words = cand_norm.split()
    if not orig_words or not cand_words:
        return False, "no_words"

    word_ratio = len(cand_words) / float(len(orig_words))
    if word_ratio < 0.75 or word_ratio > 1.25:
        return False, f"word_count_drift({word_ratio:.2f})"

    similarity = SequenceMatcher(None, orig_norm, cand_norm).ratio()
    if similarity < 0.65:
        return False, f"low_similarity({similarity:.2f})"

    return True, f"ok(sim={similarity:.2f},ratio={word_ratio:.2f})"


def _call_openai_compat(
    raw_lyrics: str,
    user_prompt: str,
    *,
    job_id: Optional[str] = None,
) -> Optional[str]:
    cfg = _get_openai_compat_config()
    if cfg is None:
        return None
    api_key, base_url, model_name, timeout_sec = cfg
    endpoint = f"{base_url}/chat/completions"
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "top_p": 0.9,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    started = time.monotonic()
    try:
        timeout = httpx.Timeout(timeout=timeout_sec, connect=CONNECT_TIMEOUT_SECONDS)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices") or []
        first_msg = (choices[0].get("message") or {}) if choices and isinstance(choices[0], dict) else {}
        raw_content = first_msg.get("content") or ""
        candidate = _clean_llm_output(raw_content)
        valid, reason = _validate_polished_lyrics(raw_lyrics, candidate)
        elapsed = time.monotonic() - started

        if not valid:
            logger.warning(
                "[sync] job=%s stage=lyrics_polish_rejected backend=openai_compat model=%s reason=%s elapsed=%.1fs",
                job_id or "-",
                model_name,
                reason,
                elapsed,
            )
            return None

        logger.info(
            "[sync] job=%s stage=lyrics_polish_done backend=openai_compat model=%s status=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            reason,
            elapsed,
        )
        return candidate
    except Exception as exc:
        elapsed = time.monotonic() - started
        logger.warning(
            "[sync] job=%s stage=lyrics_polish_skipped backend=openai_compat model=%s error=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            exc,
            elapsed,
        )
        return None


def polish_transcribed_lyrics(
    raw_lyrics: str,
    *,
    detected_language: Optional[str] = None,
    job_id: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Optionally polish Whisper-transcribed lyrics via Hetzner/OpenAI-compatible API
    or Ollama.

    Always fails open: returns `(raw_lyrics, False)` whenever disabled,
    unreachable, timed out, or rejected by safety guardrails.
    """
    if not raw_lyrics or not raw_lyrics.strip():
        return raw_lyrics, False
    if not is_llm_polish_enabled():
        return raw_lyrics, False
    if len(_WORD_RE.findall(raw_lyrics)) < 4:
        return raw_lyrics, False

    lang_hint = f"Detected language: {detected_language}\n" if detected_language else ""
    user_prompt = f"{lang_hint}Raw Whisper lyrics:\n{raw_lyrics}"

    if _get_openai_compat_config() is not None:
        polished = _call_openai_compat(raw_lyrics, user_prompt, job_id=job_id)
        if polished is not None:
            return polished, True

    base_url, model_name, timeout_sec = _get_ollama_config()
    if not base_url:
        return raw_lyrics, False

    endpoint = f"{base_url}/api/chat"

    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
        },
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }

    started = time.monotonic()
    try:
        timeout = httpx.Timeout(timeout=timeout_sec, connect=CONNECT_TIMEOUT_SECONDS)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, json=payload)
            response.raise_for_status()
            data = response.json()

        raw_content = (data.get("message") or {}).get("content") or ""
        candidate = _clean_llm_output(raw_content)
        valid, reason = _validate_polished_lyrics(raw_lyrics, candidate)
        elapsed = time.monotonic() - started

        if not valid:
            logger.warning(
                "[sync] job=%s stage=lyrics_polish_rejected backend=ollama model=%s reason=%s elapsed=%.1fs",
                job_id or "-",
                model_name,
                reason,
                elapsed,
            )
            return raw_lyrics, False

        logger.info(
            "[sync] job=%s stage=lyrics_polish_done backend=ollama model=%s status=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            reason,
            elapsed,
        )
        return candidate, True
    except Exception as exc:
        elapsed = time.monotonic() - started
        logger.warning(
            "[sync] job=%s stage=lyrics_polish_skipped backend=ollama model=%s error=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            exc,
            elapsed,
        )
        return raw_lyrics, False

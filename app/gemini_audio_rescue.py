"""
Optional surgical Gemini multimodal audio rescue for low-confidence Whisper spans.

Designed to be strictly opt-in and fail-open:
- Disabled automatically when GEMINI_API_KEY is unset or ENABLE_GEMINI_AUDIO_RESCUE=false.
- Targets ONLY vocal spans where Whisper flagged low confidence (`avg_logprob < -1.25`
  or `compression_ratio > 2.4` while `no_speech_prob < 0.70`), instead of silently
  dropping those lines or sending the whole track to an LLM.
- Merges adjacent spans, caps requests per track (default 4) to protect free-tier RPD,
  skips pure-silence slices, and slices +/- 2s context in-memory via `soundfile`.
- Uses `gemini-3.8-flash` via the Gemini REST API (`x-goog-api-key` header, no extra SDK
  dependency) with `thinkingLevel: "low"` and strict refusal/noise guardrails.
- Immediately aborts remaining rescue calls for a track on HTTP 429 (fail-open).
"""

from __future__ import annotations

import base64
import io
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import httpx
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_TIMEOUT = 30.0
DEFAULT_MAX_RESCUES_PER_TRACK = 4
CONNECT_TIMEOUT_SECONDS = 5.0
CONTEXT_MARGIN_SECONDS = 2.0
MAX_CLIP_SECONDS = 25.0
MERGE_GAP_SECONDS = 1.5
MIN_SLICE_P95_RMS = 0.008
MAX_RESCUED_WORDS = 80

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_REFUSAL_RE = re.compile(
    r"^(?:"
    r"i(?:'m| am)?\s+(?:sorry|unable|not able)|"
    r"i\s+can(?:'t|not)\s+(?:assist|help|process|fulfill|provide|comply|transcribe)|"
    r"as\s+an\s+ai\b|"
    r"sorry,?\s+i\s+can(?:'t|not)"
    r")",
    re.IGNORECASE,
)
_EMPTY_SENTINEL_RE = re.compile(
    r"^(?:none|no\s+vocals?|no\s+lyrics?|instrumental|music|silence|unintelligible|\[.*\]|\(.*\)|[♪♫\s.,!?-]+)$",
    re.IGNORECASE,
)
_SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]{1,40}\]\s*$")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


@dataclass
class LowConfidenceSpan:
    """A Whisper segment that failed confidence checks and is eligible for audio rescue."""

    span_id: int
    start: float
    end: float
    draft_text: str = ""
    prev_line: str = ""
    next_line: str = ""
    avg_logprob: Optional[float] = None


def is_gemini_rescue_enabled() -> bool:
    """Return True only when GEMINI_API_KEY is configured and rescue is not disabled."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return False
    flag = os.environ.get("ENABLE_GEMINI_AUDIO_RESCUE", "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _get_gemini_config() -> Tuple[str, str, str, float, int]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    base_url = (
        os.environ.get("GEMINI_API_BASE_URL", DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
        or DEFAULT_GEMINI_BASE_URL
    )
    model = os.environ.get("GEMINI_RESCUE_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    try:
        timeout = float(os.environ.get("GEMINI_TIMEOUT_SECONDS", str(DEFAULT_GEMINI_TIMEOUT)))
    except ValueError:
        timeout = DEFAULT_GEMINI_TIMEOUT
    timeout = max(5.0, min(timeout, 90.0))
    try:
        max_rescues = int(
            os.environ.get("GEMINI_MAX_RESCUES_PER_TRACK", str(DEFAULT_MAX_RESCUES_PER_TRACK))
        )
    except ValueError:
        max_rescues = DEFAULT_MAX_RESCUES_PER_TRACK
    max_rescues = max(1, min(max_rescues, 12))
    return api_key, base_url, model, timeout, max_rescues


def _merge_adjacent_spans(spans: List[LowConfidenceSpan]) -> List[LowConfidenceSpan]:
    """Merge consecutive low-confidence spans separated by <= MERGE_GAP_SECONDS."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    merged: List[LowConfidenceSpan] = [
        LowConfidenceSpan(
            span_id=ordered[0].span_id,
            start=ordered[0].start,
            end=max(ordered[0].end, ordered[0].start),
            draft_text=ordered[0].draft_text,
            prev_line=ordered[0].prev_line,
            next_line=ordered[0].next_line,
            avg_logprob=ordered[0].avg_logprob,
        )
    ]
    for item in ordered[1:]:
        cur = merged[-1]
        if item.start - cur.end <= MERGE_GAP_SECONDS and (item.end - cur.start) <= (
            MAX_CLIP_SECONDS - 2 * CONTEXT_MARGIN_SECONDS
        ):
            cur.end = max(cur.end, item.end)
            if item.draft_text:
                cur.draft_text = f"{cur.draft_text} {item.draft_text}".strip()
            if item.next_line:
                cur.next_line = item.next_line
            if cur.avg_logprob is None or (
                item.avg_logprob is not None and item.avg_logprob < cur.avg_logprob
            ):
                cur.avg_logprob = item.avg_logprob
        else:
            merged.append(
                LowConfidenceSpan(
                    span_id=item.span_id,
                    start=item.start,
                    end=max(item.end, item.start),
                    draft_text=item.draft_text,
                    prev_line=item.prev_line,
                    next_line=item.next_line,
                    avg_logprob=item.avg_logprob,
                )
            )
    return merged


def _slice_wav_base64(
    audio_data: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
) -> Optional[str]:
    """Slice `[start_sec - margin, end_sec + margin]` into an in-memory PCM16 WAV base64 string."""
    if audio_data.size == 0 or sr <= 0:
        return None
    total_sec = audio_data.size / float(sr)
    clip_start = max(0.0, start_sec - CONTEXT_MARGIN_SECONDS)
    clip_end = min(total_sec, max(end_sec, start_sec + 0.5) + CONTEXT_MARGIN_SECONDS)
    if clip_end - clip_start > MAX_CLIP_SECONDS:
        clip_end = clip_start + MAX_CLIP_SECONDS
    if clip_end - clip_start < 0.35:
        return None

    start_idx = max(0, int(clip_start * sr))
    end_idx = min(audio_data.size, int(clip_end * sr))
    clip = audio_data[start_idx:end_idx]
    if clip.size < int(0.25 * sr):
        return None

    # Skip pure instrumental silence slices so we never waste API quota on dead air.
    frame_len = max(1, int(sr * 0.1))
    n_frames = clip.size // frame_len
    if n_frames > 0:
        frames = clip[: n_frames * frame_len].reshape(n_frames, frame_len)
        p95_rms = float(np.percentile(np.sqrt(np.mean(frames**2, axis=1)), 95))
    else:
        p95_rms = float(np.sqrt(np.mean(clip**2)))
    if p95_rms < MIN_SLICE_P95_RMS:
        return None

    buf = io.BytesIO()
    sf.write(buf, clip, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_rescue_prompt(span: LowConfidenceSpan, detected_language: Optional[str]) -> str:
    parts = [
        "Listen carefully to this short isolated singing vocal clip.",
        "Transcribe ONLY the sung lyrics in the core middle passage (the clip includes ~2s of audio margin before/after).",
        "Rules:",
        "- Keep the EXACT sung language, slang, contractions, and profanity verbatim.",
        "- Do NOT repeat the preceding or following context lines if they appear in the 2s margins.",
        "- Do NOT add section labels like [Verse] or [Chorus], timestamps, explanations, or markdown.",
        "- If the clip contains only instrumental bleed, humming without words, or unintelligible noise, output exactly: NONE",
    ]
    if detected_language:
        parts.append(f"Expected song language: {detected_language}")
    if span.prev_line:
        parts.append(f"Previous confirmed line (for context only, do not repeat): {span.prev_line}")
    if span.draft_text:
        parts.append(f"Low-confidence Whisper rough draft (may be misheard): {span.draft_text}")
    if span.next_line:
        parts.append(f"Next confirmed line (for context only, do not repeat): {span.next_line}")
    parts.append("Output ONLY the rescued lyric line(s) as plain text, or NONE:")
    return "\n".join(parts)


def _extract_response_text(payload: dict) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    content = (candidates[0] or {}).get("content") or {}
    parts = content.get("parts") or []
    texts: List[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return "\n".join(texts).strip()


def _clean_and_validate_rescue(raw_output: str) -> Optional[str]:
    text = _THINK_BLOCK_RE.sub("", raw_output or "").strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if not text:
        return None

    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not _SECTION_HEADER_RE.match(ln)
    ]
    if not lines:
        return None
    if _REFUSAL_RE.match(lines[0]):
        return None

    cleaned = "\n".join(lines).strip()
    if _EMPTY_SENTINEL_RE.match(cleaned):
        return None

    word_count = len(_WORD_RE.findall(cleaned))
    if word_count == 0 or word_count > MAX_RESCUED_WORDS:
        return None
    return cleaned


def rescue_low_confidence_spans(
    wav_path: str,
    spans: List[LowConfidenceSpan],
    *,
    detected_language: Optional[str] = None,
    job_id: Optional[str] = None,
) -> Dict[int, str]:
    """
    Surgically rescue low-confidence Whisper spans using Gemini native audio.

    Returns a mapping `{span_id: rescued_text}` for spans that succeeded.
    Always fails open: returns `{}` if disabled, unreachable, or rate-limited.
    """
    if not spans or not is_gemini_rescue_enabled():
        return {}
    if not wav_path or not os.path.isfile(wav_path):
        return {}

    api_key, base_url, model_name, timeout_sec, max_rescues = _get_gemini_config()
    merged_spans = _merge_adjacent_spans(spans)
    # Prioritize longer spans (more missing lyrics) when capping to max_rescues.
    if len(merged_spans) > max_rescues:
        selected = sorted(
            merged_spans,
            key=lambda s: (max(0.0, s.end - s.start)),
            reverse=True,
        )[:max_rescues]
        merged_spans = sorted(selected, key=lambda s: s.start)

    try:
        audio_data, sr = sf.read(wav_path, dtype="float32")
        if audio_data.ndim > 1:
            audio_data = np.mean(audio_data, axis=1, dtype=np.float32)
    except Exception as exc:
        logger.warning(
            "[sync] job=%s stage=gemini_rescue_skipped reason=wav_read_failed error=%s",
            job_id or "-",
            exc,
        )
        return {}

    endpoint = f"{base_url}/models/{model_name}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    generation_config: dict = {
        "temperature": 0.1,
        "maxOutputTokens": 256,
    }
    if model_name.startswith("gemini-3"):
        generation_config["thinkingConfig"] = {"thinkingLevel": "low"}

    rescued: Dict[int, str] = {}
    started = time.monotonic()
    timeout = httpx.Timeout(timeout=timeout_sec, connect=CONNECT_TIMEOUT_SECONDS)

    try:
        with httpx.Client(timeout=timeout) as client:
            for span in merged_spans:
                b64_wav = _slice_wav_base64(audio_data, sr, span.start, span.end)
                if not b64_wav:
                    continue

                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": _build_rescue_prompt(span, detected_language)},
                                {
                                    "inline_data": {
                                        "mime_type": "audio/wav",
                                        "data": b64_wav,
                                    }
                                },
                            ]
                        }
                    ],
                    "generationConfig": generation_config,
                }

                try:
                    response = client.post(endpoint, headers=headers, json=payload)
                    if response.status_code == 429:
                        logger.warning(
                            "[sync] job=%s stage=gemini_rescue_rate_limited model=%s status=429 (stopping rescue for track)",
                            job_id or "-",
                            model_name,
                        )
                        break
                    response.raise_for_status()
                    raw_text = _extract_response_text(response.json())
                    cleaned = _clean_and_validate_rescue(raw_text)
                    if cleaned:
                        rescued[span.span_id] = cleaned
                except Exception as exc:
                    logger.warning(
                        "[sync] job=%s stage=gemini_rescue_span_failed model=%s span=%.1f-%.1fs error=%s",
                        job_id or "-",
                        model_name,
                        span.start,
                        span.end,
                        exc,
                    )
                    continue
    except Exception as exc:
        logger.warning(
            "[sync] job=%s stage=gemini_rescue_failed model=%s error=%s",
            job_id or "-",
            model_name,
            exc,
        )

    if rescued:
        logger.info(
            "[sync] job=%s stage=gemini_rescue_done model=%s rescued=%d attempted=%d elapsed=%.1fs",
            job_id or "-",
            model_name,
            len(rescued),
            len(merged_spans),
            time.monotonic() - started,
        )
    return rescued

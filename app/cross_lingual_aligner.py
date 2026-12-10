"""
Cross-lingual lyrics alignment using configured LLM backends.

Handles songs where the sung vocals (Language A, e.g. English/Spanish/Japanese)
differ from the written lyrics stored in MP3 metadata or the freemusiers DB
(Language B, e.g. German translation).

Strictly fail-open:
- Disabled when ENABLE_CROSS_LINGUAL_ALIGNMENT=false or when no LLM backend
  (Hetzner/OpenAI-compat, Gemini, or Ollama) is configured.
- Uses weighted Longest Non-Decreasing Subsequence (LNDS) to enforce strict
  chronological monotonicity and reject outlier jumps.
- Refuses to fabricate alignments when the LLM reports the written lyrics are
  from a different/unrelated song or when fewer than 30% of lines anchor cleanly.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

DEFAULT_OPENAI_BASE_URL = "https://inference.hetzner.com/v1"
DEFAULT_OPENAI_MODEL = "zai-org/GLM-5.3-Flash"
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OLLAMA_MODEL = "gemma4:31b-cloud"
DEFAULT_TIMEOUT_SECONDS = 45.0
CONNECT_TIMEOUT_SECONDS = 5.0

MIN_ANCHOR_CONFIDENCE = 0.40
MIN_ANCHOR_RATIO = 0.30
GOOD_ANCHOR_RATIO = 0.50

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?```$", re.DOTALL)
_SENTENCE_END_RE = re.compile(r"[.!?。！？…]+[\"”'’)\]]*$")

_SYSTEM_PROMPT = (
    "You are a precision cross-lingual song-lyrics alignment engine.\n"
    "You receive:\n"
    "1. Numbered WRITTEN lyric lines in one language (e.g. a translation or adaptation).\n"
    "2. Numbered SUNG transcript segments in another language with timestamps.\n\n"
    "Your task:\n"
    "- First decide if the written lyrics are a translation, adaptation, or alternate-language "
    "version of the sung song (`is_translation_or_same_song`: true/false).\n"
    "- If they are clearly from a completely different/unrelated song, return:\n"
    '  {"is_translation_or_same_song": false, "matches": []}\n'
    "- Otherwise, align each written line index (`line`) to the sung segment index (`segment`) "
    "where that line is sung, with a `confidence` between 0.0 and 1.0.\n"
    "- Rules:\n"
    "  1. Preserve chronological order: as `line` increases, `segment` MUST be non-decreasing.\n"
    "  2. Multiple written lines may map to the same `segment` if one segment spans multiple lines.\n"
    "  3. Repeated choruses/hooks should map to their corresponding chronological occurrence.\n"
    "  4. Omit lines that are not sung or have no clear correspondence.\n"
    "  5. Output ONLY valid JSON matching the schema — no markdown, no commentary.\n\n"
    'JSON schema: {"is_translation_or_same_song": true, "matches": [{"line": 0, "segment": 0, "confidence": 0.92}]}'
)


@dataclass
class SungPhrase:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass
class CrossLingualResult:
    lines: List[Tuple[str, int]]
    word_timings: List[Any]
    quality: str
    warnings: List[str] = field(default_factory=list)
    anchored_ratio: float = 0.0
    matched_lines: int = 0
    total_lines: int = 0
    backend: str = "unknown"


def _is_flag_enabled() -> bool:
    flag = os.environ.get("ENABLE_CROSS_LINGUAL_ALIGNMENT", "true").strip().lower()
    return flag not in ("0", "false", "no", "off")


def _get_timeout_seconds() -> float:
    try:
        timeout = float(
            os.environ.get("CROSS_LINGUAL_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS))
        )
    except ValueError:
        timeout = DEFAULT_TIMEOUT_SECONDS
    return max(10.0, min(timeout, 120.0))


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
        os.environ.get("CROSS_LINGUAL_LLM_MODEL", "").strip()
        or os.environ.get("LYRICS_LLM_MODEL", DEFAULT_OPENAI_MODEL).strip()
        or DEFAULT_OPENAI_MODEL
    )
    return api_key, base_url, model, _get_timeout_seconds()


def _get_gemini_config() -> Optional[Tuple[str, str, str, float]]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    base_url = (
        os.environ.get("GEMINI_API_BASE_URL", DEFAULT_GEMINI_BASE_URL).strip().rstrip("/")
        or DEFAULT_GEMINI_BASE_URL
    )
    model = (
        os.environ.get("GEMINI_CROSS_LINGUAL_MODEL", "").strip()
        or os.environ.get("GEMINI_RESCUE_MODEL", DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL
    )
    return api_key, base_url, model, _get_timeout_seconds()


def _get_ollama_config() -> Optional[Tuple[str, str, float]]:
    url = os.environ.get("OLLAMA_URL", "").strip().rstrip("/")
    if not url:
        return None
    model = os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    return url, model, _get_timeout_seconds()


def is_cross_lingual_alignment_enabled() -> bool:
    """Return True when cross-lingual alignment is enabled and at least one LLM backend is configured."""
    if not _is_flag_enabled():
        return False
    return (
        _get_openai_compat_config() is not None
        or _get_gemini_config() is not None
        or _get_ollama_config() is not None
    )


def build_sung_phrases(
    whisper_words: List[dict],
    whisper_segments: Optional[List[dict]] = None,
    *,
    pause_threshold_sec: float = 0.65,
    max_words_per_phrase: int = 12,
) -> List[SungPhrase]:
    """
    Build concise, timestamped sung phrases from Whisper segments or word timestamps.
    Prefers Whisper segments when >= 3 non-empty segments exist; otherwise groups
    words on natural vocal pauses and phrase length limits.
    """
    phrases: List[SungPhrase] = []

    if whisper_segments:
        valid_segs = [
            seg
            for seg in whisper_segments
            if str(seg.get("text") or "").strip()
        ]
        if len(valid_segs) >= 3:
            for seg in valid_segs:
                start_ms = max(0, int(round(float(seg.get("start") or 0.0) * 1000)))
                end_ms = max(start_ms + 100, int(round(float(seg.get("end") or 0.0) * 1000)))
                text = str(seg.get("text") or "").strip()
                phrases.append(
                    SungPhrase(
                        index=len(phrases),
                        start_ms=start_ms,
                        end_ms=end_ms,
                        text=text,
                    )
                )
            return phrases

    if not whisper_words:
        return []

    cur_words: List[str] = []
    cur_start: Optional[float] = None
    cur_end: float = 0.0

    def _flush() -> None:
        nonlocal cur_words, cur_start, cur_end
        if not cur_words or cur_start is None:
            return
        start_ms = max(0, int(round(cur_start * 1000)))
        end_ms = max(start_ms + 100, int(round(cur_end * 1000)))
        phrases.append(
            SungPhrase(
                index=len(phrases),
                start_ms=start_ms,
                end_ms=end_ms,
                text=" ".join(cur_words).strip(),
            )
        )
        cur_words = []
        cur_start = None
        cur_end = 0.0

    for item in whisper_words:
        w = str(item.get("word") or "").strip()
        if not w:
            continue
        start = float(item.get("start") or 0.0)
        end = float(item.get("end") or start)
        if cur_words and (start - cur_end) >= pause_threshold_sec:
            _flush()
        if cur_start is None:
            cur_start = start
        cur_words.append(w)
        cur_end = max(cur_end, end)
        if len(cur_words) >= max_words_per_phrase or (
            len(cur_words) >= 4 and _SENTENCE_END_RE.search(w)
        ):
            _flush()

    _flush()
    return phrases


def _build_user_prompt(
    numbered_lines: List[Tuple[int, str]],
    sung_phrases: List[SungPhrase],
    *,
    written_language: Optional[str] = None,
    sung_language: Optional[str] = None,
) -> str:
    w_lang = written_language or "unknown"
    s_lang = sung_language or "unknown"
    parts = [
        f"Written lyrics (language: {w_lang}):",
    ]
    for line_idx, text in numbered_lines:
        parts.append(f"{line_idx}: {text}")

    parts.append("")
    parts.append(f"Sung transcript segments (language: {s_lang}):")
    for phrase in sung_phrases:
        parts.append(f"{phrase.index} [{phrase.start_ms}-{phrase.end_ms}ms]: {phrase.text}")

    parts.append("")
    parts.append("Return ONLY the alignment JSON:")
    return "\n".join(parts)


def _extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract and parse the first valid JSON object from an LLM response."""
    text = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if not text:
        return None

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _call_openai_compat(user_prompt: str, *, job_id: Optional[str] = None) -> Optional[Tuple[dict, str]]:
    cfg = _get_openai_compat_config()
    if cfg is None:
        return None
    api_key, base_url, model_name, timeout_sec = cfg
    endpoint = f"{base_url}/chat/completions"
    payload = {
        "model": model_name,
        "temperature": 0.0,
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
        parsed = _extract_json_object(first_msg.get("content") or "")
        if parsed is None:
            logger.warning(
                "[sync] job=%s stage=cross_lingual_parse_failed backend=openai_compat model=%s elapsed=%.1fs",
                job_id or "-",
                model_name,
                time.monotonic() - started,
            )
            return None
        return parsed, f"openai_compat:{model_name}"
    except Exception as exc:
        logger.warning(
            "[sync] job=%s stage=cross_lingual_backend_skipped backend=openai_compat model=%s error=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            exc,
            time.monotonic() - started,
        )
        return None


def _call_gemini(user_prompt: str, *, job_id: Optional[str] = None) -> Optional[Tuple[dict, str]]:
    cfg = _get_gemini_config()
    if cfg is None:
        return None
    api_key, base_url, model_name, timeout_sec = cfg
    endpoint = f"{base_url}/models/{model_name}:generateContent"
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    generation_config: Dict[str, Any] = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
    }
    if model_name.startswith("gemini-3"):
        generation_config["thinkingConfig"] = {"thinkingLevel": "low"}

    payload = {
        "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": generation_config,
    }
    started = time.monotonic()
    try:
        timeout = httpx.Timeout(timeout=timeout_sec, connect=CONNECT_TIMEOUT_SECONDS)
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()

        candidates = data.get("candidates") or []
        parts = ((candidates[0] or {}).get("content") or {}).get("parts") or [] if candidates else []
        texts = [
            str(p.get("text") or "").strip()
            for p in parts
            if isinstance(p, dict) and p.get("thought") is not True and str(p.get("text") or "").strip()
        ]
        parsed = _extract_json_object("\n".join(texts))
        if parsed is None:
            logger.warning(
                "[sync] job=%s stage=cross_lingual_parse_failed backend=gemini model=%s elapsed=%.1fs",
                job_id or "-",
                model_name,
                time.monotonic() - started,
            )
            return None
        return parsed, f"gemini:{model_name}"
    except Exception as exc:
        logger.warning(
            "[sync] job=%s stage=cross_lingual_backend_skipped backend=gemini model=%s error=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            exc,
            time.monotonic() - started,
        )
        return None


def _call_ollama(user_prompt: str, *, job_id: Optional[str] = None) -> Optional[Tuple[dict, str]]:
    cfg = _get_ollama_config()
    if cfg is None:
        return None
    base_url, model_name, timeout_sec = cfg
    endpoint = f"{base_url}/api/chat"
    payload = {
        "model": model_name,
        "stream": False,
        "think": False,
        "format": "json",
        "options": {"temperature": 0.0},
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
        parsed = _extract_json_object(raw_content)
        if parsed is None:
            logger.warning(
                "[sync] job=%s stage=cross_lingual_parse_failed backend=ollama model=%s elapsed=%.1fs",
                job_id or "-",
                model_name,
                time.monotonic() - started,
            )
            return None
        return parsed, f"ollama:{model_name}"
    except Exception as exc:
        logger.warning(
            "[sync] job=%s stage=cross_lingual_backend_skipped backend=ollama model=%s error=%s elapsed=%.1fs",
            job_id or "-",
            model_name,
            exc,
            time.monotonic() - started,
        )
        return None


def _filter_monotonic_matches(
    matches: List[Tuple[int, int, float]],
) -> List[Tuple[int, int, float]]:
    """
    Given sorted `(line_idx, seg_idx, confidence)` tuples, return the highest-weight
    subsequence where `seg_idx` is non-decreasing (weighted LNDS).
    """
    if not matches:
        return []
    ordered = sorted(matches, key=lambda m: m[0])
    n = len(ordered)
    dp = [m[2] for m in ordered]
    parent = [-1] * n

    for i in range(n):
        for j in range(i):
            if ordered[j][1] <= ordered[i][1] and dp[j] + ordered[i][2] > dp[i]:
                dp[i] = dp[j] + ordered[i][2]
                parent[i] = j

    best_end = max(range(n), key=lambda idx: dp[idx])
    chain: List[Tuple[int, int, float]] = []
    cur = best_end
    while cur != -1:
        chain.append(ordered[cur])
        cur = parent[cur]
    chain.reverse()
    return chain


def reconstruct_cross_lingual_alignment(
    lyrics_lines: List[str],
    sung_phrases: List[SungPhrase],
    raw_payload: dict,
    duration_ms: int,
    *,
    is_marker_fn: Callable[[str], bool],
    normalize_fn: Callable[[str], str],
    lyric_word_entries_fn: Callable[[List[str]], List[dict]],
    word_timing_cls: Any,
    backend: str = "llm",
) -> Optional[CrossLingualResult]:
    """
    Validate LLM alignment payload and deterministically reconstruct line and
    word timestamps with monotonicity, many-to-one splitting, and interpolation.
    """
    if not isinstance(raw_payload, dict):
        return None
    if raw_payload.get("is_translation_or_same_song") is False:
        return None

    raw_matches = raw_payload.get("matches")
    if not isinstance(raw_matches, list) or not raw_matches:
        return None

    non_marker_indices = [
        i for i, line in enumerate(lyrics_lines) if not is_marker_fn(line) and normalize_fn(line)
    ]
    if not non_marker_indices or not sung_phrases:
        return None
    valid_line_set = set(non_marker_indices)
    num_phrases = len(sung_phrases)

    # Deduplicate by line index, keeping highest confidence valid entry.
    best_by_line: Dict[int, Tuple[int, float]] = {}
    for item in raw_matches:
        if not isinstance(item, dict):
            continue
        try:
            line_idx = int(item["line"])
            seg_idx = int(item["segment"])
            conf = float(item.get("confidence", 0.75))
        except (KeyError, TypeError, ValueError):
            continue
        if line_idx not in valid_line_set:
            continue
        if seg_idx < 0 or seg_idx >= num_phrases:
            continue
        conf = max(0.0, min(1.0, conf))
        if conf < MIN_ANCHOR_CONFIDENCE:
            continue
        prev = best_by_line.get(line_idx)
        if prev is None or conf > prev[1]:
            best_by_line[line_idx] = (seg_idx, conf)

    monotonic = _filter_monotonic_matches(
        [(line_idx, seg_idx, conf) for line_idx, (seg_idx, conf) in best_by_line.items()]
    )
    total_non_marker = len(non_marker_indices)
    anchored_ratio = len(monotonic) / float(max(1, total_non_marker))
    min_required = 1 if total_non_marker <= 2 else 2
    if len(monotonic) < min_required or anchored_ratio < MIN_ANCHOR_RATIO:
        return None

    # Assign start/end windows to anchored lines (splitting shared segments proportionally).
    line_spans: Dict[int, Tuple[int, int, float]] = {}
    grouped_by_seg: Dict[int, List[Tuple[int, float]]] = {}
    for line_idx, seg_idx, conf in monotonic:
        grouped_by_seg.setdefault(seg_idx, []).append((line_idx, conf))

    for seg_idx, group in grouped_by_seg.items():
        phrase = sung_phrases[seg_idx]
        seg_start = phrase.start_ms
        seg_end = max(seg_start + 250, phrase.end_ms)
        if len(group) == 1:
            line_idx, conf = group[0]
            line_spans[line_idx] = (seg_start, seg_end, conf)
        else:
            weights = [max(1, len(normalize_fn(lyrics_lines[li]).split())) for li, _ in group]
            total_w = sum(weights)
            span_ms = seg_end - seg_start
            cum_w = 0
            for (line_idx, conf), w in zip(group, weights):
                l_start = seg_start + int(round((cum_w / total_w) * span_ms))
                cum_w += w
                l_end = seg_start + int(round((cum_w / total_w) * span_ms))
                line_spans[line_idx] = (l_start, max(l_start + 150, l_end), conf)

    # Interpolate unanchored non-marker lines between surrounding anchored lines.
    max_audio_ms = max(
        duration_ms,
        sung_phrases[-1].end_ms if sung_phrases else 0,
    )
    anchored_set = set(line_spans.keys())
    unanchored = [i for i in non_marker_indices if i not in anchored_set]
    processed_unanchored: set[int] = set()

    for u_idx in unanchored:
        if u_idx in processed_unanchored:
            continue
        prev_anchored = [i for i in non_marker_indices if i < u_idx and i in anchored_set]
        next_anchored = [i for i in non_marker_indices if i > u_idx and i in anchored_set]
        prev_a = prev_anchored[-1] if prev_anchored else -1
        next_a = next_anchored[0] if next_anchored else len(lyrics_lines)

        block = [i for i in non_marker_indices if prev_a < i < next_a and i not in anchored_set]
        if not block:
            block = [u_idx]

        start_bound = line_spans[prev_a][1] if prev_a >= 0 else 0
        end_bound = (
            line_spans[next_a][0]
            if next_a < len(lyrics_lines)
            else max(start_bound + len(block) * 1500, max_audio_ms)
        )
        span = max(len(block) * 400, end_bound - start_bound)
        step = span / float(len(block) + 1)
        for pos, b_line_idx in enumerate(block):
            l_start = int(round(start_bound + (pos + 1) * step))
            l_end = int(round(min(max(l_start + 300, end_bound), l_start + step)))
            line_spans[b_line_idx] = (l_start, max(l_start + 200, l_end), 0.15)
            processed_unanchored.add(b_line_idx)

    # Build final ordered line list, filling marker lines from the next non-marker line.
    result_lines: List[List[Any]] = [
        [line, line_spans[i][0] if i in line_spans else None]
        for i, line in enumerate(lyrics_lines)
    ]
    for i in range(len(result_lines) - 2, -1, -1):
        if result_lines[i][1] is None and is_marker_fn(result_lines[i][0]) and result_lines[i + 1][1] is not None:
            result_lines[i][1] = result_lines[i + 1][1]

    last_known_ts = 0
    for row in result_lines:
        if row[1] is None:
            row[1] = last_known_ts
        else:
            last_known_ts = int(row[1])

    # Enforce non-decreasing timestamps across non-marker lines.
    prev_ts = -1
    for i, (line, ts) in enumerate(result_lines):
        if is_marker_fn(line):
            continue
        if ts < prev_ts:
            delta = prev_ts - ts
            ts = prev_ts
            result_lines[i][1] = ts
            if i in line_spans:
                s0, e0, c0 = line_spans[i]
                line_spans[i] = (s0 + delta, e0 + delta, c0)
        prev_ts = ts

    # Build proportional word timings inside each line span.
    word_entries = lyric_word_entries_fn(lyrics_lines)
    grouped_words: Dict[int, List[dict]] = {}
    for entry in word_entries:
        grouped_words.setdefault(entry["line_index"], []).append(entry)

    word_timings: List[Any] = []
    for line_idx, entries in sorted(grouped_words.items()):
        if line_idx in line_spans:
            l_start, l_end, conf = line_spans[line_idx]
            is_matched = line_idx in anchored_set
        else:
            l_start = int(result_lines[line_idx][1] or 0)
            l_end = l_start + max(300, len(entries) * 200)
            conf = 0.15
            is_matched = False

        span = max(len(entries) * 80, l_end - l_start)
        char_weights = [max(1, len(e["normalized"])) for e in entries]
        total_chars = sum(char_weights)
        cum_chars = 0
        for entry, cw in zip(entries, char_weights):
            w_start = l_start + int(round((cum_chars / total_chars) * span))
            cum_chars += cw
            w_end = l_start + int(round((cum_chars / total_chars) * span))
            word_timings.append(
                word_timing_cls(
                    line_index=line_idx,
                    word_index=entry["word_index"],
                    word=entry["word"],
                    start_ms=int(w_start),
                    end_ms=int(max(w_start + 60, w_end)),
                    matched=is_matched,
                    confidence=round(conf, 3),
                )
            )

    final_lines = [(line, int(ts)) for line, ts in result_lines]
    non_marker_ts = [ts for line, ts in final_lines if not is_marker_fn(line) and normalize_fn(line)]
    unique_ratio = len(set(non_marker_ts)) / float(max(1, len(non_marker_ts)))
    max_ts = max(non_marker_ts) if non_marker_ts else 0
    coverage_ratio = (max_ts / float(duration_ms)) if duration_ms > 0 else 1.0

    warnings: List[str] = []
    if anchored_ratio >= GOOD_ANCHOR_RATIO and unique_ratio >= 0.45 and (duration_ms <= 0 or coverage_ratio >= 0.20):
        quality = "good"
    else:
        quality = "degraded"
        warnings.append(
            "Cross-lingual alignment matched a subset of lines; remaining lines were interpolated."
        )

    return CrossLingualResult(
        lines=final_lines,
        word_timings=word_timings,
        quality=quality,
        warnings=warnings,
        anchored_ratio=anchored_ratio,
        matched_lines=len(monotonic),
        total_lines=total_non_marker,
        backend=backend,
    )


def align_cross_lingual(
    lyrics_lines: List[str],
    whisper_words: List[dict],
    duration_ms: int,
    *,
    whisper_segments: Optional[List[dict]] = None,
    written_language: Optional[str] = None,
    sung_language: Optional[str] = None,
    is_marker_fn: Callable[[str], bool],
    normalize_fn: Callable[[str], str],
    lyric_word_entries_fn: Callable[[List[str]], List[dict]],
    word_timing_cls: Any,
    job_id: Optional[str] = None,
) -> Optional[CrossLingualResult]:
    """
    Attempt cross-lingual semantic alignment between written lyrics and timestamped
    Whisper output using the first available configured LLM backend.

    Always fails open: returns None if disabled, unavailable, or rejected.
    """
    if not is_cross_lingual_alignment_enabled():
        return None

    sung_phrases = build_sung_phrases(whisper_words, whisper_segments)
    if len(sung_phrases) < 2:
        return None

    numbered_lines = [
        (i, line.strip())
        for i, line in enumerate(lyrics_lines)
        if not is_marker_fn(line) and normalize_fn(line)
    ]
    if not numbered_lines:
        return None

    user_prompt = _build_user_prompt(
        numbered_lines,
        sung_phrases,
        written_language=written_language,
        sung_language=sung_language,
    )

    started = time.monotonic()
    response_pair = (
        _call_openai_compat(user_prompt, job_id=job_id)
        or _call_gemini(user_prompt, job_id=job_id)
        or _call_ollama(user_prompt, job_id=job_id)
    )
    if response_pair is None:
        return None

    payload, backend_name = response_pair
    reconstructed = reconstruct_cross_lingual_alignment(
        lyrics_lines,
        sung_phrases,
        payload,
        duration_ms,
        is_marker_fn=is_marker_fn,
        normalize_fn=normalize_fn,
        lyric_word_entries_fn=lyric_word_entries_fn,
        word_timing_cls=word_timing_cls,
        backend=backend_name,
    )
    elapsed = time.monotonic() - started

    if reconstructed is None:
        logger.info(
            "[sync] job=%s stage=cross_lingual_rejected backend=%s written_lang=%s sung_lang=%s elapsed=%.1fs",
            job_id or "-",
            backend_name,
            written_language or "unknown",
            sung_language or "unknown",
            elapsed,
        )
        return None

    logger.info(
        "[sync] job=%s stage=cross_lingual_done backend=%s written_lang=%s sung_lang=%s matched=%d/%d quality=%s elapsed=%.1fs",
        job_id or "-",
        backend_name,
        written_language or "unknown",
        sung_language or "unknown",
        reconstructed.matched_lines,
        reconstructed.total_lines,
        reconstructed.quality,
        elapsed,
    )
    return reconstructed

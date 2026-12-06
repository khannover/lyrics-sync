"""
Unified Multi-Tier Audio, Musical Profile, and Safety Analysis Cascade for lyrics-sync.

Cascade:
- Tier 1 (Instant, 0ms): ID3 tags (TCON, TBPM) + Suno/Udio lyrics prompt parsing ([Style: ...])
- Tier 2 (Signal, ~1.5s): librosa acoustic features (exact BPM, energy level, musical key)
- Tier 3 (Neural, ~100ms): Discogs-EffNet ONNX deep audio genre classifier
- Safety & Provenance:
  - Content Rating: Linguistic NSFW / explicit profanity and slur scanner (< 5ms)
  - Copyright Fingerprint: Chromaprint / AcoustID generation via fpcalc (~50ms)
  - AI Provenance: Suno/Udio metadata & ultrasonic spectral anomaly detector (< 100ms)
"""

from __future__ import annotations

import time
import logging
from typing import Any, Dict, List, Optional

from app.lyrics_tag_reader import extract_lyrics_from_mp3
from app.audio_features import extract_audio_features
from app.genre_classifier import classify_audio_genre
from app.content_filter import evaluate_content_rating
from app.audio_fingerprint import generate_audio_fingerprint
from app.watermark_detector import detect_ai_provenance
from app.mastering_provenance import lookup_mastered_provenance

logger = logging.getLogger(__name__)


def analyze_audio_profile(
    mp3_path: str,
    include_signal: bool = True,
    force_neural: bool = False,
    top_k_genres: int = 5,
    include_fingerprint: bool = True,
    include_ai_provenance: bool = True,
) -> Dict[str, Any]:
    """
    Run multi-tier acoustic, metadata, copyright, and safety analysis on an MP3 file.

    Parameters:
      mp3_path: Absolute or relative path to MP3 file.
      include_signal: If True, run Tier 2 acoustic signal analysis (BPM, key, energy).
      force_neural: If True, always run Tier 3 neural genre classifier even if
                    Tier 1 found genres in tags or lyrics prompt.
      top_k_genres: Number of top neural genre predictions to include.
      include_fingerprint: If True, generate Chromaprint / AcoustID audio fingerprint.
      include_ai_provenance: If True, detect Suno/Udio/AI watermark and spectral artifacts.

    Returns:
      Comprehensive audio profile dictionary.
    """
    total_start = time.monotonic()

    # ── Tier 1: Instant Metadata & Prompt Parsing ────────────────────────────
    tier1 = extract_lyrics_from_mp3(mp3_path)
    t1_genres = list(tier1.get("genres", []))
    style_tags = list(tier1.get("style_tags", []))
    raw_prompt = tier1.get("style_prompt_raw")
    id3_bpm = tier1.get("bpm")

    # ── Tier 2: Acoustic Signal Features ─────────────────────────────────────
    t2_result: Dict[str, Any] = {
        "bpm": None,
        "energy": "unknown",
        "key": None,
        "rms": 0.0,
        "spectral_centroid": 0.0,
        "analysis_time_sec": 0.0,
    }
    if include_signal:
        try:
            t2_result = extract_audio_features(mp3_path)
        except Exception as exc:
            logger.warning("Tier 2 signal extraction failed for %s: %s", mp3_path, exc)

    # ── Tier 3: Neural Genre Classification ──────────────────────────────────
    has_explicit_tag_genre = bool(tier1.get("sources", {}).get("tcon")) or bool(raw_prompt)
    should_run_neural = force_neural or (len(t1_genres) == 0) or (not has_explicit_tag_genre)
    t3_result: Dict[str, Any] = {
        "ran": False,
        "primary_genre": None,
        "top_genres": [],
        "inference_time_sec": 0.0,
    }

    if should_run_neural:
        try:
            raw_t3 = classify_audio_genre(mp3_path, top_k=top_k_genres)
            t3_result = {
                "ran": True,
                "primary_genre": raw_t3.get("primary_genre"),
                "top_genres": raw_t3.get("top_genres", []),
                "inference_time_sec": raw_t3.get("inference_time_sec", 0.0),
            }
        except Exception as exc:
            logger.warning("Tier 3 neural genre classification failed for %s: %s", mp3_path, exc)

    # ── Safety: NSFW / Explicit Content Rating ───────────────────────────────
    content_rating = evaluate_content_rating(tier1.get("plain_lyrics"))

    # ── Copyright: Chromaprint / AcoustID Fingerprint ────────────────────────
    copyright_fp: Dict[str, Any] = {
        "acoustid_fingerprint": None,
        "duration_sec": None,
        "algorithm": "chromaprint",
    }
    if include_fingerprint:
        try:
            copyright_fp = generate_audio_fingerprint(mp3_path)
        except Exception as exc:
            logger.warning("Chromaprint fingerprint generation failed for %s: %s", mp3_path, exc)

    # ── Provenance: Suno / Udio / AI Watermark Scanner ───────────────────────
    ai_prov: Dict[str, Any] = {
        "is_synthetic": False,
        "confidence": 0.0,
        "detected_source": None,
        "signals": {},
    }
    if include_ai_provenance:
        try:
            ai_prov = detect_ai_provenance(mp3_path, force_neural=force_neural)
        except Exception as exc:
            logger.warning("AI provenance detection failed for %s: %s", mp3_path, exc)

        # Fallback: if mastering removed AI markers/spectral roll-off, verify
        # against the FreeMusiers mastering provenance registry (SHA-256 + Chromaprint).
        if not ai_prov.get("is_synthetic"):
            try:
                reg_match = lookup_mastered_provenance(
                    mp3_path,
                    duration_sec=copyright_fp.get("duration_sec"),
                )
                if reg_match and reg_match.get("matched"):
                    rec = reg_match.get("record") or {}
                    if rec.get("ai_approved"):
                        sim = float(reg_match.get("similarity") or 1.0)
                        orig_conf = float(rec.get("ai_confidence") or 0.85)
                        boosted_conf = round(max(float(ai_prov.get("confidence") or 0.0), max(0.85, orig_conf) * sim), 2)
                        ai_prov["is_synthetic"] = True
                        ai_prov["confidence"] = min(1.0, boosted_conf)
                        ai_prov["detected_source"] = rec.get("ai_source") or "mastered_ai"
                        signals = ai_prov.setdefault("signals", {})
                        signals["mastered_registry_match"] = True
                        signals["mastered_match_type"] = reg_match.get("match_type")
                        signals["mastered_similarity"] = round(sim, 4)
                        signals["mastered_job_id"] = rec.get("job_id")
                        signals["mastered_original_source"] = rec.get("ai_source")
                        if rec.get("metadata"):
                            signals["mastered_original_metadata"] = rec["metadata"]
                        details = signals.setdefault("details", [])
                        details.append(
                            f"Matched verified AI-origin mastered track in provenance registry "
                            f"({reg_match.get('match_type')}, similarity={int(round(sim * 100))}%)."
                        )
            except Exception as exc:
                logger.warning("Mastering provenance fallback lookup failed for %s: %s", mp3_path, exc)

    # ── Synthesize Unified Profile ───────────────────────────────────────────
    final_bpm = t2_result.get("bpm") or id3_bpm

    combined_genres: List[str] = list(t1_genres)
    if t3_result.get("primary_genre"):
        p_gen = t3_result["primary_genre"]
        if p_gen and not any(p_gen.lower() == g.lower() for g in combined_genres):
            combined_genres.append(p_gen)

    for tg in t3_result.get("top_genres", []):
        g_name = tg.get("genre")
        if g_name and not any(g_name.lower() == g.lower() for g in combined_genres):
            if len(combined_genres) < 4:
                combined_genres.append(g_name)

    primary_genre = t1_genres[0] if t1_genres else t3_result.get("primary_genre")

    has_plain = bool(tier1.get("plain_lyrics"))
    has_timed = bool(tier1.get("timed_lyrics_lrc"))

    elapsed = round(time.monotonic() - total_start, 3)

    return {
        "primary_genre": primary_genre,
        "genres": combined_genres,
        "style_tags": style_tags,
        "style_prompt_raw": raw_prompt,
        "bpm": final_bpm,
        "key": t2_result.get("key"),
        "energy": t2_result.get("energy", "unknown"),
        "danceability": t2_result.get("danceability"),
        "loudness_lufs": t2_result.get("loudness_lufs"),
        "content_rating": content_rating,
        "copyright_fingerprint": copyright_fp,
        "ai_provenance": ai_prov,
        "lyrics": {
            "has_embedded": has_plain or has_timed,
            "plain_lyrics": tier1.get("plain_lyrics"),
            "timed_lyrics_lrc": tier1.get("timed_lyrics_lrc"),
        },
        "tier_breakdown": {
            "tier1_metadata": {
                "sources": tier1.get("sources", {}),
                "genres": t1_genres,
                "id3_bpm": id3_bpm,
                "notes": tier1.get("notes"),
            },
            "tier2_signal": t2_result,
            "tier3_neural": t3_result,
        },
        "total_time_sec": elapsed,
    }

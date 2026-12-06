"""Tests for mastering provenance registry fallback in lyrics-sync."""

import json
import os
from unittest.mock import MagicMock, patch

from app import audio_analyzer, mastering_provenance


def test_lookup_returns_none_when_unconfigured(monkeypatch, tmp_path):
    monkeypatch.delenv("MASTERING_PROVENANCE_URL", raising=False)
    dummy = tmp_path / "track.mp3"
    dummy.write_bytes(b"fake mp3 bytes")
    assert mastering_provenance.lookup_mastered_provenance(str(dummy)) is None


def test_lookup_returns_match_on_http_hit(monkeypatch, tmp_path):
    monkeypatch.setenv("MASTERING_PROVENANCE_URL", "http://fm-master-worker:5000")
    monkeypatch.setenv("MASTERING_PROVENANCE_API_KEY", "test-key")
    dummy = tmp_path / "track.mp3"
    dummy.write_bytes(b"fake mp3 bytes")

    fake_response_body = json.dumps({
        "success": True,
        "matched": True,
        "match_type": "chromaprint",
        "similarity": 0.94,
        "record": {
            "id": 1,
            "job_id": "job-123",
            "ai_approved": True,
            "ai_confidence": 0.95,
            "ai_source": "suno",
            "metadata": {"title": "Cyber Dawn"},
        },
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_response_body
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    with patch.object(
        mastering_provenance,
        "generate_raw_audio_fingerprint",
        return_value={"raw_fingerprint": [1, 2, 3, 4, 5, 6, 7, 8], "duration_sec": 180.0},
    ), patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        result = mastering_provenance.lookup_mastered_provenance(str(dummy))

    assert result is not None
    assert result["matched"] is True
    assert result["record"]["ai_source"] == "suno"
    req_sent = mock_open.call_args[0][0]
    assert req_sent.get_header("Authorization") == "Bearer test-key"


def test_analyze_audio_profile_upgrades_mastered_ai_track(tmp_path):
    dummy = tmp_path / "mastered.mp3"
    dummy.write_bytes(b"fake mp3 bytes")

    fake_tier1 = {
        "genres": [],
        "style_tags": [],
        "style_prompt_raw": None,
        "bpm": None,
        "plain_lyrics": None,
        "timed_lyrics_lrc": None,
        "sources": {},
        "notes": None,
    }
    fake_non_ai = {
        "is_synthetic": False,
        "confidence": 0.12,
        "detected_source": None,
        "signals": {"details": []},
    }
    fake_registry_hit = {
        "matched": True,
        "match_type": "chromaprint",
        "similarity": 0.96,
        "record": {
            "job_id": "job-42",
            "ai_approved": True,
            "ai_confidence": 0.95,
            "ai_source": "suno",
            "metadata": {"title": "Mastered Neon"},
        },
    }

    with patch.object(audio_analyzer, "extract_lyrics_from_mp3", return_value=fake_tier1), \
         patch.object(audio_analyzer, "classify_audio_genre", return_value={"primary_genre": "Electronic", "top_genres": []}), \
         patch.object(audio_analyzer, "generate_audio_fingerprint", return_value={"acoustid_fingerprint": "abc", "duration_sec": 180.0, "algorithm": "chromaprint"}), \
         patch.object(audio_analyzer, "detect_ai_provenance", return_value=fake_non_ai), \
         patch.object(audio_analyzer, "lookup_mastered_provenance", return_value=fake_registry_hit):
        profile = audio_analyzer.analyze_audio_profile(str(dummy), include_signal=False)

    ai_prov = profile["ai_provenance"]
    assert ai_prov["is_synthetic"] is True
    assert ai_prov["detected_source"] == "suno"
    assert ai_prov["confidence"] >= 0.85
    assert ai_prov["signals"]["mastered_registry_match"] is True
    assert ai_prov["signals"]["mastered_match_type"] == "chromaprint"
    assert ai_prov["signals"]["mastered_job_id"] == "job-42"

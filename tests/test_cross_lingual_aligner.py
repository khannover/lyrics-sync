"""Unit tests for cross-lingual lyrics alignment and pipeline integration."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from typing import List

import httpx
import pytest

import app.cross_lingual_aligner as cla


@dataclass
class _DummyWordTiming:
    line_index: int
    word_index: int
    word: str
    start_ms: int
    end_ms: int
    matched: bool
    confidence: float | None = None


def _dummy_is_marker(line: str) -> bool:
    s = line.strip()
    return (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")"))


def _dummy_normalize(text: str) -> str:
    return " ".join(w.lower().strip(".,!?") for w in text.split() if w.strip(".,!?"))


def _dummy_word_entries(lines: List[str]) -> List[dict]:
    entries = []
    for li, line in enumerate(lines):
        if _dummy_is_marker(line):
            continue
        for wi, raw in enumerate(line.split()):
            norm = _dummy_normalize(raw)
            if norm:
                entries.append(
                    {
                        "line_index": li,
                        "word_index": wi,
                        "word": raw,
                        "normalized": norm,
                    }
                )
    return entries


def _clear_llm_env(monkeypatch):
    for key in (
        "ENABLE_CROSS_LINGUAL_ALIGNMENT",
        "LYRICS_LLM_API_KEY",
        "HETZNER_INFERENCE_TOKEN",
        "GEMINI_API_KEY",
        "OLLAMA_URL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_is_enabled_respects_flag_and_backends(monkeypatch):
    _clear_llm_env(monkeypatch)
    assert cla.is_cross_lingual_alignment_enabled() is False

    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", "tok-123")
    assert cla.is_cross_lingual_alignment_enabled() is True

    monkeypatch.setenv("ENABLE_CROSS_LINGUAL_ALIGNMENT", "false")
    assert cla.is_cross_lingual_alignment_enabled() is False

    monkeypatch.setenv("ENABLE_CROSS_LINGUAL_ALIGNMENT", "true")
    monkeypatch.delenv("HETZNER_INFERENCE_TOKEN")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-123")
    assert cla.is_cross_lingual_alignment_enabled() is True


def test_build_sung_phrases_prefers_segments_and_falls_back_to_word_pauses():
    segs = [
        {"start": 1.0, "end": 3.5, "text": "Walking through the rain"},
        {"start": 4.0, "end": 6.8, "text": "Calling out your name"},
        {"start": 8.0, "end": 10.5, "text": "Waiting in the dark"},
    ]
    phrases = cla.build_sung_phrases([], segs)
    assert len(phrases) == 3
    assert phrases[0].start_ms == 1000
    assert phrases[0].end_ms == 3500
    assert phrases[2].text == "Waiting in the dark"

    words = [
        {"word": "Walking", "start": 1.0, "end": 1.4},
        {"word": "alone", "start": 1.5, "end": 1.9},
        # 1.1s pause -> new phrase
        {"word": "Through", "start": 3.0, "end": 3.3},
        {"word": "the", "start": 3.35, "end": 3.5},
        {"word": "night", "start": 3.55, "end": 4.0},
    ]
    grouped = cla.build_sung_phrases(words, None)
    assert len(grouped) == 2
    assert grouped[0].text == "Walking alone"
    assert grouped[0].start_ms == 1000
    assert grouped[1].text == "Through the night"
    assert grouped[1].start_ms == 3000


def test_extract_json_object_strips_think_and_fences():
    raw = '<think>aligning lines...</think>\n```json\n{"is_translation_or_same_song": true, "matches": [{"line": 0, "segment": 0, "confidence": 0.9}]}\n```'
    parsed = cla._extract_json_object(raw)
    assert parsed is not None
    assert parsed["is_translation_or_same_song"] is True
    assert parsed["matches"][0]["line"] == 0


def test_filter_monotonic_matches_drops_outlier_jump():
    # Line 2 jumps to segment 10 while lines 0,1,3,4 follow segments 0,1,3,4
    matches = [
        (0, 0, 0.90),
        (1, 1, 0.90),
        (2, 10, 0.70),
        (3, 3, 0.90),
        (4, 4, 0.90),
    ]
    filtered = cla._filter_monotonic_matches(matches)
    assert [m[0] for m in filtered] == [0, 1, 3, 4]


def test_reconstruct_cross_lingual_alignment_splits_shared_segments_and_interpolates():
    lyrics_lines = [
        "[Verse 1]",
        "Ich gehe allein durch den Regen",
        "Und rufe deinen Namen",
        "Eine ungemappte Zwischenzeile",
        "[Chorus]",
        "Wir tanzen bis zum Morgen",
        "Im Licht der tausend Sterne",
    ]
    phrases = [
        cla.SungPhrase(0, 10000, 16000, "I walk alone through the rain and call your name"),
        cla.SungPhrase(1, 24000, 28000, "We dance until the morning"),
        cla.SungPhrase(2, 28500, 33000, "In the light of a thousand stars"),
    ]
    payload = {
        "is_translation_or_same_song": True,
        "matches": [
            {"line": 1, "segment": 0, "confidence": 0.92},
            {"line": 2, "segment": 0, "confidence": 0.88},
            {"line": 5, "segment": 1, "confidence": 0.95},
            {"line": 6, "segment": 2, "confidence": 0.91},
        ],
    }

    res = cla.reconstruct_cross_lingual_alignment(
        lyrics_lines,
        phrases,
        payload,
        duration_ms=40000,
        is_marker_fn=_dummy_is_marker,
        normalize_fn=_dummy_normalize,
        lyric_word_entries_fn=_dummy_word_entries,
        word_timing_cls=_DummyWordTiming,
        backend="test:mock",
    )

    assert res is not None
    assert res.quality == "good"
    assert res.matched_lines == 4
    assert res.total_lines == 5
    # [Verse 1] inherits line 1's timestamp
    assert res.lines[0] == ("[Verse 1]", 10000)
    assert res.lines[1] == ("Ich gehe allein durch den Regen", 10000)
    # Line 2 shares segment 0 (10000-16000ms) -> proportionally after line 1
    assert 10000 < res.lines[2][1] < 16000
    # Line 3 interpolated cleanly between segment 0 end (16000) and line 5 start (24000)
    assert 16000 < res.lines[3][1] < 24000
    # [Chorus] inherits line 5's timestamp
    assert res.lines[4] == ("[Chorus]", 24000)
    assert res.lines[5] == ("Wir tanzen bis zum Morgen", 24000)
    assert res.lines[6] == ("Im Licht der tausend Sterne", 28500)
    # Word timings exist and mark anchored vs interpolated lines properly
    assert any(wt.line_index == 1 and wt.matched for wt in res.word_timings)
    assert all(not wt.matched for wt in res.word_timings if wt.line_index == 3)


def test_reconstruct_rejects_unrelated_song_or_low_anchor_ratio():
    lyrics_lines = ["Zeile eins", "Zeile zwei", "Zeile drei", "Zeile vier", "Zeile fünf"]
    phrases = [
        cla.SungPhrase(0, 1000, 3000, "Something completely unrelated"),
        cla.SungPhrase(1, 4000, 6000, "Another unrelated line"),
    ]
    assert (
        cla.reconstruct_cross_lingual_alignment(
            lyrics_lines,
            phrases,
            {"is_translation_or_same_song": False, "matches": [{"line": 0, "segment": 0, "confidence": 0.9}]},
            duration_ms=20000,
            is_marker_fn=_dummy_is_marker,
            normalize_fn=_dummy_normalize,
            lyric_word_entries_fn=_dummy_word_entries,
            word_timing_cls=_DummyWordTiming,
        )
        is None
    )
    # Only 1 of 5 lines matched (20% < 30%)
    assert (
        cla.reconstruct_cross_lingual_alignment(
            lyrics_lines,
            phrases,
            {"is_translation_or_same_song": True, "matches": [{"line": 0, "segment": 0, "confidence": 0.9}]},
            duration_ms=20000,
            is_marker_fn=_dummy_is_marker,
            normalize_fn=_dummy_normalize,
            lyric_word_entries_fn=_dummy_word_entries,
            word_timing_cls=_DummyWordTiming,
        )
        is None
    )


def test_align_cross_lingual_falls_over_from_openai_to_gemini(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", "bad-token")
    monkeypatch.setenv("GEMINI_API_KEY", "good-gem-key")

    def _fake_post(self, url, **kwargs):
        if "inference.hetzner.com" in url:
            return httpx.Response(429, request=httpx.Request("POST", url))
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "is_translation_or_same_song": True,
                                        "matches": [
                                            {"line": 0, "segment": 0, "confidence": 0.93},
                                            {"line": 1, "segment": 1, "confidence": 0.89},
                                            {"line": 2, "segment": 2, "confidence": 0.90},
                                        ],
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    res = cla.align_cross_lingual(
        ["Der Regen fällt leise", "Ich höre deinen Namen", "Bis die Nacht vergeht"],
        whisper_words=[],
        duration_ms=30000,
        whisper_segments=[
            {"start": 2.0, "end": 5.0, "text": "The rain falls softly"},
            {"start": 6.0, "end": 9.0, "text": "I hear your name"},
            {"start": 10.0, "end": 14.0, "text": "Until the night fades"},
        ],
        written_language="de",
        sung_language="en",
        is_marker_fn=_dummy_is_marker,
        normalize_fn=_dummy_normalize,
        lyric_word_entries_fn=_dummy_word_entries,
        word_timing_cls=_DummyWordTiming,
    )

    assert res is not None
    assert res.quality == "good"
    assert res.backend.startswith("gemini:")
    assert [ts for _, ts in res.lines] == [2000, 6000, 10000]


def test_align_lyrics_to_audio_cross_lingual_pipeline_integration(monkeypatch, tmp_path):
    """Verify align_lyrics_to_audio detects written!=sung language and runs cross-lingual sync."""
    if "dtw" not in sys.modules:
        stub = types.ModuleType("dtw")
        stub.dtw = lambda *a, **k: (_ for _ in ()).throw(ValueError("stub"))
        monkeypatch.setitem(sys.modules, "dtw", stub)

    import app.alignment as alignment

    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", "test-tok")

    german_lyrics = "\n".join(
        [
            "Ich gehe allein durch den Regen",
            "Und ich suche nach dem Licht",
            "Du bist nicht mehr hier bei mir",
            "Doch ich vergesse dich nicht",
        ]
    )
    en_words = [
        {"word": "I", "start": 2.0, "end": 2.2},
        {"word": "walk", "start": 2.2, "end": 2.6},
        {"word": "alone", "start": 2.7, "end": 3.2},
        {"word": "through", "start": 3.3, "end": 3.7},
        {"word": "rain", "start": 3.8, "end": 4.3},
        {"word": "searching", "start": 6.0, "end": 6.6},
        {"word": "for", "start": 6.7, "end": 6.9},
        {"word": "the", "start": 7.0, "end": 7.2},
        {"word": "light", "start": 7.3, "end": 7.9},
        {"word": "you", "start": 10.0, "end": 10.3},
        {"word": "are", "start": 10.4, "end": 10.6},
        {"word": "gone", "start": 10.7, "end": 11.2},
        {"word": "never", "start": 14.0, "end": 14.5},
        {"word": "forget", "start": 14.6, "end": 15.2},
        {"word": "you", "start": 15.3, "end": 15.8},
    ]
    en_segments = [
        {"start": 2.0, "end": 4.3, "text": "I walk alone through rain"},
        {"start": 6.0, "end": 7.9, "text": "Searching for the light"},
        {"start": 10.0, "end": 11.2, "text": "You are gone"},
        {"start": 14.0, "end": 15.8, "text": "Never forget you"},
    ]

    seen_calls = []

    def _fake_transcribe(wav_path, lyrics_text=None, job_id=None, **kwargs):
        seen_calls.append((kwargs.get("pass_name"), kwargs.get("force_auto_language", False)))
        if kwargs.get("force_auto_language"):
            return alignment.TranscriptionPassResult(
                words=en_words,
                detected_language="en",
                language_probability=0.96,
                pass_name=kwargs.get("pass_name", "auto_lang"),
                segments=en_segments,
            )
        # Simulates forced German Whisper producing low-overlap gibberish on English singing
        return alignment.TranscriptionPassResult(
            words=[{"word": "blubb", "start": 2.0, "end": 2.5}, {"word": "quatsch", "start": 6.0, "end": 6.5}],
            detected_language="de",
            language_probability=1.0,
            pass_name=kwargs.get("pass_name", "fast"),
        )

    def _fake_post(self, url, **kwargs):
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "is_translation_or_same_song": True,
                                    "matches": [
                                        {"line": 0, "segment": 0, "confidence": 0.94},
                                        {"line": 1, "segment": 1, "confidence": 0.91},
                                        {"line": 2, "segment": 2, "confidence": 0.88},
                                        {"line": 3, "segment": 3, "confidence": 0.93},
                                    ],
                                }
                            )
                        }
                    }
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(alignment, "_convert_to_wav", lambda *a, **k: str(tmp_path / "audio.wav"))
    monkeypatch.setattr(alignment, "_get_audio_duration_ms", lambda _p: 20_000)
    monkeypatch.setattr(alignment, "_create_vocal_focus_wav", lambda *a, **k: None)
    monkeypatch.setattr(alignment, "_transcribe_with_word_timestamps", _fake_transcribe)
    monkeypatch.setattr(httpx.Client, "post", _fake_post)

    result = alignment.align_lyrics_to_audio("song.mp3", german_lyrics, str(tmp_path))

    assert ("auto_lang", True) in seen_calls
    assert result.quality == "good"
    assert result.report["cross_lingual"] is True
    assert result.report["lyrics_mismatch"] is False
    assert result.report["written_language"] == "de"
    assert result.report["sung_language"] == "en"
    # Written German lyrics are preserved verbatim with English sung timestamps
    assert result.lines == [
        ("Ich gehe allein durch den Regen", 2000),
        ("Und ich suche nach dem Licht", 6000),
        ("Du bist nicht mehr hier bei mir", 10000),
        ("Doch ich vergesse dich nicht", 14000),
    ]

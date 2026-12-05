from types import SimpleNamespace

import httpx
import numpy as np
import soundfile as sf

import app.alignment as alignment
import app.gemini_audio_rescue as rescue_mod
import app.vocal_separator as vocal_sep


def _make_wav(tmp_path, name="vocals.wav", duration_sec=12.0, amp=0.15):
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    audio = (amp * np.sin(2.0 * np.pi * 260.0 * t)).astype(np.float32)
    path = tmp_path / name
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return str(path)


def test_gemini_rescue_disabled_when_api_key_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    wav = _make_wav(tmp_path)
    spans = [rescue_mod.LowConfidenceSpan(span_id=0, start=2.0, end=5.0, draft_text="garbled")]
    assert rescue_mod.is_gemini_rescue_enabled() is False
    assert rescue_mod.rescue_low_confidence_spans(wav, spans) == {}


def test_gemini_rescue_skips_pure_silence_without_calling_api(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test")
    monkeypatch.setenv("ENABLE_GEMINI_AUDIO_RESCUE", "true")
    wav = _make_wav(tmp_path, amp=0.0)

    called = {"count": 0}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            called["count"] += 1
            raise AssertionError("Should not call Gemini API for silent slice")

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    spans = [rescue_mod.LowConfidenceSpan(span_id=1, start=3.0, end=6.0, draft_text="noise")]
    assert rescue_mod.rescue_low_confidence_spans(wav, spans) == {}
    assert called["count"] == 0


def test_gemini_rescue_sends_thinking_low_and_strips_thought_parts(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")
    monkeypatch.setenv("GEMINI_RESCUE_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("ENABLE_GEMINI_AUDIO_RESCUE", "true")
    wav = _make_wav(tmp_path)

    captured = {}

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Listening carefully to the raspy chorus...", "thought": True},
                                {"text": "Screaming through the neon rain"},
                            ]
                        }
                    }
                ]
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    spans = [
        rescue_mod.LowConfidenceSpan(
            span_id=2,
            start=4.0,
            end=7.0,
            draft_text="streaming to the knee on reign",
            prev_line="Lights are fading out tonight",
            next_line="We never look back again",
            avg_logprob=-1.6,
        )
    ]
    rescued = rescue_mod.rescue_low_confidence_spans(wav, spans, detected_language="en", job_id="job-gem-1")
    assert rescued == {2: "Screaming through the neon rain"}
    assert captured["url"].endswith("/models/gemini-3.8-flash:generateContent")
    assert captured["headers"]["x-goog-api-key"] == "AIza_test_key"
    assert captured["json"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    parts = captured["json"]["contents"][0]["parts"]
    assert parts[1]["inline_data"]["mime_type"] == "audio/wav"
    assert len(parts[1]["inline_data"]["data"]) > 100


def test_gemini_rescue_stops_immediately_on_429(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")
    monkeypatch.setenv("ENABLE_GEMINI_AUDIO_RESCUE", "true")
    wav = _make_wav(tmp_path, duration_sec=25.0)

    calls = {"count": 0}

    class _RateLimitResponse:
        status_code = 429

        def raise_for_status(self):
            raise AssertionError("429 should short-circuit")

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            calls["count"] += 1
            return _RateLimitResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    spans = [
        rescue_mod.LowConfidenceSpan(span_id=1, start=1.0, end=4.0, draft_text="a"),
        rescue_mod.LowConfidenceSpan(span_id=2, start=10.0, end=13.0, draft_text="b"),
        rescue_mod.LowConfidenceSpan(span_id=3, start=18.0, end=21.0, draft_text="c"),
    ]
    assert rescue_mod.rescue_low_confidence_spans(wav, spans) == {}
    assert calls["count"] == 1


def test_gemini_rescue_rejects_refusal_and_none_sentinel():
    assert rescue_mod._clean_and_validate_rescue("NONE") is None
    assert rescue_mod._clean_and_validate_rescue("[Instrumental]") is None
    assert rescue_mod._clean_and_validate_rescue("♪ ♫") is None
    assert rescue_mod._clean_and_validate_rescue("I'm sorry, I cannot transcribe explicit lyrics.") is None
    assert rescue_mod._clean_and_validate_rescue("[Chorus]\nHold onto the fire") == "Hold onto the fire"


def test_transcribe_pipeline_uses_groq_and_splices_gemini_rescue_and_strips_music_notes(monkeypatch, tmp_path):
    wav = _make_wav(tmp_path, name="audio_vocals_sep.wav", duration_sec=15.0)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.setattr(vocal_sep, "separate_vocals_to_wav", lambda src, dst, job_id=None: wav)
    monkeypatch.setattr(vocal_sep, "assess_vocal_presence", lambda path: (True, 0.15, 0.8))
    monkeypatch.setattr(vocal_sep, "prepare_vocals_for_transcription", lambda src, dst, job_id=None: src)

    # Local Whisper should NOT even be loaded when Groq succeeds.
    monkeypatch.setattr(
        alignment,
        "_get_model",
        lambda: (_ for _ in ()).throw(AssertionError("Local Whisper should not run when Groq succeeds")),
    )

    fake_groq_segments = [
        SimpleNamespace(start=0.5, end=3.0, text="♪ Line one in the dark ♪", avg_logprob=-0.3, no_speech_prob=0.05, compression_ratio=1.1),
        SimpleNamespace(start=3.5, end=6.5, text="garbled scream", avg_logprob=-1.8, no_speech_prob=0.10, compression_ratio=1.2),
        SimpleNamespace(start=7.0, end=9.5, text="[Music]", avg_logprob=-0.2, no_speech_prob=0.05, compression_ratio=1.0),
        SimpleNamespace(start=10.0, end=13.0, text="Line three till the dawn", avg_logprob=-0.35, no_speech_prob=0.06, compression_ratio=1.1),
    ]
    fake_info = SimpleNamespace(language="en", language_probability=1.0)

    import app.groq_transcriber as groq_mod

    monkeypatch.setattr(groq_mod, "transcribe_with_groq", lambda *a, **kw: (fake_groq_segments, fake_info))
    monkeypatch.setattr(
        rescue_mod,
        "rescue_low_confidence_spans",
        lambda wav_path, spans, detected_language=None, job_id=None: {
            spans[0].span_id: "Rescued second line cleanly"
        },
    )

    result = alignment.transcribe_audio_with_metadata(
        wav,
        str(tmp_path),
        job_id="job-e2e-1",
    )
    assert result.transcription_backend == "groq"
    assert result.gemini_rescued_spans == 1
    assert result.detected_language == "en"
    assert result.text == (
        "Line one in the dark\n"
        "Rescued second line cleanly\n"
        "Line three till the dawn"
    )

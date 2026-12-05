import httpx
import numpy as np
import soundfile as sf

import app.groq_transcriber as groq_mod


def _make_wav(tmp_path, name="vocals.wav", duration_sec=2.0, amp=0.2):
    sr = 16000
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    audio = amp * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)
    path = tmp_path / name
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return str(path)


def test_groq_disabled_when_api_key_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    wav = _make_wav(tmp_path)
    assert groq_mod.is_groq_transcribe_enabled() is False
    assert groq_mod.transcribe_with_groq(wav) is None


def test_groq_respects_disable_flag(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("ENABLE_GROQ_TRANSCRIBE", "false")
    wav = _make_wav(tmp_path)
    assert groq_mod.is_groq_transcribe_enabled() is False
    assert groq_mod.transcribe_with_groq(wav) is None


def test_groq_transcribes_verbose_json_and_normalizes_language(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
    monkeypatch.setenv("ENABLE_GROQ_TRANSCRIBE", "true")
    wav = _make_wav(tmp_path)

    captured = {}

    class _FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "language": "english",
                "text": "Hello world\nInto the night",
                "segments": [
                    {
                        "start": 0.2,
                        "end": 2.4,
                        "text": " Hello world ",
                        "avg_logprob": -0.35,
                        "no_speech_prob": 0.05,
                        "compression_ratio": 1.1,
                    },
                    {
                        "start": 2.6,
                        "end": 5.0,
                        "text": "Into the night",
                        "avg_logprob": -0.42,
                        "no_speech_prob": 0.08,
                        "compression_ratio": 1.2,
                    },
                ],
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, data=None, files=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["data"] = data
            captured["file_keys"] = list((files or {}).keys())
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    result = groq_mod.transcribe_with_groq(wav, language="en", job_id="job-groq-1")
    assert result is not None
    segments, info = result
    assert len(segments) == 2
    assert segments[0].text == "Hello world"
    assert segments[0].avg_logprob == -0.35
    assert info.language == "en"
    assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert captured["headers"]["Authorization"] == "Bearer gsk_test_key"
    assert captured["data"]["model"] == "whisper-large-v3"
    assert captured["data"]["response_format"] == "verbose_json"
    assert captured["data"]["language"] == "en"
    assert captured["file_keys"] == ["file"]


def test_groq_fails_open_on_429_rate_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("ENABLE_GROQ_TRANSCRIBE", "true")
    wav = _make_wav(tmp_path)

    class _RateLimitResponse:
        status_code = 429

        def raise_for_status(self):
            raise AssertionError("429 should be handled before raise_for_status")

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, data=None, files=None):
            return _RateLimitResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    assert groq_mod.transcribe_with_groq(wav, job_id="job-429") is None


def test_groq_skips_oversized_file(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("ENABLE_GROQ_TRANSCRIBE", "true")
    monkeypatch.setattr(groq_mod, "MAX_GROQ_FILE_BYTES", 1024)
    wav = _make_wav(tmp_path, duration_sec=1.0)
    assert groq_mod.transcribe_with_groq(wav) is None

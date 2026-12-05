import httpx

import app.lyrics_polisher as polisher


SAMPLE_RAW = (
    "I feel the knight calling my name\n"
    "Walking through the midnight rain\n"
    "I feel the night calling my name\n"
    "Nothing ever stays the same"
)


def test_polisher_disabled_when_ollama_url_unset(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    assert polisher.is_llm_polish_enabled() is False
    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
    assert text == SAMPLE_RAW
    assert polished is False


def test_polisher_respects_disable_flag(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "false")
    assert polisher.is_llm_polish_enabled() is False
    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
    assert text == SAMPLE_RAW
    assert polished is False


def test_polisher_cleans_asr_errors_and_strips_think_and_fences(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "gemma4:31b-cloud")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    captured = {}
    cleaned_expected = (
        "I feel the night calling my name\n"
        "Walking through the midnight rain\n"
        "I feel the night calling my name\n"
        "Nothing ever stays the same"
    )

    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "message": {
                    "content": f"<think>fixing knight -> night</think>\n```\n{cleaned_expected}\n```"
                }
            }

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            captured["url"] = url
            captured["json"] = json
            return _FakeResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en", job_id="job-1")
    assert polished is True
    assert text == cleaned_expected
    assert captured["url"] == "http://host.docker.internal:11434/api/chat"
    assert captured["json"]["model"] == "gemma4:31b-cloud"
    assert captured["json"]["stream"] is False
    assert captured["json"]["think"] is False
    assert captured["json"]["options"]["temperature"] == 0.1


def test_polisher_rejects_refusal_and_falls_back_to_raw(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    class _RefusalResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "I'm sorry, I cannot assist with explicit lyrics."}}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            return _RefusalResponse()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
    assert polished is False
    assert text == SAMPLE_RAW


def test_polisher_rejects_hallucinated_rewrite_or_truncation(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    responses = [
        # Translated / completely rewritten
        "Ich spüre die Nacht ruft meinen Namen\nIch gehe durch den Mitternachtsregen",
        # Truncated to 1 line
        "I feel the night calling my name",
    ]

    class _Resp:
        def __init__(self, content):
            self._content = content

        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": self._content}}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            return _Resp(responses.pop(0))

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    for _ in range(2):
        text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
        assert polished is False
        assert text == SAMPLE_RAW


def test_polisher_fails_open_when_ollama_unreachable(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    class _DownClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, json=None):
            raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "Client", _DownClient)

    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
    assert polished is False
    assert text == SAMPLE_RAW


def test_polisher_supports_hetzner_openai_compatible_endpoint(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("LYRICS_LLM_API_KEY", raising=False)
    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", "htz_test_token")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    captured = {}
    cleaned_expected = (
        "I feel the night calling my name\n"
        "Walking through the midnight rain\n"
        "I feel the night calling my name\n"
        "Nothing ever stays the same"
    )

    class _FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [
                    {
                        "message": {
                            "content": cleaned_expected,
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

    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en", job_id="job-htz-1")
    assert polished is True
    assert text == cleaned_expected
    assert captured["url"] == "https://inference.hetzner.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer htz_test_token"
    assert captured["json"]["model"] == "zai-org/GLM-5.3-Flash"
    assert captured["json"]["temperature"] == 0.1


def test_polisher_falls_back_from_hetzner_to_ollama_on_error(monkeypatch):
    monkeypatch.setenv("HETZNER_INFERENCE_TOKEN", "htz_test_token")
    monkeypatch.setenv("OLLAMA_URL", "http://host.docker.internal:11434")
    monkeypatch.setenv("ENABLE_LYRICS_LLM_POLISH", "true")

    cleaned_expected = (
        "I feel the night calling my name\n"
        "Walking through the midnight rain\n"
        "I feel the night calling my name\n"
        "Nothing ever stays the same"
    )
    urls_called = []

    class _OllamaResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": cleaned_expected}}

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            urls_called.append(url)
            if "inference.hetzner.com" in url:
                raise httpx.ConnectError("Quota exceeded / unreachable")
            return _OllamaResp()

    monkeypatch.setattr(httpx, "Client", _FakeClient)

    text, polished = polisher.polish_transcribed_lyrics(SAMPLE_RAW, detected_language="en")
    assert polished is True
    assert text == cleaned_expected
    assert len(urls_called) == 2
    assert urls_called[0] == "https://inference.hetzner.com/v1/chat/completions"
    assert urls_called[1] == "http://host.docker.internal:11434/api/chat"

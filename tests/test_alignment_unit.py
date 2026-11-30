"""Unit tests for alignment helpers that do not invoke Whisper."""

import app.alignment as alignment
from app.main import _build_word_sidecar_payload, _word_level_sylt_entries
from app.alignment import _align_lines_to_words, _detect_language_hint, _tokenize


def test_detect_language_hint_khmer_script():
    assert _detect_language_hint("សួស្តី អ្នកសុខសប្បាយទេ") == "km"


def test_detect_language_hint_mixed_languages_returns_none():
    assert _detect_language_hint("the night que la vida") is None


def test_tokenize_handles_mixed_script_text():
    tokens = _tokenize("Hello—世界 สวัสดี")
    assert "Hello" in tokens
    assert "世" in tokens and "界" in tokens
    assert "สวัสดี" in tokens


def test_tokenize_keeps_hangul_words_grouped():
    assert _tokenize("안녕 세상") == ["안녕", "세상"]


def test_align_lines_to_words_returns_word_timings():
    result = _align_lines_to_words(
        ["Hello world"],
        [
            {"word": "hello", "start": 0.5, "end": 0.8},
            {"word": "world", "start": 0.9, "end": 1.2},
        ],
    )

    assert result.lines[0][1] == 500
    assert len(result.word_timings) == 2
    assert result.word_timings[0].word.lower() == "hello"
    assert result.word_timings[0].matched is True


def test_align_lyrics_to_audio_fallback_builds_proportional_word_timings(monkeypatch, tmp_path):
    lyrics_text = "\n".join(f"line {idx} words" for idx in range(7))

    monkeypatch.setattr(alignment, "_convert_to_wav", lambda *args, **kwargs: str(tmp_path / "audio.wav"))
    monkeypatch.setattr(alignment, "_get_audio_duration_ms", lambda _path: 70_000)
    monkeypatch.setattr(alignment, "_create_vocal_focus_wav", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        alignment,
        "_transcribe_with_word_timestamps",
        lambda *args, **kwargs: alignment.TranscriptionPassResult(
            words=[{"word": "line", "start": 0.1, "end": 0.2}],
            detected_language="en",
            language_probability=0.99,
            pass_name=kwargs.get("pass_name", "fast"),
        ),
    )
    monkeypatch.setattr(
        alignment,
        "_align_lines_to_words",
        lambda lyrics_lines, whisper_words: alignment.StructuredAlignment(
            lines=[(line, 100) for line in lyrics_lines],
            word_timings=[],
        ),
    )
    monkeypatch.setattr(
        alignment,
        "_align_lines_progressive",
        lambda lyrics_lines, whisper_words: alignment.StructuredAlignment(
            lines=[(line, 100) for line in lyrics_lines],
            word_timings=[],
        ),
    )

    result = alignment.align_lyrics_to_audio(
        "track.mp3",
        lyrics_text,
        str(tmp_path),
        timestamp_mode="word",
    )

    assert result.quality == "fallback"
    assert result.report["timestamp_mode"] == "word"
    assert result.word_timings
    assert all(timing.matched is False for timing in result.word_timings)
    assert _word_level_sylt_entries(result) == []

    payload = _build_word_sidecar_payload(result)
    assert payload["timestamp_mode"] == "word"
    assert payload["lines"][0]["words"]
    assert payload["lines"][0]["words"][0]["matched"] is False


def test_detect_language_hint_ignores_english_stage_directions_in_german_song():
    lyrics = """[Style: Electro Swing, Fast Beat]
[Intro: The DJ drops the bass and you hear the crowd]
Der Postbote klingelt sturm um acht
Ich hab die Tür noch nicht mal aufgemacht
Und das Paket fliegt durch den Raum"""
    assert _detect_language_hint(lyrics) == "de"


def test_align_lines_to_words_extracts_spoken_quotes_from_marker_lines():
    lines = [
        '[Spoken intro: "Ey verpiss dich mal von meinem Tisch"]',
        "Wein glitzert golden in der Nacht",
    ]
    whisper_words = [
        {"word": "Ey", "start": 0.12, "end": 0.30},
        {"word": "verpiss", "start": 0.32, "end": 0.78},
        {"word": "dich", "start": 0.80, "end": 1.00},
        {"word": "mal", "start": 1.02, "end": 1.20},
        {"word": "von", "start": 1.22, "end": 1.40},
        {"word": "meinem", "start": 1.42, "end": 1.80},
        {"word": "Tisch", "start": 1.82, "end": 2.20},
        {"word": "Wein", "start": 22.82, "end": 23.20},
        {"word": "glitzert", "start": 23.25, "end": 23.80},
        {"word": "golden", "start": 23.85, "end": 24.30},
        {"word": "in", "start": 24.35, "end": 24.50},
        {"word": "der", "start": 24.55, "end": 24.75},
        {"word": "Nacht", "start": 24.80, "end": 25.30},
    ]
    result = _align_lines_to_words(lines, whisper_words)
    assert result.lines[0][1] == 120
    assert result.lines[1][1] == 22820


def test_align_lines_to_words_picks_best_candidate_instead_of_median_across_gap():
    lines = [
        "von meinem Tisch",
        "Wein glitzert",
    ]
    whisper_words = [
        {"word": "von", "start": 1.00, "end": 1.20},
        {"word": "meinem", "start": 1.25, "end": 1.50},
        {"word": "Tisch", "start": 1.55, "end": 1.85},
        {"word": "noise", "start": 5.00, "end": 5.30},
        {"word": "echo", "start": 9.00, "end": 9.30},
        {"word": "Wein", "start": 22.82, "end": 23.20},
        {"word": "glitzert", "start": 23.25, "end": 23.80},
    ]
    result = _align_lines_to_words(lines, whisper_words)
    assert result.lines[1][1] == 22820


def test_build_contiguous_clip_timestamps_and_dedupe():
    clips = alignment._build_contiguous_clip_timestamps(75_000)
    assert clips == [0.0, 30.0, 30.0, 60.0, 60.0, 75.0]

    raw = [
        {"word": "Auge", "start": 10.0, "end": 10.2},
        {"word": "Auge", "start": 10.3, "end": 10.5},
        {"word": "Auge", "start": 10.6, "end": 10.8},
        {"word": "Auge", "start": 10.9, "end": 11.1},
        {"word": "weiter", "start": 11.5, "end": 11.9},
    ]
    deduped = alignment._dedupe_hallucinated_words(raw)
    assert [w["word"] for w in deduped] == ["Auge", "Auge", "weiter"]


def test_align_lines_to_words_rejects_anagram_false_match():
    lines = [
        "Warm intro words",
        "Listen to the night",
    ]
    whisper_words = [
        {"word": "warm", "start": 1.00, "end": 1.30},
        {"word": "intro", "start": 1.35, "end": 1.70},
        {"word": "words", "start": 1.75, "end": 2.10},
        {"word": "silent", "start": 2.50, "end": 2.90},
        {"word": "listen", "start": 12.00, "end": 12.40},
        {"word": "to", "start": 12.45, "end": 12.60},
        {"word": "the", "start": 12.65, "end": 12.80},
        {"word": "night", "start": 12.85, "end": 13.30},
    ]
    result = _align_lines_to_words(lines, whisper_words)
    assert result.lines[0][1] == 1000
    assert result.lines[1][1] == 12000


def test_align_lines_to_words_filters_pre_gap_outlier_word_from_line_timestamp():
    lines = [
        "Ich steh im Regen",
        "Und der Wein glitzert golden",
    ]
    whisper_words = [
        {"word": "Ich", "start": 1.00, "end": 1.20},
        {"word": "steh", "start": 1.25, "end": 1.50},
        {"word": "im", "start": 1.55, "end": 1.75},
        {"word": "Regen", "start": 1.80, "end": 2.20},
        # Whisper missed "Und" after a 20s instrumental gap and starts at "der"
        {"word": "der", "start": 22.82, "end": 23.00},
        {"word": "Wein", "start": 23.05, "end": 23.40},
        {"word": "glitzert", "start": 23.45, "end": 23.95},
        {"word": "golden", "start": 24.00, "end": 24.50},
    ]
    result = _align_lines_to_words(lines, whisper_words)
    assert result.lines[0][1] == 1000
    # Line 1 must anchor right before "der" (~22620ms), NOT back at "Regen" (1800ms)
    assert 22000 <= result.lines[1][1] <= 22820
    line1_words = [wt for wt in result.word_timings if wt.line_index == 1]
    assert line1_words[0].word == "Und"
    assert line1_words[0].matched is False
    assert line1_words[0].start_ms == result.lines[1][1]
    assert line1_words[1].word == "der"
    assert line1_words[1].matched is True
    assert line1_words[1].start_ms == 22820


def test_lyric_word_entries_strips_inline_stage_cues_but_keeps_backing_vocals():
    lines = [
        "[Verse 1] Walking in the rain (x2)",
        "Chorus: We shine (oh yeah) [Guitar Solo]",
    ]
    entries = alignment._lyric_word_entries(lines)
    words_line0 = [e["normalized"] for e in entries if e["line_index"] == 0]
    words_line1 = [e["normalized"] for e in entries if e["line_index"] == 1]
    assert words_line0 == ["walking", "in", "the", "rain"]
    assert words_line1 == ["we", "shine", "oh", "yeah"]


def test_align_lines_to_words_phonetic_normalization_and_midline_interpolation():
    lines = ["Yeah we loooove MysteryToken walkin' home"]
    whisper_words = [
        {"word": "yeah", "start": 5.00, "end": 5.30},
        {"word": "we", "start": 5.35, "end": 5.55},
        {"word": "love", "start": 5.60, "end": 6.00},
        {"word": "walking", "start": 6.80, "end": 7.20},
        {"word": "home", "start": 7.25, "end": 7.70},
    ]
    result = _align_lines_to_words(lines, whisper_words)
    wt_by_word = {wt.word: wt for wt in result.word_timings}
    assert wt_by_word["loooove"].matched is True
    assert wt_by_word["walkin'"].matched is True
    assert wt_by_word["MysteryToken"].matched is False
    assert 6000 <= wt_by_word["MysteryToken"].start_ms <= 6800
    assert wt_by_word["MysteryToken"].start_ms < wt_by_word["MysteryToken"].end_ms


def test_align_lines_progressive_recovers_from_unmappable_line_without_jumping_cursor():
    lines = [
        "walking down the lonely street",
        "completely unmappable phantom lyric line",
        "shining bright under the moon",
    ]
    whisper_words = [
        {"word": "walking", "start": 2.0, "end": 2.4},
        {"word": "down", "start": 2.5, "end": 2.8},
        {"word": "the", "start": 2.9, "end": 3.1},
        {"word": "lonely", "start": 3.2, "end": 3.6},
        {"word": "street", "start": 3.7, "end": 4.1},
        {"word": "shining", "start": 8.0, "end": 8.4},
        {"word": "bright", "start": 8.5, "end": 8.9},
        {"word": "under", "start": 9.0, "end": 9.3},
        {"word": "the", "start": 9.4, "end": 9.6},
        {"word": "moon", "start": 9.7, "end": 10.2},
        # Distant noise near the end of the song that shares a slight character overlap
        {"word": "phantom", "start": 120.0, "end": 120.5},
    ]
    result = alignment._align_lines_progressive(lines, whisper_words)
    assert result.lines[0][1] == 2000
    # Line 1 was unmappable locally and must be interpolated between Line 0 (4.1s) and Line 2 (8.0s)
    assert 4100 <= result.lines[1][1] < 8000
    # Line 2 must still match at 8000ms instead of being pushed past 120000ms
    assert result.lines[2][1] == 8000


def test_transcribe_audio_with_metadata_uses_neural_vocal_sep_multilingual_and_guards(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import app.vocal_separator as vocal_separator

    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    calls = []

    class _FakeModel:
        def transcribe(self, audio_path, **kwargs):
            calls.append((audio_path, kwargs))
            segments = [
                SimpleNamespace(text="Je marche dans la nuit"),
                SimpleNamespace(text="Chaque sourire et sabotage"),
                SimpleNamespace(text="Hold me closer now"),
            ]
            info = SimpleNamespace(language="fr", language_probability=0.87)
            return segments, info

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (True, 0.12, 0.45))
    monkeypatch.setattr(alignment, "_get_audio_duration_ms", lambda _p: 90_000)
    monkeypatch.setattr(alignment, "_get_model", lambda: _FakeModel())

    result = alignment.transcribe_audio_with_metadata("song.mp3", str(tmp_path))

    assert len(calls) == 1
    audio_used, kwargs = calls[0]
    assert audio_used == sep_path
    assert kwargs["language"] is None
    assert kwargs["multilingual"] is True
    assert kwargs["language_detection_segments"] == 4
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["temperature"] == (0.0, 0.2, 0.4)
    assert kwargs["repetition_penalty"] == 1.0
    assert kwargs["no_repeat_ngram_size"] == 0
    assert kwargs["vad_filter"] is False
    assert kwargs["clip_timestamps"] == [0.0, 30.0, 30.0, 60.0, 60.0, 90.0]
    assert result.text == "Je marche dans la nuit\nChaque sourire et sabotage\nHold me closer now"
    assert result.detected_language == "fr"
    assert result.language_probability == 0.87
    assert result.multilingual is True
    assert result.used_vocal_focus is True


def test_transcribe_audio_with_metadata_explicit_language_and_sparse_fullmix_fallback(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import app.vocal_separator as vocal_separator

    wav_path = str(tmp_path / "audio.wav")
    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    calls = []

    class _FakeModel:
        def transcribe(self, audio_path, **kwargs):
            calls.append((audio_path, kwargs))
            if len(calls) == 1:
                return [SimpleNamespace(text="Intro")], SimpleNamespace(language="en", language_probability=0.4)
            return [
                SimpleNamespace(text="Sous la lune"),
                SimpleNamespace(text="Dans la nuit"),
            ], SimpleNamespace(language="fr", language_probability=0.92)

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (True, 0.08, 0.30))
    monkeypatch.setattr(alignment, "_convert_to_wav", lambda *a, **kw: wav_path)
    monkeypatch.setattr(alignment, "_get_model", lambda: _FakeModel())

    result = alignment.transcribe_audio_with_metadata("song.mp3", str(tmp_path), language=" FR ")

    assert len(calls) == 2
    assert calls[0][0] == sep_path
    assert calls[0][1]["language"] == "fr"
    assert calls[0][1]["multilingual"] is False
    assert calls[0][1]["vad_filter"] is False
    assert calls[1][0] == wav_path
    assert calls[1][1]["vad_filter"] is False
    assert result.text == "Sous la lune\nDans la nuit"
    assert result.detected_language == "fr"
    assert result.multilingual is False
    assert result.used_vocal_focus is False


def test_vocal_separator_respects_disable_env_flag(monkeypatch, tmp_path):
    import app.vocal_separator as vocal_separator

    monkeypatch.setenv("ENABLE_VOCAL_SEPARATION", "false")
    assert vocal_separator.is_vocal_separation_enabled() is False
    assert vocal_separator.separate_vocals_to_wav("song.mp3", str(tmp_path / "v.wav")) is None


def test_is_placeholder_lyrics_detects_instrumental_and_keeps_real_lyrics():
    assert alignment.is_placeholder_lyrics("instrumental") is True
    assert alignment.is_placeholder_lyrics("  [Instrumental]  ") is True
    assert alignment.is_placeholder_lyrics("(No lyrics)") is True
    assert alignment.is_placeholder_lyrics("N/A") is True
    assert alignment.is_placeholder_lyrics("Walking down the midnight street") is False


def test_build_candidate_result_flags_lyrics_mismatch_and_audio_nsfw_on_fake_instrumental():
    # User wrote "instrumental" to bypass text NSFW filter, but audio has explicit sung lyrics.
    sung_words = [
        "yeah", "every", "single", "night", "we", "scream", "fuck", "this",
        "city", "burn", "it", "down", "motherfucker", "feel", "the", "bass",
    ]
    whisper_words = [
        {"word": w, "start": i * 0.5, "end": i * 0.5 + 0.4}
        for i, w in enumerate(sung_words)
    ]

    result = alignment._build_candidate_result(
        ["instrumental"],
        whisper_words,
        duration_ms=30_000,
        detected_language="en",
        language_probability=0.95,
        transcription_pass="fast",
    )

    assert result.quality == "fallback"
    assert result.report["lyrics_mismatch"] is True
    assert result.report["audio_content_rating"]["rating"] == "explicit"
    assert "profanity" in result.report["audio_content_rating"]["categories"]


def test_transcribe_audio_skips_whisper_on_silent_instrumental_vocals(monkeypatch, tmp_path):
    import app.vocal_separator as vocal_separator

    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    whisper_called = False

    class _FailIfCalledModel:
        def transcribe(self, *args, **kwargs):
            nonlocal whisper_called
            whisper_called = True
            return [], None

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (False, 0.00045, 0.0))
    monkeypatch.setattr(alignment, "_get_model", lambda: _FailIfCalledModel())

    result = alignment.transcribe_audio_with_metadata("starlight_instrumental.mp3", str(tmp_path))
    assert result.text == ""
    assert result.detected_language is None
    assert whisper_called is False


def test_transcribe_audio_filters_high_no_speech_prob_hallucinations(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import app.vocal_separator as vocal_separator

    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    wav_path = str(tmp_path / "audio.wav")

    class _HallucinatingModel:
        def transcribe(self, *args, **kwargs):
            segments = [
                SimpleNamespace(text="ლნალ", no_speech_prob=0.85, avg_logprob=-0.99, compression_ratio=0.57),
                SimpleNamespace(text="ყპ", no_speech_prob=0.84, avg_logprob=-1.40, compression_ratio=0.50),
            ]
            return segments, SimpleNamespace(language="ka", language_probability=0.55)

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (True, 0.02, 0.05))
    monkeypatch.setattr(alignment, "_convert_to_wav", lambda *a, **kw: wav_path)
    monkeypatch.setattr(alignment, "_get_model", lambda: _HallucinatingModel())

    result = alignment.transcribe_audio_with_metadata("noisy.mp3", str(tmp_path))
    assert result.text == ""


def test_transcribe_audio_discards_single_word_phantom_hallucination(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import app.vocal_separator as vocal_separator

    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    wav_path = str(tmp_path / "audio.wav")

    class _SingleWordModel:
        def transcribe(self, *args, **kwargs):
            return [SimpleNamespace(text="you", no_speech_prob=0.3, avg_logprob=-0.5, compression_ratio=1.0)], SimpleNamespace(language="en", language_probability=0.9)

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (True, 0.02, 0.05))
    monkeypatch.setattr(alignment, "_convert_to_wav", lambda *a, **kw: wav_path)
    monkeypatch.setattr(alignment, "_get_model", lambda: _SingleWordModel())

    result = alignment.transcribe_audio_with_metadata("upbeat_bg.mp3", str(tmp_path))
    assert result.text == ""
    assert result.detected_language is None


def test_filter_whisper_phantom_lines_strips_castingwords_and_thank_you_loops():
    # Observed real-world instrumental bleed hallucinations across 30s windows:
    assert alignment._filter_whisper_phantom_lines(
        ["Transcription by CastingWords", "Thank you.", "Thank you.", "Thank you."]
    ) == []
    assert alignment._filter_whisper_phantom_lines(
        ["Thank you.", "Thank you.", "Amém.", "Thank you.", "Thank you."]
    ) == ["Amém."]
    # Repeated short non-lyric loop across windows:
    assert alignment._filter_whisper_phantom_lines(
        ["Amém.", "Amém.", "Amém.", "Amém."]
    ) == []
    # Real lyrics must stay intact:
    real = ["Oh, oh, oh", "Fuck all the haters", "The hypocrites and liars"]
    assert alignment._filter_whisper_phantom_lines(real) == real


def test_prepare_vocals_for_transcription_lifts_quiet_singing_and_keeps_silence_quiet(tmp_path):
    import numpy as np
    import soundfile as sf
    import app.vocal_separator as vocal_separator

    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    # 1s silence + 1s quiet 440Hz vocal + 1s louder 440Hz vocal
    audio = np.zeros(sr * 3, dtype=np.float32)
    audio[sr : 2 * sr] = 0.03 * np.sin(2 * np.pi * 440.0 * t[:sr])
    audio[2 * sr : 3 * sr] = 0.25 * np.sin(2 * np.pi * 440.0 * t[:sr])

    in_wav = str(tmp_path / "raw_vocals.wav")
    out_wav = str(tmp_path / "cond_vocals.wav")
    sf.write(in_wav, audio, sr, subtype="PCM_16")

    result_path = vocal_separator.prepare_vocals_for_transcription(in_wav, out_wav)
    assert result_path == out_wav

    cond, out_sr = sf.read(out_wav, dtype="float32")
    assert out_sr == sr
    silence_rms = float(np.sqrt(np.mean(cond[: int(0.8 * sr)] ** 2)))
    quiet_rms_in = float(np.sqrt(np.mean(audio[int(1.2 * sr) : int(1.8 * sr)] ** 2)))
    quiet_rms_out = float(np.sqrt(np.mean(cond[int(1.2 * sr) : int(1.8 * sr)] ** 2)))
    peak_out = float(np.max(np.abs(cond)))

    assert silence_rms < 0.005
    assert quiet_rms_out > quiet_rms_in * 2.5
    assert 0.85 <= peak_out <= 0.95


def test_build_pause_aware_clip_timestamps_cuts_at_vocal_pause(tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 16000
    duration_sec = 45
    t = np.arange(sr * duration_sec, dtype=np.float32) / sr
    # Continuous singing across 0..45s EXCEPT a clear 1.5s vocal pause at 21.0s..22.5s
    audio = 0.2 * np.sin(2 * np.pi * 330.0 * t)
    audio[int(21.0 * sr) : int(22.5 * sr)] = 0.0

    wav_path = str(tmp_path / "vocals_45s.wav")
    sf.write(wav_path, audio, sr, subtype="PCM_16")

    clips = alignment._build_pause_aware_clip_timestamps(wav_path, duration_sec * 1000)
    assert clips is not None
    assert len(clips) == 4
    assert clips[0] == 0.0
    assert 20.8 <= clips[1] <= 22.7
    assert clips[2] == clips[1]
    assert clips[3] == 45.0


def test_transcribe_audio_locks_high_confidence_language_and_keeps_ambiguous_multilingual(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import numpy as np
    import soundfile as sf
    import app.vocal_separator as vocal_separator

    sr = 16000
    t = np.arange(sr * 40, dtype=np.float32) / sr
    # 10s silent intro + 30s active singing so language probe picks vocal-active blocks
    audio = np.zeros(sr * 40, dtype=np.float32)
    audio[10 * sr :] = 0.2 * np.sin(2 * np.pi * 300.0 * t[10 * sr :])
    sep_path = str(tmp_path / "audio_vocals_sep.wav")
    sf.write(sep_path, audio, sr, subtype="PCM_16")

    calls = []
    probe_samples = []

    class _ProbingModel:
        def __init__(self, prob):
            self._prob = prob

        def detect_language(self, sample):
            probe_samples.append(sample)
            return "de", self._prob, [("de", self._prob), ("en", 1.0 - self._prob)]

        def transcribe(self, audio_path, **kwargs):
            calls.append((audio_path, kwargs))
            return [
                SimpleNamespace(text="Ich geh durch die Nacht"),
                SimpleNamespace(text="Und die Stadt schläft nicht"),
                SimpleNamespace(text="Bis der Morgen bricht"),
            ], SimpleNamespace(language=kwargs["language"] or "de", language_probability=self._prob)

    monkeypatch.setattr(vocal_separator, "separate_vocals_to_wav", lambda *a, **kw: sep_path)
    monkeypatch.setattr(vocal_separator, "assess_vocal_presence", lambda _p: (True, 0.14, 0.70))
    monkeypatch.setattr(alignment, "_get_audio_duration_ms", lambda _p: 40_000)

    # Case 1: High confidence (0.94) -> language locked to 'de', multilingual=False
    monkeypatch.setattr(alignment, "_get_model", lambda: _ProbingModel(0.94))
    res_locked = alignment.transcribe_audio_with_metadata("song.mp3", str(tmp_path))
    assert len(probe_samples) == 1
    # Probed sample must have picked the 3 vocal-active blocks (30s) and skipped the 10s silent intro
    assert float(np.sqrt(np.mean(probe_samples[0] ** 2))) > 0.1
    assert calls[-1][1]["language"] == "de"
    assert calls[-1][1]["multilingual"] is False
    assert res_locked.detected_language == "de"
    assert res_locked.multilingual is False

    # Case 2: Low confidence (0.55, bilingual) -> language stays None, multilingual=True
    monkeypatch.setattr(alignment, "_get_model", lambda: _ProbingModel(0.55))
    res_multi = alignment.transcribe_audio_with_metadata("song.mp3", str(tmp_path))
    assert calls[-1][1]["language"] is None
    assert calls[-1][1]["multilingual"] is True
    assert res_multi.multilingual is True





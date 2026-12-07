"""Unit tests for multi-tier AI watermark and provenance detection."""

import os
import tempfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app import watermark_detector
from app.watermark_detector import (
    _compute_spectttra_mel,
    _extract_fakeprint,
    _find_fakeprint_model_path,
    _find_neural_model_path,
    _scan_c2pa_bytes,
    detect_ai_provenance,
)


class TestWatermarkDetector:
    def test_missing_file_handles_gracefully(self):
        res = detect_ai_provenance("/nonexistent/file.mp3")
        assert res["is_synthetic"] is False
        assert res["confidence"] == 0.0
        assert res["detected_source"] is None
        assert res["signals"]["metadata_marker"] is False
        assert res["signals"]["c2pa_marker"] is False
        assert res["signals"]["neural_ran"] is False

    def test_c2pa_marker_detection(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"\x00\x00\x00\x20jumb" + b"urn:c2pa:trainedAlgorithmicMedia" + b"\x00" * 64)
            tmp_path = f.name
        try:
            assert _scan_c2pa_bytes(tmp_path) is True
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("", 320, 30.0)), \
                 patch.object(watermark_detector, "_select_peak_rms_window", side_effect=RuntimeError("skip dsp")):
                res = detect_ai_provenance(tmp_path)
                assert res["is_synthetic"] is True
                assert res["confidence"] >= 0.95
                assert res["signals"]["c2pa_marker"] is True
                assert res["signals"]["metadata_marker"] is True
        finally:
            os.unlink(tmp_path)

    def test_expanded_generator_regex_and_lyrics_tags(self):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"ID3" + b"\x00" * 64)
            tmp_path = f.name
        try:
            # Newer generator (Riffusion)
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("Generated with Riffusion", 320, 120.0)), \
                 patch.object(watermark_detector, "_select_peak_rms_window", side_effect=RuntimeError("skip dsp")):
                res = detect_ai_provenance(tmp_path)
                assert res["is_synthetic"] is True
                assert res["detected_source"] == "generic_ai"
                assert res["confidence"] >= 0.95

            # Lyrics section tags alone should NOT cross 0.50 threshold
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("[Verse 1] hello [Chorus] world", 320, 120.0)), \
                 patch.object(watermark_detector, "_select_peak_rms_window", side_effect=RuntimeError("skip dsp")), \
                 patch.object(watermark_detector, "_run_neural_spectttra", return_value=None):
                res = detect_ai_provenance(tmp_path)
                assert res["is_synthetic"] is False
                assert res["signals"]["lyrics_structure_tags"] is True
                assert 0.15 <= res["confidence"] <= 0.35
        finally:
            os.unlink(tmp_path)

    def test_low_bitrate_masks_brickwall_cutoff(self):
        # Broadband signal band-limited to < 15 kHz (realistic audio with sharp brickwall cutoff)
        sr = 44100
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(sr * 3).astype(np.float64)
        spec = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(len(noise), d=1.0 / sr)
        spec[freqs > 15000.0] = 0.0
        bandlimited = np.fft.irfft(spec, n=len(noise)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"\x00" * 64)
            tmp_path = f.name
        try:
            # 128 kbps -> low bitrate masks brickwall, does NOT stamp generic_ai
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("", 128, 120.0)), \
                 patch.object(watermark_detector, "_run_neural_spectttra", return_value=None):
                res_low = detect_ai_provenance(tmp_path, y=bandlimited, sr=sr)
                assert res_low["signals"]["low_bitrate_masked"] is True
                assert res_low["signals"]["ultrasonic_anomaly"] is False
                assert res_low["is_synthetic"] is False

            # 320 kbps -> brickwall triggers generic_ai (0.65)
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("", 320, 120.0)), \
                 patch.object(watermark_detector, "_run_neural_spectttra", return_value=None):
                res_high = detect_ai_provenance(tmp_path, y=bandlimited, sr=sr)
                assert res_high["signals"]["low_bitrate_masked"] is False
                assert res_high["signals"]["ultrasonic_anomaly"] is True
                assert res_high["is_synthetic"] is True
                assert res_high["detected_source"] == "generic_ai"
        finally:
            os.unlink(tmp_path)

    def test_tier3_neural_fallback_triggers_when_heuristics_inconclusive(self):
        sr = 44100
        rng = np.random.default_rng(42)
        white_noise = (0.1 * rng.standard_normal(sr * 3)).astype(np.float32)

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(b"\x00" * 64)
            tmp_path = f.name
        try:
            with patch.object(watermark_detector, "_read_container_metadata", return_value=("", 320, 120.0)), \
                 patch.object(watermark_detector, "_run_neural_spectttra", return_value=0.88) as mock_neural:
                res = detect_ai_provenance(tmp_path, y=white_noise, sr=sr)
                mock_neural.assert_called_once()
                assert res["is_synthetic"] is True
                assert res["detected_source"] == "neural_ai"
                assert res["confidence"] == 0.88
                assert res["signals"]["neural_ran"] is True
                assert res["signals"]["neural_score"] == 0.88
        finally:
            os.unlink(tmp_path)

    def test_spectttra_mel_shape_and_onnx_smoke(self):
        y_16k = np.zeros(80000, dtype=np.float32)
        mel_120s = _compute_spectttra_mel(y_16k, target_sec=120.0)
        assert mel_120s.shape == (1, 1, 128, 3751)
        assert mel_120s.dtype == np.float32

        mel_5s = _compute_spectttra_mel(y_16k, target_sec=5.0)
        assert mel_5s.shape == (1, 1, 128, 157)
        assert mel_5s.dtype == np.float32

        model_path = _find_neural_model_path()
        if model_path is None:
            pytest.skip("sonics_spectttra ONNX model not present")

        # Smoke-test real ONNX CPU inference
        res = detect_ai_provenance("/nonexistent.mp3", y=y_16k, sr=16000, force_neural=True)
        assert res["signals"]["neural_ran"] is True
        assert res["signals"]["neural_model"] == model_path.stem
        assert 0.0 <= res["signals"]["neural_score"] <= 1.0

    def test_find_neural_model_prefers_120s_int8_and_bundled_dir(self, tmp_path):
        default_dir = tmp_path / "models"
        bundled_dir = tmp_path / "bundled_models"
        local_dir = tmp_path / "local_models"
        default_dir.mkdir()
        bundled_dir.mkdir()
        local_dir.mkdir()

        # Even if an old 5s model sits in /app/models (persistent volume), 120s_int8 in /app/bundled_models wins
        (default_dir / "sonics_spectttra_5s.onnx").write_bytes(b"old5s")
        expected = bundled_dir / "sonics_spectttra_120s_int8.onnx"
        expected.write_bytes(b"new120s")

        with patch.object(watermark_detector, "DEFAULT_MODEL_DIR", default_dir), \
             patch.object(watermark_detector, "BUNDLED_MODEL_DIR", bundled_dir), \
             patch.object(watermark_detector, "LOCAL_MODEL_DIR", local_dir), \
             patch.dict(os.environ, {"SONICS_ONNX_MODEL_PATH": ""}, clear=False):
            found = _find_neural_model_path()
            assert found == expected

    def test_fakeprint_guards_and_fallback(self):
        # Silence and <5s clips must be skipped (never trigger positive bias)
        assert _extract_fakeprint(np.zeros(16000 * 10, dtype=np.float32)) is None
        rng = np.random.default_rng(123)
        assert _extract_fakeprint((0.1 * rng.standard_normal(16000 * 3)).astype(np.float32)) is None

        # Broadband 10s audio extracts a valid (1, 3585) feature vector
        noise = (0.1 * rng.standard_normal(16000 * 10)).astype(np.float32)
        fp = _extract_fakeprint(noise)
        assert fp is not None
        assert fp.shape == (1, 3585)
        assert fp.dtype == np.float32

        # Fallback: SpecTTTra below threshold, Fakeprint >= 0.85 -> flagged synthetic
        noise_44k = (0.1 * rng.standard_normal(44100 * 10)).astype(np.float32)
        with patch.object(watermark_detector, "_run_neural_spectttra", return_value=0.15), \
             patch.object(watermark_detector, "_run_fakeprint_detector", return_value=0.99):
            res = detect_ai_provenance("/nonexistent.mp3", y=noise_44k, sr=44100)
            assert res["is_synthetic"] is True
            assert res["detected_source"] == "neural_ai"
            assert res["confidence"] == 0.99
            assert res["signals"]["fakeprint_ran"] is True
            assert res["signals"]["fakeprint_score"] == 0.99

        # Real fakeprint ONNX model smoke test on broadband white noise -> low score (not AI)
        if _find_fakeprint_model_path() is not None:
            score = watermark_detector._run_fakeprint_detector("/nonexistent.mp3", y_16k=noise)
            assert score is not None
            assert score < 0.50

    def test_suno_track_detection(self):
        test_track = "/tmp/track1.mp3"
        if not os.path.exists(test_track):
            pytest.skip("Test track not present")

        res = detect_ai_provenance(test_track)
        assert res["is_synthetic"] is True
        assert res["confidence"] >= 0.90
        assert res["detected_source"] == "suno"
        assert res["signals"]["metadata_marker"] is True
        assert res["signals"]["spectral_cutoff_khz"] > 0


import numpy as np
import pytest
import soundfile as sf

from backend.app.speech.audio_preprocessing import (
    AudioValidationError,
    validate_audio,
    convert_to_mono,
    resample_audio,
    preprocess_audio,
)


def test_validate_audio_rejects_none():
    with pytest.raises(AudioValidationError):
        validate_audio(None)


def test_validate_audio_rejects_empty_bytes():
    with pytest.raises(AudioValidationError):
        validate_audio(b"")


def test_validate_audio_rejects_unsupported_extension():
    with pytest.raises(AudioValidationError):
        validate_audio(b"fake audio", filename="audio.txt")


def test_validate_audio_rejects_missing_file(tmp_path):
    missing_file = tmp_path / "missing.wav"

    with pytest.raises(AudioValidationError):
        validate_audio(missing_file)


def test_convert_mono_audio():
    stereo = np.array([
        [0.2, 0.4, 0.6],
        [0.4, 0.6, 0.8],
    ], dtype=np.float32)

    mono = convert_to_mono(stereo)

    assert mono.ndim == 1
    assert len(mono) == 3
    assert np.allclose(mono, [0.3, 0.5, 0.7])


def test_mono_audio_remains_mono():
    audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    result = convert_to_mono(audio)

    assert result.ndim == 1
    assert np.array_equal(result, audio)


def test_resample_audio():
    original_rate = 44100
    target_rate = 16000
    duration = 1

    audio = np.zeros(original_rate, dtype=np.float32)

    resampled = resample_audio(
        audio,
        original_rate,
        target_rate,
    )

    assert resampled.dtype == np.float32
    assert abs(len(resampled) - target_rate) <= 1


def test_resample_same_sample_rate():
    audio = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    result = resample_audio(
        audio,
        original_sample_rate=16000,
        target_sample_rate=16000,
    )

    assert np.array_equal(result, audio)


def test_resample_rejects_invalid_sample_rate():
    audio = np.zeros(100, dtype=np.float32)

    with pytest.raises(AudioValidationError):
        resample_audio(audio, original_sample_rate=0)


def test_preprocess_audio_returns_expected_output(tmp_path):
    sample_rate = 44100
    duration = 1

    audio = np.zeros(
        (sample_rate, 2),
        dtype=np.float32,
    )

    audio_path = tmp_path / "sample.wav"

    sf.write(audio_path, audio, sample_rate)

    result = preprocess_audio(audio_path)

    assert result.sample_rate == 16000
    assert result.original_sample_rate == 44100
    assert result.original_channels == 2
    assert result.audio.ndim == 1
    assert result.audio.dtype == np.float32
    assert result.duration == pytest.approx(duration, abs=0.01)


def test_preprocess_audio_rejects_empty_audio(tmp_path):
    audio_path = tmp_path / "empty.wav"

    # Create a valid WAV header with zero audio samples.
    sf.write(
        audio_path,
        np.array([], dtype=np.float32),
        16000,
    )

    with pytest.raises(AudioValidationError):
        preprocess_audio(audio_path)


from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from backend.app.speech.speech_recognition import (
    SpeechRecognizer,
    SpeechRecognitionError,
)


@pytest.fixture
def recognizer():
    instance = SpeechRecognizer(device="cpu")

    # Mock processor
    processor = MagicMock()

    processor.return_value = SimpleNamespace(
        input_features=torch.zeros((1, 80, 3000))
    )

    processor.batch_decode.return_value = [
        "شوفلنا المشوار ده يا حج"
    ]

    # Mock model
    model = MagicMock()

    model.generate.return_value = torch.tensor([[1, 2, 3]])

    instance.processor = processor
    instance.model = model

    return instance


def test_supported_languages():
    assert SpeechRecognizer.SUPPORTED_LANGUAGES == {
        "ar", "en", "auto"
    }


def test_invalid_language_is_rejected(recognizer):
    audio = np.zeros(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        recognizer.transcribe(
            audio,
            sample_rate=16000,
            language="fr",
        )


def test_invalid_sample_rate_is_rejected(recognizer):
    audio = np.zeros(16000, dtype=np.float32)

    with pytest.raises(ValueError):
        recognizer.transcribe(
            audio,
            sample_rate=44100,
            language="ar",
        )


def test_empty_audio_is_rejected(recognizer):
    with pytest.raises(Exception):
        recognizer.transcribe(
            np.array([], dtype=np.float32),
            sample_rate=16000,
            language="ar",
        )


def test_transcribe_arabic_audio(recognizer):
    audio = np.zeros(16000, dtype=np.float32)

    result = recognizer.transcribe(
        audio,
        sample_rate=16000,
        language="ar",
    )

    assert result["success"] is True

    assert result["transcription"] == (
        "شوفلنا المشوار ده يا حج"
    )

    assert result["language"] == "ar"
    assert result["model"] == recognizer.model_id
    assert result["processing_time"] >= 0

    recognizer.model.generate.assert_called_once()


def test_transcribe_english_audio(recognizer):
    audio = np.zeros(16000, dtype=np.float32)

    result = recognizer.transcribe(
        audio,
        sample_rate=16000,
        language="en",
    )

    assert result["success"] is True
    assert result["language"] == "en"


def test_auto_language_mode(recognizer):
    audio = np.zeros(16000, dtype=np.float32)

    result = recognizer.transcribe(
        audio,
        sample_rate=16000,
        language="auto",
    )

    assert result["success"] is True
    assert result["language"] == "auto"


def test_model_is_not_reloaded_if_already_loaded(recognizer):
    recognizer.load_model()

    assert recognizer.model is not None
    assert recognizer.processor is not None


def test_transcribe_file_rejects_long_audio(
    recognizer,
    monkeypatch,
):
    from backend.app.speech import speech_recognition

    processed = SimpleNamespace(
        audio=np.zeros(31 * 16000, dtype=np.float32),
        sample_rate=16000,
        duration=31.0,
        original_sample_rate=16000,
        original_channels=1,
    )

    monkeypatch.setattr(
        speech_recognition,
        "preprocess_audio",
        lambda *args, **kwargs: processed,
    )

    with pytest.raises(Exception):
        recognizer.transcribe_file(
            source="sample.wav",
            language="ar",
        )

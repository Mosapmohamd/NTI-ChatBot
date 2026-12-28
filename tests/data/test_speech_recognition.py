from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from backend.app.speech.speech_recognition import (
    SpeechRecognizer,
    SpeechRecognitionError,
    get_speech_recognizer,
)


class _DummyInputs(dict):
    def to(self, device, dtype=None):
        return self


@pytest.fixture
def recognizer():
    instance = SpeechRecognizer(backend="cohere_asr_v2", device="cpu", local_files_only=False)

    processor = MagicMock()
    processor.apply_transcription_request.return_value = _DummyInputs(
        input_features=torch.zeros((1, 128, 300)),
        attention_mask=torch.ones((1, 300)),
        audio_chunk_index=[0],
    )
    processor.decode.return_value = ["عايز أعرف تفاصيل الـ machine learning track"]

    model = MagicMock()
    model.generate.return_value = torch.tensor([[1, 2, 3]])

    instance.processor = processor
    instance.model = model
    return instance


def test_supported_languages():
    assert SpeechRecognizer.SUPPORTED_LANGUAGES == {"ar", "en", "auto"}


def test_invalid_language_is_rejected(recognizer):
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError):
        recognizer.transcribe(audio, sample_rate=16000, language="fr")


def test_invalid_sample_rate_is_rejected(recognizer):
    audio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(ValueError):
        recognizer.transcribe(audio, sample_rate=44100, language="ar")


def test_empty_audio_is_rejected(recognizer):
    with pytest.raises(Exception):
        recognizer.transcribe(np.array([], dtype=np.float32), sample_rate=16000, language="ar")


def test_transcribe_arabic_and_code_switching(recognizer):
    audio = np.zeros(16000, dtype=np.float32)
    result = recognizer.transcribe(audio, sample_rate=16000, language="ar")

    assert result["success"] is True
    assert result["transcription"] == "عايز أعرف تفاصيل الـ machine learning track"
    assert result["language"] == "ar"
    assert result["effective_language"] == "ar"
    assert result["model"] == recognizer.model_id
    assert result["processing_time"] >= 0
    recognizer.processor.apply_transcription_request.assert_called_once()
    recognizer.model.generate.assert_called_once()


def test_auto_language_uses_ar_for_short_clips_and_none_for_long_clips(recognizer):
    short_audio = np.zeros(2 * 16000, dtype=np.float32)
    res_short = recognizer.transcribe(short_audio, sample_rate=16000, language="auto")
    assert res_short["effective_language"] == "ar"

    long_audio = np.zeros(5 * 16000, dtype=np.float32)
    res_long = recognizer.transcribe(long_audio, sample_rate=16000, language="auto")
    assert res_long["effective_language"] == "auto"


def test_model_is_not_reloaded_if_already_loaded(recognizer):
    before = recognizer.model
    recognizer.load_model()
    assert recognizer.model is before
    assert recognizer.processor is not None


def test_missing_local_model_raises_when_local_only(tmp_path):
    rec = SpeechRecognizer(model_path=tmp_path / "missing_model", device="cpu", local_files_only=True)
    with pytest.raises(SpeechRecognitionError, match="Local STT model not found"):
        rec.load_model()


def test_transcribe_ct2_whisper_backend(monkeypatch):
    import sys

    dummy_ct2 = SimpleNamespace(
        StorageView=SimpleNamespace(from_array=lambda arr: arr),
    )
    monkeypatch.setitem(sys.modules, "ctranslate2", dummy_ct2)

    rec = SpeechRecognizer(backend="ct2_whisper", device="cpu", local_files_only=False)
    rec.feature_extractor = lambda wav, sampling_rate, return_tensors: {
        "input_features": np.zeros((1, 80, 3000), dtype=np.float32)
    }
    rec.tokenizer = SimpleNamespace(
        convert_tokens_to_string=lambda toks: "".join(toks),
        decode=lambda ids, skip_special_tokens=True: "",
    )
    rec.model = MagicMock()
    rec.model.generate.return_value = [
        SimpleNamespace(sequences=[["<|ar|>", "عايز أقدم في NTI"]], sequences_ids=[[1, 2]])
    ]

    result = rec.transcribe(np.zeros(16000, dtype=np.float32), sample_rate=16000, language="ar")
    assert result["success"] is True
    assert result["transcription"] == "عايز أقدم في NTI"
    assert result["effective_language"] == "ar"
    rec.model.generate.assert_called_once()


def test_transcribe_file_rejects_long_audio(recognizer, monkeypatch):
    from backend.app.speech import speech_recognition

    processed = SimpleNamespace(
        audio=np.zeros(31 * 16000, dtype=np.float32),
        sample_rate=16000,
        duration=31.0,
        original_sample_rate=16000,
        original_channels=1,
    )
    monkeypatch.setattr(speech_recognition, "preprocess_audio", lambda *args, **kwargs: processed)
    with pytest.raises(Exception):
        recognizer.transcribe_file(source="sample.wav", language="ar")


def test_singleton_reuses_same_instance():
    a = get_speech_recognizer()
    b = get_speech_recognizer()
    assert a is b

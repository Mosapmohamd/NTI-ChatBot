"""The Cohere hosted speech-to-text backend: no local model, one HTTPS call per recording."""
import io
import wave

import numpy as np
import pytest

from app import config
from app.speech.audio_preprocessing import AudioValidationError, ProcessedAudio
from app.speech.cohere_api import CohereApiRecognizer
from app.speech.speech_recognition import SpeechRecognitionError

SECRET = "co-secret-key-123"


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeHttp:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response or FakeResponse(payload={"text": "أهلا"}), error, []

    def __call__(self, url, headers=None, data=None, files=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "data": data, "files": files, "timeout": timeout})
        if self.error:
            raise self.error
        return self.response


def _audio(seconds=2.0, sr=16000, level=0.3):
    wave_ = level * np.sin(np.linspace(0, 400 * np.pi, int(seconds * sr))).astype(np.float32)
    return ProcessedAudio(audio=wave_, sample_rate=sr,
                          duration=seconds, original_sample_rate=48000, original_channels=2)


def _make(http=None, key=SECRET, seconds=2.0, level=0.3, **kw):
    return CohereApiRecognizer(api_key=key, http_post=http or FakeHttp(),
                               preprocess=lambda source, filename=None: _audio(seconds, level=level), **kw)


def test_sends_the_recording_as_wav_with_a_bearer_key_the_model_and_the_language():
    http = FakeHttp()
    result = _make(http, model="cohere-transcribe-2.0").transcribe_file(b"raw", "v.webm", language="ar")
    (call,) = http.calls
    assert call["url"] == "https://api.cohere.com/v2/audio/transcriptions"
    assert call["headers"]["Authorization"] == "Bearer " + SECRET
    assert call["data"] == {"model": "cohere-transcribe-2.0", "language": "ar"}
    name, content, mime = call["files"]["file"]
    assert name.endswith(".wav") and mime == "audio/wav"
    with wave.open(io.BytesIO(content)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 32000)
    assert result["transcription"] == "أهلا"


def test_the_result_has_the_same_fields_the_local_recognizers_return():
    result = _make().transcribe_file(b"raw", "v.wav", language="auto")
    for field in ("success", "transcription", "language", "effective_language", "audio_duration",
                  "processing_time", "total_processing_time", "model", "model_revision", "error"):
        assert field in result, field
    assert result["success"] is True and result["language"] == "auto" and result["error"] is None


def test_the_surrounding_spaces_of_the_text_are_trimmed():
    http = FakeHttp(FakeResponse(payload={"text": "  إزاي أقدم؟  \n"}))
    assert _make(http).transcribe_file(b"x", "v.wav")["transcription"] == "إزاي أقدم؟"


def test_a_missing_key_fails_when_transcribing_not_when_the_app_starts():
    rec = _make(key="")  # building it and asking its status must not raise
    assert rec.has_local_model() is False and rec.model_path is None and rec.device == "api"
    with pytest.raises(SpeechRecognitionError, match="COHERE_API_KEY"):
        rec.transcribe_file(b"x", "v.wav")


def test_too_long_a_recording_is_rejected_before_any_call():
    http = FakeHttp()
    rec = _make(http, seconds=45.0, max_duration_seconds=30.0)
    with pytest.raises(AudioValidationError):
        rec.transcribe_file(b"x", "v.wav")
    assert http.calls == []


@pytest.mark.parametrize("status, hint", [(401, "key"), (429, "rate"), (500, "Cohere")])
def test_an_http_error_becomes_a_speech_error_that_never_shows_the_key(status, hint):
    http = FakeHttp(FakeResponse(status=status, payload={"message": "nope " + SECRET}, text="nope " + SECRET))
    with pytest.raises(SpeechRecognitionError) as err:
        _make(http).transcribe_file(b"x", "v.wav")
    assert str(status) in str(err.value) and hint.lower() in str(err.value).lower()
    assert SECRET not in str(err.value)


def test_a_network_failure_becomes_a_speech_error_that_never_shows_the_key():
    http = FakeHttp(error=TimeoutError("timed out talking to " + SECRET))
    with pytest.raises(SpeechRecognitionError) as err:
        _make(http).transcribe_file(b"x", "v.wav")
    assert SECRET not in str(err.value)


def test_a_reply_without_text_is_an_error_not_an_empty_transcript():
    http = FakeHttp(FakeResponse(payload={"unexpected": True}))
    with pytest.raises(SpeechRecognitionError):
        _make(http).transcribe_file(b"x", "v.wav")


def test_the_status_fields_the_api_reports_are_there_without_loading_anything():
    rec = _make(model="cohere-transcribe-2.0-nano")
    assert rec.model_id == "cohere-transcribe-2.0-nano" and rec.is_loaded is True
    assert rec.transcript_mode and rec.model_revision


def test_config_has_a_cohere_api_preset_and_the_key_is_read_from_the_environment():
    assert config.STT_PRESETS["cohere-api"]["backend"] == "cohere_api"
    assert config.STT_PRESETS["cohere-api"]["name"] == "cohere-transcribe-2.0"
    assert hasattr(config, "COHERE_API_KEY")


def test_the_factory_gives_the_hosted_recognizer_when_the_backend_is_cohere_api(monkeypatch):
    from app.speech import speech_recognition as sr
    monkeypatch.setattr(config, "STT_BACKEND", "cohere_api")
    monkeypatch.setattr(sr, "_recognizer_instance", None)
    try:
        assert isinstance(sr.get_speech_recognizer(), CohereApiRecognizer)
    finally:
        sr._recognizer_instance = None


def test_a_silent_recording_is_rejected_before_any_http_call_and_says_so():
    http = FakeHttp()
    with pytest.raises(AudioValidationError, match="silent") as err:
        _make(http, level=0.0).transcribe_file(b"raw", "v.wav")
    assert http.calls == [] and "microphone" in str(err.value)


def test_an_empty_transcript_logs_the_recording_level_so_a_quiet_mic_can_be_spotted(caplog):
    http = FakeHttp(FakeResponse(payload={"text": ""}))
    with caplog.at_level("WARNING"):
        result = _make(http, level=0.02).transcribe_file(b"raw", "v.wav")
    assert result["transcription"] == ""
    assert any("no text" in r.message and "peak=0.020" in r.message for r in caplog.records)

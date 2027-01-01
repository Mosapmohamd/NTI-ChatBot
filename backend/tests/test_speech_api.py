import io
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.contract import ChatResponse
from app.main import create_app
from app.speech.speech_recognition import SpeechRecognitionError


def _make_wav_bytes(duration_sec: float = 0.5, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(duration_sec * sr), dtype=np.float32), sr, format="WAV")
    return buf.getvalue()


def test_transcribe_status_and_endpoint():
    mock_rec = MagicMock()
    mock_rec.model_id = "CohereLabs/cohere-transcribe-2.0"
    mock_rec.model_revision = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
    mock_rec.model_path = "models/cohere-transcribe-2.0"
    mock_rec.has_local_model.return_value = True
    mock_rec.is_loaded = False
    mock_rec.device = "cpu"
    mock_rec.transcript_mode = "verbatim"
    mock_rec.transcribe_file.return_value = {
        "success": True,
        "transcription": "إزاي أقدم في track الـ Data Science؟",
        "language": "auto",
        "audio_duration": 0.5,
        "processing_time": 0.1,
        "total_processing_time": 0.12,
        "model": mock_rec.model_id,
        "model_revision": mock_rec.model_revision,
        "error": None,
    }

    mock_assistant = MagicMock()
    mock_assistant.handle.return_value = ChatResponse(
        message_id="msg-1",
        answer="يمكنك التقديم عبر موقع NTI.",
        refused=False,
        sources=[],
        session_id="s1",
    )

    app = create_app(get_assistant=lambda: mock_assistant, get_recognizer=lambda: mock_rec)
    client = TestClient(app)

    # 1. Status endpoint works without loading the model
    st = client.get("/transcribe/status")
    assert st.status_code == 200
    assert st.json()["model"] == "CohereLabs/cohere-transcribe-2.0"
    assert st.json()["local_files_present"] is True

    # 2. Valid audio transcription preserves Arabic + English code-switching
    resp = client.post(
        "/transcribe",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
        data={"language": "auto"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert "Data Science" in body["transcription"]

    # 3. Empty file rejected
    empty_resp = client.post(
        "/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"language": "auto"},
    )
    assert empty_resp.status_code == 422

    # 4. Invalid language rejected
    bad_lang = client.post(
        "/transcribe",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
        data={"language": "de"},
    )
    assert bad_lang.status_code == 422

    # 5. Ordinary text /chat endpoint still works using the recognized transcript
    chat_resp = client.post(
        "/chat",
        json={"message": body["transcription"], "session_id": "s1", "lang": "ar"},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["answer"] == "يمكنك التقديم عبر موقع NTI."


def test_transcribe_hides_internal_api_errors():
    mock_rec = MagicMock()
    mock_rec.transcribe_file.side_effect = SpeechRecognitionError(
        "Cohere STT API returned HTTP 401: invalid COHERE_API_KEY"
    )
    mock_assistant = MagicMock()

    app = create_app(get_assistant=lambda: mock_assistant, get_recognizer=lambda: mock_rec)
    client = TestClient(app)

    resp = client.post(
        "/transcribe",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
        data={"language": "auto"},
    )
    assert resp.status_code == 503
    detail = resp.json()["detail"]
    assert "401" not in detail
    assert "Cohere" not in detail
    assert "COHERE_API_KEY" not in detail
    assert "Could not transcribe audio right now." in detail


def _post_with_validation_error(exc: Exception):
    mock_rec = MagicMock()
    mock_rec.transcribe_file.side_effect = exc
    app = create_app(get_assistant=lambda: MagicMock(), get_recognizer=lambda: mock_rec)
    return TestClient(app).post(
        "/transcribe",
        files={"file": ("test.wav", _make_wav_bytes(), "audio/wav")},
        data={"language": "auto"},
    )


def test_transcribe_422_keeps_our_own_diagnostic_text():
    from app.speech.audio_preprocessing import (
        AudioValidationError,
        EMPTY_RECORDING_MSG,
        SILENT_RECORDING_MSG,
        UNREADABLE_RECORDING_MSG,
        UserFacingAudioError,
        audio_too_long_message,
    )

    silent = _post_with_validation_error(UserFacingAudioError(SILENT_RECORDING_MSG))
    assert silent.status_code == 422
    assert "الميكروفون" in silent.json()["detail"]
    assert "microphone" in silent.json()["detail"]

    too_long = _post_with_validation_error(
        UserFacingAudioError(audio_too_long_message(75.0, 60.0))
    )
    assert too_long.status_code == 422
    assert "75.0 ثانية" in too_long.json()["detail"]
    assert "exceeds maximum allowed 60 seconds" in too_long.json()["detail"]

    empty_app = create_app(get_assistant=lambda: MagicMock(), get_recognizer=lambda: MagicMock())
    empty = TestClient(empty_app).post(
        "/transcribe",
        files={"file": ("empty.wav", b"", "audio/wav")},
        data={"language": "auto"},
    )
    assert empty.status_code == 422
    assert empty.json()["detail"] == EMPTY_RECORDING_MSG

    internal = _post_with_validation_error(AudioValidationError("Audio file does not exist: C:/data/x.wav"))
    assert internal.status_code == 422
    assert internal.json()["detail"] == UNREADABLE_RECORDING_MSG


def test_transcribe_422_does_not_leak_the_decoder_error():
    from app.speech.audio_preprocessing import UNREADABLE_RECORDING_MSG, load_audio

    try:
        load_audio(b"definitely not audio")
    except Exception as exc:  # noqa: BLE001 - we want the real AudioValidationError
        decode_error = exc
    resp = _post_with_validation_error(decode_error)
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail == UNREADABLE_RECORDING_MSG
    assert str(decode_error.__cause__) not in detail

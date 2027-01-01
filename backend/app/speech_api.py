"""FastAPI endpoints for Speech-to-Text transcription (Cohere Transcribe 2.0)."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Protocol

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app import config
from app.public_errors import PublicHTTPException
from app.speech.audio_preprocessing import (
    AudioValidationError,
    EMPTY_RECORDING_MSG,
    UNREADABLE_RECORDING_MSG,
    UserFacingAudioError,
)
from app.speech.speech_recognition import (
    SpeechRecognitionError,
    SpeechRecognizer,
    get_speech_recognizer,
)

logger = logging.getLogger(__name__)

EMPTY_RECORDING = EMPTY_RECORDING_MSG
INVALID_RECORDING = UNREADABLE_RECORDING_MSG
TRANSCRIBE_UNAVAILABLE = "Could not transcribe audio right now. Please try again or type your message."


class RecognizerHandler(Protocol):
    def transcribe_file(
        self,
        source,
        filename: str | None = None,
        language: str = "auto",
    ) -> dict: ...


def create_speech_router(
    get_recognizer: Callable[[], SpeechRecognizer] | None = None,
) -> APIRouter:
    router = APIRouter()
    resolver = get_recognizer or get_speech_recognizer

    @router.get("/transcribe/status")
    def transcribe_status() -> dict[str, object]:
        rec = resolver()
        return {
            "voice_input": config.VOICE_INPUT,
            "model": rec.model_id,
            "model_revision": rec.model_revision,
            "model_path": str(rec.model_path) if rec.model_path is not None else None,
            "local_files_present": rec.has_local_model() if hasattr(rec, "has_local_model") else False,
            "loaded": bool(getattr(rec, "is_loaded", False)),
            "device": getattr(rec, "device", config.STT_DEVICE),
            "transcript_mode": getattr(rec, "transcript_mode", config.STT_TRANSCRIPT_MODE),
        }

    @router.post("/transcribe")
    async def transcribe(
        file: UploadFile = File(...),
        language: str = Form("auto"),
    ) -> dict:
        if not config.VOICE_INPUT:
            raise PublicHTTPException(
                status_code=503,
                detail="Voice input is not available right now. Please type your question.",
            )

        lang = (language or "auto").strip().lower()
        if lang not in SpeechRecognizer.SUPPORTED_LANGUAGES:
            raise HTTPException(status_code=422, detail=f"unsupported language {lang!r}")

        audio_bytes = await file.read()
        if not audio_bytes:
            raise PublicHTTPException(status_code=422, detail=EMPTY_RECORDING)

        print(
            f"[STT] Request received: file={file.filename!r} "
            f"size={len(audio_bytes)/1024:.1f} KiB lang={lang}",
            flush=True,
        )

        try:
            result = resolver().transcribe_file(
                source=audio_bytes,
                filename=file.filename,
                language=lang,
            )
            rtf = (
                result["processing_time"] / result["audio_duration"]
                if result.get("audio_duration")
                else 0.0
            )
            print(
                f"[STT] Done: dur={result.get('audio_duration')}s | "
                f"infer={result.get('processing_time')}s | "
                f"total={result.get('total_processing_time')}s | "
                f"RTF={rtf:.2f}x | text={result.get('transcription', '')!r}",
                flush=True,
            )
            return result
        except AudioValidationError as exc:
            # Only text written for the visitor (silent, too long, unsupported format) is returned;
            # any other validation error gets one generic sentence. Causes are logged.
            cause = f" (cause: {type(exc.__cause__).__name__}: {exc.__cause__})" if exc.__cause__ else ""
            print(f"[STT] 422 AudioValidationError: {exc}{cause}", flush=True)
            logger.warning("POST /transcribe 422 (file=%s, lang=%s): %s%s", file.filename, lang, exc, cause)
            detail = str(exc) if isinstance(exc, UserFacingAudioError) else INVALID_RECORDING
            raise PublicHTTPException(status_code=422, detail=detail) from None
        except ValueError as exc:
            print(f"[STT] 422 ValueError: {exc}", flush=True)
            logger.warning("POST /transcribe 422 (file=%s, lang=%s): %s", file.filename, lang, exc)
            raise PublicHTTPException(status_code=422, detail=INVALID_RECORDING) from None
        except SpeechRecognitionError as exc:
            print(f"[STT] 503 SpeechRecognitionError: {exc}", flush=True)
            logger.error("POST /transcribe 503 (file=%s, lang=%s): %s", file.filename, lang, exc)
            raise PublicHTTPException(status_code=503, detail=TRANSCRIBE_UNAVAILABLE) from None
        except Exception:
            logger.exception("POST /transcribe unexpected error (file=%s, lang=%s)", file.filename, lang)
            raise PublicHTTPException(status_code=503, detail=TRANSCRIBE_UNAVAILABLE) from None

    return router

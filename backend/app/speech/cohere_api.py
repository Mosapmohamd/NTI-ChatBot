"""Speech-to-text through Cohere's hosted Audio Transcriptions API (STT_MODEL_KEY=cohere-api).

Nothing is loaded locally: no torch model, no GPU, no model files. Each recording is decoded and
resampled like the local backends do, then sent as a 16 kHz mono WAV in one HTTPS call.
The key comes from COHERE_API_KEY and is never logged or put into an error message.
"""

from __future__ import annotations

import io
import logging
import time
import wave

import numpy as np

from .. import config
from .audio_preprocessing import AudioValidationError, UserFacingAudioError, preprocess_audio
from .speech_recognition import SpeechRecognitionError

logger = logging.getLogger(__name__)

SILENCE_PEAK = 0.01  # a recording whose loudest sample is below this carries no speech


def _wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


class CohereApiRecognizer:
    """Same surface the /transcribe routes use from the local ``SpeechRecognizer``."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        url: str | None = None,
        timeout: float | None = None,
        max_duration_seconds: float | None = None,
        transcript_mode: str | None = None,
        http_post=None,
        preprocess=None,
    ):
        self._api_key = (config.COHERE_API_KEY if api_key is None else api_key).strip()
        self.model_id = model or config.STT_MODEL_NAME
        self.url = url or config.COHERE_STT_URL
        self.timeout = float(timeout if timeout is not None else config.COHERE_STT_TIMEOUT_S)
        self.max_duration_seconds = float(
            max_duration_seconds if max_duration_seconds is not None else config.STT_MAX_DURATION_SECONDS
        )
        self.transcript_mode = transcript_mode or config.STT_TRANSCRIPT_MODE
        self._post = http_post
        self._preprocess = preprocess or preprocess_audio
        self.model_revision = "hosted-api"
        self.model_path = None
        self.device = "api"
        self.is_loaded = True  # nothing to load

    def has_local_model(self) -> bool:
        return False

    def load_model(self) -> None:
        return None

    def _http_post(self):
        if self._post is None:
            import httpx

            # One shared client: httpx.post() rebuilds the TLS context on every call (slow on Windows).
            self._post = httpx.Client().post
        return self._post

    def transcribe_file(self, source, filename: str | None = None, language: str = "auto") -> dict:
        total_start = time.perf_counter()
        if not self._api_key:
            raise SpeechRecognitionError("COHERE_API_KEY is not set; add it to .env to use cohere-api.")

        processed = self._preprocess(source, filename=filename)
        if processed.duration > self.max_duration_seconds:
            raise UserFacingAudioError(
                f"Audio duration ({processed.duration:.1f}s) exceeds maximum allowed "
                f"{self.max_duration_seconds:.0f} seconds."
            )

        peak = float(np.max(np.abs(processed.audio)))
        rms = float(np.sqrt(np.mean(np.square(processed.audio, dtype=np.float64))))
        if peak < SILENCE_PEAK:
            # The level goes to the log; the visitor only needs to know what to do.
            logger.warning("Rejected an almost silent recording (peak=%.4f, rms=%.4f)", peak, rms)
            raise UserFacingAudioError(
                "The recording is almost silent. Check the microphone and try again."
            )

        lang = (language or "auto").strip().lower()
        wav = _wav_bytes(processed.audio, processed.sample_rate)
        start = time.perf_counter()
        try:
            response = self._http_post()(
                self.url,
                headers={"Authorization": "Bearer " + self._api_key},
                data={"model": self.model_id, "language": lang},
                files={"file": ("voice.wav", wav, "audio/wav")},
                timeout=self.timeout,
            )
        except Exception as exc:  # the message may echo the request: log only the type
            logger.error("Cohere speech API call failed (%s)", type(exc).__name__)
            raise SpeechRecognitionError(
                f"Could not reach the Cohere speech API ({type(exc).__name__})."
            ) from None

        status = response.status_code
        if status in (401, 403):
            raise SpeechRecognitionError(f"Cohere rejected the API key (HTTP {status}); check COHERE_API_KEY.")
        if status == 429:
            raise SpeechRecognitionError("Cohere rate limit reached (HTTP 429); try again shortly.")
        if status >= 400:
            raise SpeechRecognitionError(f"Cohere speech API error (HTTP {status}).")

        try:
            text = response.json().get("text")
        except Exception:
            text = None
        if not isinstance(text, str):
            raise SpeechRecognitionError("Cohere speech API returned an unexpected reply.")

        if not text.strip():
            logger.warning(
                "Cohere returned no text for %.1fs of audio (peak=%.3f rms=%.4f): "
                "the recording is probably too quiet or not speech.", processed.duration, peak, rms
            )
        processing = time.perf_counter() - start
        logger.info("Transcribed %.2fs audio via Cohere API in %.2fs (lang=%s)", processed.duration, processing, lang)
        return {
            "success": True,
            "transcription": text.strip(),
            "language": language,
            "effective_language": lang,
            "audio_duration": processed.duration,
            "processing_time": round(processing, 3),
            "total_processing_time": round(time.perf_counter() - total_start, 3),
            "original_sample_rate": processed.original_sample_rate,
            "original_channels": processed.original_channels,
            "sample_rate": processed.sample_rate,
            "model": self.model_id,
            "model_revision": self.model_revision,
            "error": None,
        }

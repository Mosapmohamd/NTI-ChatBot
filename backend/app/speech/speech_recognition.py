"""
Core Speech Recognition module using Cohere Transcribe 2.0.

Uses the official Hugging Face Transformers `cohere_asr_v2` integration
(`AutoProcessor` + `AutoModelForSpeechSeq2Seq` + `apply_transcription_request`),
loaded locally from `models/cohere-transcribe-2.0/`.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from app import config
from .audio_preprocessing import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    preprocess_audio,
)

logger = logging.getLogger(__name__)

MODEL_ID = config.STT_MODEL_NAME
MODEL_REVISION = config.STT_MODEL_REVISION
DEFAULT_MODEL_PATH = config.STT_MODEL_PATH


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition loading or inference fails."""


def resolve_device(device: str = "auto") -> str:
    req = (device or "auto").strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda" and not torch.cuda.is_available():
        raise SpeechRecognitionError("CUDA was requested but no CUDA GPU is available.")
    return req


def resolve_dtype(device: str) -> torch.dtype:
    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    # Keep checkpoint's native bfloat16 on CPU to avoid doubling RAM (4 GiB -> 8.2 GiB).
    return torch.bfloat16


class SpeechRecognizer:
    """
    Core ASR engine backed by Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`).

    The model and processor are loaded once (thread-safely) from the local model
    directory and reused for all subsequent transcription requests.
    """

    SUPPORTED_LANGUAGES = {"ar", "en", "auto"}
    SUPPORTED_TRANSCRIPT_MODES = {"verbatim", "clean"}

    def __init__(
        self,
        model_id: str = MODEL_ID,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        model_revision: str = MODEL_REVISION,
        device: str = config.STT_DEVICE,
        local_files_only: bool = config.STT_LOCAL_FILES_ONLY,
        transcript_mode: str = config.STT_TRANSCRIPT_MODE,
        auto_lang_min_seconds: float = config.STT_AUTO_LANG_MIN_SECONDS,
        max_duration_seconds: float = config.STT_MAX_DURATION_SECONDS,
    ):
        self.model_id = model_id
        self.model_revision = model_revision
        self.model_path = Path(model_path) if model_path is not None else None
        self.local_files_only = bool(local_files_only)
        self.auto_lang_min_seconds = float(auto_lang_min_seconds)
        self.max_duration_seconds = float(max_duration_seconds)

        if transcript_mode not in self.SUPPORTED_TRANSCRIPT_MODES:
            raise ValueError(
                f"transcript_mode must be one of {sorted(self.SUPPORTED_TRANSCRIPT_MODES)}"
            )
        self.transcript_mode = transcript_mode

        self.device = resolve_device(device)
        self.dtype = resolve_dtype(self.device)

        self.processor = None
        self.model = None
        self._load_lock = threading.Lock()
        self.load_time_sec: float | None = None

    @property
    def load_source(self) -> str:
        """Return the local directory path when present, otherwise the HF repo ID."""
        if self.model_path is not None and (self.model_path / "config.json").is_file():
            return str(self.model_path)
        return self.model_id

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None

    def has_local_model(self) -> bool:
        return (
            self.model_path is not None
            and (self.model_path / "config.json").is_file()
            and (self.model_path / "model.safetensors").is_file()
        )

    def load_model(self) -> None:
        """Load Cohere Transcribe 2.0 processor and model once from local storage."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            if self.local_files_only and not self.has_local_model():
                raise SpeechRecognitionError(
                    f"Local Cohere Transcribe 2.0 model not found at '{self.model_path}'. "
                    "Download the repository into models/cohere-transcribe-2.0/ or set "
                    "STT_LOCAL_FILES_ONLY=false."
                )

            source = self.load_source
            start = time.perf_counter()
            logger.info(
                "Loading STT model '%s' from '%s' (device=%s, dtype=%s, local_files_only=%s)",
                self.model_id,
                source,
                self.device,
                self.dtype,
                self.local_files_only,
            )

            try:
                processor = AutoProcessor.from_pretrained(
                    source,
                    local_files_only=self.local_files_only,
                )
                model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    source,
                    dtype=self.dtype,
                    low_cpu_mem_usage=True,
                    local_files_only=self.local_files_only,
                )
                model.to(self.device)
                model.eval()

                self.processor = processor
                self.model = model
                self.load_time_sec = round(time.perf_counter() - start, 3)
                logger.info(
                    "STT model '%s' loaded successfully in %.2fs.",
                    self.model_id,
                    self.load_time_sec,
                )
            except Exception as exc:
                self.processor = None
                self.model = None
                logger.exception("Failed to load Cohere Transcribe 2.0 from '%s'", source)
                raise SpeechRecognitionError(
                    f"Could not load ASR model '{self.model_id}': {exc}"
                ) from exc

    def _select_language_arg(self, language: str, duration_sec: float) -> Optional[str]:
        """
        Follow the official Cohere Transcribe 2.0 recommendation:
        - Explicit language ('ar' / 'en') when requested.
        - Auto mode (`None`) for clips >= 4.0 s (helps Arabic-English code-switching
          and dialectal Arabic).
        - For short clips (< 4.0 s) in auto mode, pass 'ar' explicitly to reduce
          short-clip LID misclassifications.
        """
        if language in ("ar", "en"):
            return language
        if duration_sec >= self.auto_lang_min_seconds:
            return None
        return "ar"

    def transcribe(
        self,
        audio,
        sample_rate: int = TARGET_SAMPLE_RATE,
        language: str = "auto",
    ) -> dict:
        """
        Transcribe an already-preprocessed mono float32 16 kHz waveform.

        Returns a dict preserving Arabic and English code-switching verbatim.
        """
        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError("language must be 'ar', 'en', or 'auto'.")

        if sample_rate != TARGET_SAMPLE_RATE:
            raise ValueError(
                f"Expected audio sampled at {TARGET_SAMPLE_RATE} Hz. "
                "Use preprocess_audio() first."
            )

        if audio is None or len(audio) == 0:
            raise AudioValidationError("Audio waveform is empty.")

        wav = np.asarray(audio, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1).astype(np.float32)
        if not np.all(np.isfinite(wav)):
            raise AudioValidationError("Audio waveform contains invalid numerical values.")

        duration = round(len(wav) / float(sample_rate), 3)
        lang_arg = self._select_language_arg(language, duration)

        self.load_model()

        start_time = time.perf_counter()
        try:
            inputs = self.processor.apply_transcription_request(
                wav,
                language=lang_arg,
                transcript_mode=self.transcript_mode,
            )
            audio_chunk_index = inputs.get("audio_chunk_index")
            model_inputs = inputs.to(self.device, dtype=self.dtype)

            with torch.inference_mode():
                generated_ids = self.model.generate(**model_inputs)

            if audio_chunk_index is not None:
                decoded = self.processor.decode(
                    generated_ids,
                    skip_special_tokens=True,
                    audio_chunk_index=audio_chunk_index,
                )
            else:
                decoded = self.processor.decode(
                    generated_ids,
                    skip_special_tokens=True,
                )

            transcription = (decoded[0] if isinstance(decoded, (list, tuple)) else str(decoded)).strip()
            processing_time = time.perf_counter() - start_time
            logger.info(
                "Transcribed %.2fs audio in %.2fs (lang=%s->%s, chars=%d)",
                duration,
                processing_time,
                language,
                lang_arg or "auto",
                len(transcription),
            )

            return {
                "success": True,
                "transcription": transcription,
                "language": language,
                "effective_language": lang_arg or "auto",
                "audio_duration": duration,
                "processing_time": round(processing_time, 3),
                "model": self.model_id,
                "model_revision": self.model_revision,
                "error": None,
            }
        except AudioValidationError:
            raise
        except Exception as exc:
            logger.exception("Cohere Transcribe 2.0 inference failed")
            raise SpeechRecognitionError(f"Transcription failed: {exc}") from exc

    def transcribe_file(
        self,
        source,
        filename: Optional[str] = None,
        language: str = "auto",
    ) -> dict:
        """
        Full pipeline: audio input -> preprocessing (16 kHz mono float32) -> transcription.
        """
        total_start = time.perf_counter()

        processed = preprocess_audio(
            source,
            filename=filename,
            target_sample_rate=TARGET_SAMPLE_RATE,
        )

        if processed.duration > self.max_duration_seconds:
            raise AudioValidationError(
                f"Audio duration ({processed.duration:.1f}s) exceeds maximum allowed "
                f"{self.max_duration_seconds:.0f} seconds."
            )

        result = self.transcribe(
            audio=processed.audio,
            sample_rate=processed.sample_rate,
            language=language,
        )
        result.update(
            {
                "audio_duration": processed.duration,
                "original_sample_rate": processed.original_sample_rate,
                "original_channels": processed.original_channels,
                "sample_rate": processed.sample_rate,
                "total_processing_time": round(time.perf_counter() - total_start, 3),
            }
        )
        return result


_recognizer_lock = threading.Lock()
_recognizer_instance: SpeechRecognizer | None = None


def get_speech_recognizer() -> SpeechRecognizer:
    """Return the process-wide singleton SpeechRecognizer instance."""
    global _recognizer_instance
    if _recognizer_instance is None:
        with _recognizer_lock:
            if _recognizer_instance is None:
                _recognizer_instance = SpeechRecognizer()
    return _recognizer_instance

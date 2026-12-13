
"""
Core Speech Recognition module.

Uses the fine-tuned Whisper Large-v3-Turbo Arabic Dialectal model.
"""

import time
from typing import Optional

import torch
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

from .audio_preprocessing import (
    preprocess_audio,
    AudioValidationError,
)


MODEL_ID = "oddadmix/whisper-large-v3-turbo-arabic-dialectal"


class SpeechRecognitionError(RuntimeError):
    """Raised when speech recognition fails."""


class SpeechRecognizer:
    """
    Core ASR engine.

    The model is loaded once when the SpeechRecognizer instance
    is initialized, then reused for subsequent requests.
    """

    SUPPORTED_LANGUAGES = {"ar", "en", "auto"}

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = "auto",
    ):
        self.model_id = model_id

        if device == "auto":
            self.device = (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device

        if self.device == "cuda" and not torch.cuda.is_available():
            raise SpeechRecognitionError(
                "CUDA was requested but no CUDA GPU is available."
            )

        # FP16 on CUDA, FP32 on CPU
        self.dtype = (
            torch.float16
            if self.device == "cuda"
            else torch.float32
        )

        self.processor = None
        self.model = None

    def load_model(self) -> None:
        """Load the Whisper processor and model."""

        if self.model is not None:
            return

        try:
            self.processor = WhisperProcessor.from_pretrained(
                self.model_id
            )

            self.model = WhisperForConditionalGeneration.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                low_cpu_mem_usage=True,
            )

            self.model.to(self.device)
            self.model.eval()

        except Exception as exc:
            self.processor = None
            self.model = None

            raise SpeechRecognitionError(
                f"Could not load ASR model: {exc}"
            ) from exc

    def transcribe(
        self,
        audio,
        sample_rate: int = 16000,
        language: str = "auto",
    ) -> dict:
        """
        Transcribe an already-preprocessed audio waveform.

        Args:
            audio: Mono float32 numpy waveform.
            sample_rate: Audio sample rate (must be 16000).
            language: 'ar', 'en', or 'auto'.

        Returns:
            Dictionary containing transcription and metadata.
        """

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                "language must be 'ar', 'en', or 'auto'."
            )

        if sample_rate != 16000:
            raise ValueError(
                "Expected audio sampled at 16000 Hz. "
                "Use preprocess_audio() first."
            )

        if audio is None or len(audio) == 0:
            raise AudioValidationError("Audio waveform is empty.")

        self.load_model()

        start_time = time.perf_counter()

        try:
            inputs = self.processor(
                audio,
                sampling_rate=sample_rate,
                return_tensors="pt",
            )

            input_features = inputs.input_features.to(
                device=self.device,
                dtype=self.dtype,
            )

            generation_kwargs = {
                "task": "transcribe",
            }

            # Explicit language selection.
            # In auto mode, Whisper handles language selection.
            if language != "auto":
                generation_kwargs["language"] = language

            with torch.inference_mode():
                predicted_ids = self.model.generate(
                    input_features,
                    **generation_kwargs,
                )

            transcription = self.processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0].strip()

            processing_time = time.perf_counter() - start_time

            return {
                "success": True,
                "transcription": transcription,
                "language": language,
                "audio_duration": round(
                    len(audio) / sample_rate, 3
                ),
                "processing_time": round(processing_time, 3),
                "model": self.model_id,
                "error": None,
            }

        except Exception as exc:
            raise SpeechRecognitionError(
                f"Transcription failed: {exc}"
            ) from exc

    def transcribe_file(
        self,
        source,
        filename: Optional[str] = None,
        language: str = "auto",
    ) -> dict:
        """
        Full pipeline:
        Audio input -> preprocessing -> transcription.
        """

        total_start = time.perf_counter()

        processed = preprocess_audio(
            source,
            filename=filename,
        )

        # This model is documented for audio chunks up to 30 seconds.
        if processed.duration > 30:
            raise AudioValidationError(
                "Audio duration exceeds 30 seconds. "
                "Split the audio into shorter chunks before transcription."
            )

        result = self.transcribe(
            audio=processed.audio,
            sample_rate=processed.sample_rate,
            language=language,
        )

        result.update({
            "audio_duration": processed.duration,
            "original_sample_rate": processed.original_sample_rate,
            "original_channels": processed.original_channels,
            "sample_rate": processed.sample_rate,
            "total_processing_time": round(
                time.perf_counter() - total_start, 3
            ),
        })

        return result

"""
Unified Speech Recognition module supporting:
- `seif-ct2`    : Seif-Eldeen-Sameh/whisper-medium-arabic-codeswitched-ct2 (CTranslate2 INT8)
- `cohere-nano` : CohereLabs/cohere-transcribe-2.0-nano (450M, Transformers cohere_asr_v2)
- `cohere-2.0`  : CohereLabs/cohere-transcribe-2.0 (2B, Transformers cohere_asr_v2)
- `cohere-api`  : Cohere's hosted Audio Transcriptions API (see cohere_api.py; needs COHERE_API_KEY)

Switch models via the `STT_MODEL_KEY` env var (in `.env` or PowerShell):
    $env:STT_MODEL_KEY = "seif-ct2"     # or "cohere-nano" or "cohere-2.0"
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .. import config
from .audio_preprocessing import (
    TARGET_SAMPLE_RATE,
    AudioValidationError,
    UserFacingAudioError,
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
    # Keep checkpoint's native bfloat16 on CPU to avoid doubling RAM.
    return torch.bfloat16


class SpeechRecognizer:
    """
    Unified ASR engine that loads the configured local model once (thread-safely)
    and reuses it across all subsequent transcription requests.
    """

    SUPPORTED_LANGUAGES = {"ar", "en", "auto"}
    SUPPORTED_TRANSCRIPT_MODES = {"verbatim", "clean"}

    def __init__(
        self,
        model_id: str = MODEL_ID,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        model_revision: str = MODEL_REVISION,
        backend: str = config.STT_BACKEND,
        device: str = config.STT_DEVICE,
        compute_type: str = config.STT_COMPUTE_TYPE,
        beam_size: int = config.STT_BEAM_SIZE,
        local_files_only: bool = config.STT_LOCAL_FILES_ONLY,
        transcript_mode: str = config.STT_TRANSCRIPT_MODE,
        auto_lang_min_seconds: float = config.STT_AUTO_LANG_MIN_SECONDS,
        max_duration_seconds: float = config.STT_MAX_DURATION_SECONDS,
    ):
        self.model_id = model_id
        self.model_revision = model_revision
        self.model_path = Path(model_path) if model_path is not None else None
        self.backend = (backend or "cohere_asr_v2").strip().lower()
        self.compute_type = (compute_type or "int8").strip().lower()
        self.beam_size = int(beam_size)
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
        self.feature_extractor = None
        self.tokenizer = None
        self.model = None
        self._load_lock = threading.Lock()
        self.load_time_sec: float | None = None

    @property
    def load_source(self) -> str:
        if self.model_path is not None and (self.model_path / "config.json").is_file():
            return str(self.model_path)
        return self.model_id

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and (
            self.processor is not None or self.tokenizer is not None or self.backend == "ct2_whisper"
        )

    def has_local_model(self) -> bool:
        if self.model_path is None or not (self.model_path / "config.json").is_file():
            return False
        if self.backend == "ct2_whisper":
            return (self.model_path / "model.bin").is_file()
        return (self.model_path / "model.safetensors").is_file()

    def load_model(self) -> None:
        """Load the configured STT model once from local storage."""
        if self.is_loaded:
            return

        with self._load_lock:
            if self.is_loaded:
                return

            if self.local_files_only and not self.has_local_model():
                raise SpeechRecognitionError(
                    f"Local STT model not found at '{self.model_path}' (backend={self.backend}). "
                    "Verify the folder exists under models/ or set STT_LOCAL_FILES_ONLY=false."
                )

            source = self.load_source
            start = time.perf_counter()
            print(
                f"[STT] Loading model '{self.model_id}' (backend={self.backend}) "
                f"from '{source}' (device={self.device})...",
                flush=True,
            )

            try:
                if self.backend == "ct2_whisper":
                    import ctranslate2
                    from transformers import WhisperFeatureExtractor, WhisperTokenizer

                    supported = ctranslate2.get_supported_compute_types(self.device)
                    comp = self.compute_type if self.compute_type in supported else (
                        "int8_float16" if "int8_float16" in supported else "int8"
                    )
                    self.feature_extractor = WhisperFeatureExtractor(
                        feature_size=80, sampling_rate=TARGET_SAMPLE_RATE
                    )
                    # Try cached local tokenizer first, fall back to downloading tiny tokenizer files if missing
                    try:
                        self.tokenizer = WhisperTokenizer.from_pretrained(
                            "openai/whisper-medium", local_files_only=True
                        )
                    except Exception:
                        self.tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-medium")
                    self.model = ctranslate2.models.Whisper(
                        source,
                        device=self.device,
                        compute_type=comp,
                    )
                    self.processor = None
                    print(f"[STT] CT2 Whisper compute_type={comp}", flush=True)
                else:
                    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

                    processor = AutoProcessor.from_pretrained(
                        source, local_files_only=self.local_files_only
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
                print(
                    f"[STT] Model loaded in {self.load_time_sec:.2f}s "
                    f"(backend={self.backend}, device={self.device}).",
                    flush=True,
                )
            except Exception as exc:
                self.processor = None
                self.tokenizer = None
                self.feature_extractor = None
                self.model = None
                logger.exception("Failed to load STT model from '%s'", source)
                raise SpeechRecognitionError(
                    f"Could not load ASR model '{self.model_id}': {exc}"
                ) from exc

    def _select_language_arg(self, language: str, duration_sec: float) -> Optional[str]:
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

        print(
            f"[STT] Starting inference: model={self.model_id} | dur={duration:.2f}s | "
            f"lang={language}->{lang_arg or 'auto'} | device={self.device}",
            flush=True,
        )
        start_time = time.perf_counter()

        try:
            if self.backend == "ct2_whisper":
                import ctranslate2

                model = self.model
                feature_extractor = self.feature_extractor
                tokenizer = self.tokenizer
                if model is None or feature_extractor is None or tokenizer is None:
                    raise SpeechRecognitionError("CT2 Whisper components were not loaded.")

                eff_lang = lang_arg or "ar"
                feats = feature_extractor(
                    wav, sampling_rate=sample_rate, return_tensors="np"
                )["input_features"]
                sv = ctranslate2.StorageView.from_array(
                    np.ascontiguousarray(feats, dtype=np.float32)
                )
                prompt = [
                    "<|startoftranscript|>",
                    f"<|{eff_lang}|>",
                    "<|transcribe|>",
                    "<|notimestamps|>",
                ]
                res = model.generate(
                    sv, [prompt], beam_size=self.beam_size, max_length=448
                )
                # Decode string tokens directly (avoids empty string from WhisperTokenizer.decode on CT2 IDs)
                if res[0].sequences and res[0].sequences[0]:
                    clean_toks = [
                        t for t in res[0].sequences[0]
                        if not (t.startswith("<|") and t.endswith("|>"))
                    ]
                    transcription = tokenizer.convert_tokens_to_string(clean_toks).strip()
                else:
                    transcription = tokenizer.decode(
                        res[0].sequences_ids[0], skip_special_tokens=True
                    ).strip()
                lang_used = eff_lang
            else:
                model = self.model
                processor = self.processor
                if model is None or processor is None:
                    raise SpeechRecognitionError("Cohere ASR components were not loaded.")

                inputs = processor.apply_transcription_request(
                    wav,
                    language=lang_arg,
                    transcript_mode=self.transcript_mode,
                )
                audio_chunk_index = inputs.get("audio_chunk_index")
                model_inputs = inputs.to(self.device, dtype=self.dtype)

                with torch.inference_mode():
                    generated_ids = model.generate(**model_inputs)

                if audio_chunk_index is not None:
                    decoded = processor.decode(
                        generated_ids,
                        skip_special_tokens=True,
                        audio_chunk_index=audio_chunk_index,
                    )
                else:
                    decoded = processor.decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )
                transcription = (
                    decoded[0] if isinstance(decoded, (list, tuple)) else str(decoded)
                ).strip()
                lang_used = lang_arg or "auto"

            processing_time = time.perf_counter() - start_time
            logger.info(
                "Transcribed %.2fs audio in %.2fs (backend=%s, lang=%s->%s, chars=%d)",
                duration,
                processing_time,
                self.backend,
                language,
                lang_used,
                len(transcription),
            )

            return {
                "success": True,
                "transcription": transcription,
                "language": language,
                "effective_language": lang_used,
                "audio_duration": duration,
                "processing_time": round(processing_time, 3),
                "model": self.model_id,
                "model_revision": self.model_revision,
                "error": None,
            }
        except AudioValidationError:
            raise
        except Exception as exc:
            logger.exception("STT inference failed (%s)", self.backend)
            raise SpeechRecognitionError(f"Transcription failed: {exc}") from exc

    def transcribe_file(
        self,
        source,
        filename: Optional[str] = None,
        language: str = "auto",
    ) -> dict:
        total_start = time.perf_counter()

        processed = preprocess_audio(
            source,
            filename=filename,
            target_sample_rate=TARGET_SAMPLE_RATE,
        )
        print(
            f"[STT] Preprocessed: dur={processed.duration:.2f}s | "
            f"{processed.original_sample_rate}Hz/{processed.original_channels}ch -> "
            f"{processed.sample_rate}Hz/1ch ({time.perf_counter() - total_start:.2f}s)",
            flush=True,
        )

        if processed.duration > self.max_duration_seconds:
            raise UserFacingAudioError(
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
                if config.STT_BACKEND == "cohere_api":
                    from .cohere_api import CohereApiRecognizer  # hosted: nothing to load locally

                    _recognizer_instance = CohereApiRecognizer()
                else:
                    _recognizer_instance = SpeechRecognizer()
    return _recognizer_instance

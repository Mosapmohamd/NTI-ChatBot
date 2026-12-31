
"""
Audio preprocessing utilities for the Core ASR module.

Responsibilities:
- Validate audio input.
- Load audio from file paths, bytes, or file-like objects.
- Convert stereo/multi-channel audio to mono.
- Resample audio to 16 kHz.
- Return a consistent float32 waveform.
"""

from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
from typing import BinaryIO, Union

import librosa
import numpy as np


TARGET_SAMPLE_RATE = 16_000

SUPPORTED_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".m4a",
    ".flac",
    ".ogg",
    ".opus",
    ".webm",
    ".aac",
}


class AudioValidationError(ValueError):
    """Raised when an audio input is invalid or unsupported."""


class UserFacingAudioError(AudioValidationError):
    """An audio problem whose message tells the visitor what to fix; /transcribe returns it as is.

    Keep these messages free of paths, numbers from the signal and library errors."""


EMPTY_RECORDING_MSG = (
    "التسجيل فارغ. حاول التسجيل مرة أخرى. / The recording is empty. Please record again."
)
UNSUPPORTED_FORMAT_MSG = (
    "صيغة الصوت غير مدعومة. حاول التسجيل مرة أخرى. / This audio format is not supported. Please record again."
)
UNREADABLE_RECORDING_MSG = (
    "تعذّرت قراءة التسجيل الصوتي. حاول التسجيل مرة أخرى. / Could not read the audio recording. Please record again."
)
SILENT_RECORDING_MSG = (
    "التسجيل شبه صامت. تأكد من الميكروفون وحاول مرة أخرى. "
    "/ The recording is almost silent. Check the microphone and try again."
)


def audio_too_long_message(duration: float, max_seconds: float) -> str:
    return (
        f"مدة التسجيل ({duration:.1f} ثانية) أطول من الحد المسموح ({max_seconds:.0f} ثانية). "
        f"/ Audio duration ({duration:.1f}s) exceeds maximum allowed {max_seconds:.0f} seconds."
    )


@dataclass
class ProcessedAudio:
    audio: np.ndarray
    sample_rate: int
    duration: float
    original_sample_rate: int
    original_channels: int


def validate_audio(source, filename: str | None = None) -> None:
    """
    Validate the audio source before loading it.

    Supported inputs:
    - File path
    - Bytes
    - File-like object
    - FastAPI UploadFile
    """

    if source is None:
        raise AudioValidationError("No audio file was provided.")

    # Handle FastAPI UploadFile
    if hasattr(source, "file"):
        source = source.file

    # Validate file extension when available
    if filename:
        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise UserFacingAudioError(UNSUPPORTED_FORMAT_MSG)

    # Validate path
    if isinstance(source, (str, Path)):
        path = Path(source)

        if not path.exists():
            raise AudioValidationError(
                "Audio file does not exist."
            )

        if not path.is_file():
            raise AudioValidationError("The provided path is not a file.")

        if path.stat().st_size == 0:
            raise UserFacingAudioError(EMPTY_RECORDING_MSG)

    # Validate bytes
    elif isinstance(source, bytes):
        if len(source) == 0:
            raise UserFacingAudioError(EMPTY_RECORDING_MSG)

    # Validate file-like object
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            source.seek(0)

        content = source.read()

        if not content:
            raise UserFacingAudioError(EMPTY_RECORDING_MSG)

        if hasattr(source, "seek"):
            source.seek(0)

    else:
        raise AudioValidationError(
            "Audio input must be a path, bytes, or file-like object."
        )


def _prepare_source(source):
    """Convert supported inputs to a librosa-compatible source."""

    # FastAPI UploadFile
    if hasattr(source, "file"):
        source = source.file

    if isinstance(source, bytes):
        return BytesIO(source)

    if hasattr(source, "seek"):
        source.seek(0)

    return source


def load_audio(source):
    """
    Load audio without changing its original sample rate.

    Returns:
        audio: numpy array
        sample_rate: original sample rate
        channels: original channel count
    """

    try:
        source = _prepare_source(source)

        audio, sample_rate = librosa.load(
            source,
            sr=None,
            mono=False,
        )

    except Exception as exc:
        # The decoder's own error is chained (exc.__cause__) and logged by the API, not shown.
        raise UserFacingAudioError(UNREADABLE_RECORDING_MSG) from exc

    if audio.size == 0:
        raise AudioValidationError("Decoded audio is empty.")

    # librosa returns:
    # 1D array for mono
    # 2D array (channels, samples) for multi-channel
    if audio.ndim == 1:
        channels = 1

    elif audio.ndim == 2:
        channels = audio.shape[0]

    else:
        raise AudioValidationError(
            "Unsupported audio dimensions."
        )

    return audio, sample_rate, channels


def convert_to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert multi-channel audio to a single channel."""

    if audio.ndim == 1:
        mono_audio = audio

    elif audio.ndim == 2:
        mono_audio = np.mean(audio, axis=0)

    else:
        raise AudioValidationError(
            "Audio must have one or two dimensions."
        )

    return mono_audio.astype(np.float32)


def resample_audio(
    audio: np.ndarray,
    original_sample_rate: int,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Resample audio to the target sample rate."""

    if original_sample_rate <= 0:
        raise AudioValidationError("Invalid sample rate.")

    if original_sample_rate == target_sample_rate:
        return audio.astype(np.float32)

    resampled = librosa.resample(
        y=audio,
        orig_sr=original_sample_rate,
        target_sr=target_sample_rate,
    )

    return resampled.astype(np.float32)


def preprocess_audio(
    source,
    filename: str | None = None,
    target_sample_rate: int = TARGET_SAMPLE_RATE,
) -> ProcessedAudio:
    """
    Complete preprocessing pipeline.

    Returns a ProcessedAudio object containing:
    - Mono waveform
    - Target sample rate
    - Duration
    - Original sample rate
    - Original number of channels
    """

    validate_audio(source, filename)

    audio, original_sample_rate, original_channels = load_audio(
        source
    )

    # Stereo / multi-channel -> mono
    audio = convert_to_mono(audio)

    # Resample -> 16 kHz
    audio = resample_audio(
        audio,
        original_sample_rate,
        target_sample_rate,
    )

    if not np.all(np.isfinite(audio)):
        raise AudioValidationError(
            "Audio contains invalid numerical values."
        )

    if len(audio) == 0:
        raise AudioValidationError("Processed audio is empty.")

    duration = len(audio) / target_sample_rate

    return ProcessedAudio(
        audio=audio,
        sample_rate=target_sample_rate,
        duration=round(duration, 3),
        original_sample_rate=original_sample_rate,
        original_channels=original_channels,
    )

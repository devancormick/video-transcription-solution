"""
Transcribe spoken content from static-laden video or audio files.

Handles noisy/static audio via denoising and robust speech recognition (Whisper).
"""

from pathlib import Path
from typing import Union

import numpy as np
import noisereduce as nr
import whisper


def _load_audio_mono_16k(path: Union[str, Path]) -> tuple[np.ndarray, int]:
    """Load audio from file or video; return mono float array and sample rate."""
    import soundfile as sf
    import librosa

    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    data, sr = librosa.load(str(path), sr=16000, mono=True)
    return data.astype(np.float32), sr


def _denoise(audio: np.ndarray, sr: int) -> np.ndarray:
    """Reduce static and background noise in audio."""
    reduced = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.8)
    return reduced.astype(np.float32)


def transcribe(
    path: Union[str, Path],
    model_size: str = "base",
    language: Union[str, None] = None,
) -> str:
    """
    Transcribe spoken content from a static-laden video or audio file into text.

    Uses audio denoising and Whisper for robust transcription on noisy input.

    Args:
        path: Path to video (e.g. .mp4, .webm) or audio (e.g. .wav, .mp3) file.
        model_size: Whisper model size: "tiny", "base", "small", "medium", "large".
        language: Optional ISO language code (e.g. "en"); None for auto-detect.

    Returns:
        Transcribed text as a single string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    audio, sr = _load_audio_mono_16k(path)
    audio_denoised = _denoise(audio, sr)

    model = whisper.load_model(model_size)
    opts = {"fp16": False}
    if language is not None:
        opts["language"] = language

    result = model.transcribe(audio_denoised, **opts)
    return result["text"].strip()

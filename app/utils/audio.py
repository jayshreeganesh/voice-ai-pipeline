import base64
import io
import math
import re
import wave
from typing import Tuple
import numpy as np

_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)


def strip_base64_prefix(payload: str) -> str:
    """Removes optional data URI prefix from base64 strings."""
    return _DATA_URI_RE.sub("", payload.strip())


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Converts little-endian 16-bit signed PCM bytes to float32 in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len == 0:
        return np.zeros(0, dtype=np.float32)
    int16_arr = np.frombuffer(pcm_bytes[:usable_len], dtype="<i2")
    return (int16_arr.astype(np.float32)) / 32768.0


def float32_to_pcm16(samples: np.ndarray) -> bytes:
    """Converts float32 audio array in [-1.0, 1.0] to little-endian 16-bit PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    int16_arr = (clipped * 32767.0).astype("<i2")
    return int16_arr.tobytes()


def encode_wav_bytes(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encodes mono float32 audio samples as standard RIFF WAV (PCM16) bytes."""
    pcm_bytes = float32_to_pcm16(samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def decode_audio_payload(audio_base64: str, default_sample_rate: int = 24000) -> Tuple[np.ndarray, int]:
    """Decodes base64 WAV or raw PCM16 payload into normalized mono float32 samples and sample rate."""
    clean_b64 = strip_base64_prefix(audio_base64)
    if not clean_b64:
        return np.zeros(0, dtype=np.float32), default_sample_rate

    raw_bytes = base64.b64decode(clean_b64)
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
            if sampwidth != 2:
                raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit (expected 16-bit PCM)")
            samples = pcm16_to_float32(frames)
            if channels > 1 and samples.size >= channels:
                samples = samples[: (samples.size // channels) * channels].reshape(-1, channels).mean(axis=1)
            return samples.astype(np.float32), rate

    return pcm16_to_float32(raw_bytes), default_sample_rate


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resamples 1D mono audio via linear interpolation without heavy external C libraries."""
    if src_rate == dst_rate or samples.size == 0:
        return samples
    duration = samples.size / float(src_rate)
    target_len = max(1, int(round(duration * dst_rate)))
    src_idx = np.linspace(0.0, samples.size - 1, num=samples.size, dtype=np.float32)
    dst_idx = np.linspace(0.0, samples.size - 1, num=target_len, dtype=np.float32)
    return np.interp(dst_idx, src_idx, samples).astype(np.float32)


def generate_synthetic_speech_wav(
    speech_sec: float = 1.2,
    leading_silence_sec: float = 0.25,
    trailing_silence_sec: float = 0.25,
    sample_rate: int = 24000,
    base_freq: float = 165.0
) -> bytes:
    """Generates a speech-like multi-formant amplitude-modulated WAV clip for testing VAD and pipelines."""
    lead = np.zeros(int(leading_silence_sec * sample_rate), dtype=np.float32)
    trail = np.zeros(int(trailing_silence_sec * sample_rate), dtype=np.float32)

    n_speech = int(speech_sec * sample_rate)
    t = np.linspace(0.0, speech_sec, n_speech, endpoint=False, dtype=np.float32)

    # Syllable-rate amplitude modulation (~4 Hz) + pitch contour + F1/F2 vowel harmonics
    syllable_env = 0.55 + 0.45 * np.sin(2.0 * math.pi * 4.0 * t)
    f0 = base_freq + 22.0 * np.sin(2.0 * math.pi * 1.5 * t)
    phase = 2.0 * math.pi * np.cumsum(f0) / float(sample_rate)

    wave_form = (
        0.50 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase)
        + 0.15 * np.sin(3.5 * phase)
        + 0.05 * np.sin(5.2 * phase)
    )
    speech = (0.45 * syllable_env * wave_form).astype(np.float32)

    combined = np.concatenate([lead, speech, trail])
    return encode_wav_bytes(combined, sample_rate=sample_rate)

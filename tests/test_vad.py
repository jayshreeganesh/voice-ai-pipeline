import base64
import numpy as np
from app.utils.audio import (
    decode_audio_payload,
    encode_wav_bytes,
    generate_synthetic_speech_wav,
    resample_linear,
)
from app.services.vad_service import vad_service


def test_vad_detects_speech_with_silence_padding():
    wav_bytes = generate_synthetic_speech_wav(
        speech_sec=1.0, leading_silence_sec=0.3, trailing_silence_sec=0.3, sample_rate=24000
    )
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    samples, sr = decode_audio_payload(b64)

    assert sr == 24000
    res = vad_service.analyze(samples, sample_rate=sr)
    assert res.has_speech is True
    assert len(res.segments) >= 1
    assert 0.35 <= res.speech_ratio <= 0.90
    assert res.segments[0].duration_ms >= 600


def test_vad_rejects_pure_silence():
    silent_samples = np.zeros(24000, dtype=np.float32)
    res = vad_service.analyze(silent_samples, sample_rate=24000)
    assert res.has_speech is False
    assert res.speech_ratio == 0.0
    assert len(res.segments) == 0


def test_audio_resampling_preserves_duration():
    src = np.sin(np.linspace(0, 100, 48000, dtype=np.float32))
    dst = resample_linear(src, 48000, 16000)
    assert dst.size == 16000

    wav = encode_wav_bytes(dst, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"

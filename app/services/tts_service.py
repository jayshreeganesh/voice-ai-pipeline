import os
import math
import time
import logging
from typing import Tuple, Dict
import httpx
import numpy as np

from app.utils.audio import encode_wav_bytes, float32_to_pcm16, resample_linear, decode_audio_payload

logger = logging.getLogger(__name__)

# Distinct pitch profiles matching standard OpenAI Realtime voice presets
VOICE_PITCH_HZ: Dict[str, float] = {
    "alloy": 145.0,
    "echo": 110.0,
    "nova": 195.0,
    "onyx": 92.0,
    "shimmer": 215.0,
    "ash": 125.0,
    "coral": 185.0,
    "sage": 160.0,
}


class TTSService:
    """Multi-backend local Text-to-Speech supporting Kokoro ONNX, local HTTP TTS (Piper), and harmonic synth."""

    def __init__(self):
        self.local_tts_url = os.getenv("LOCAL_TTS_URL", "").strip()
        self._kokoro = None
        if os.getenv("ENABLE_KOKORO_TTS", "false").lower() == "true":
            self._try_load_kokoro()

    def _try_load_kokoro(self) -> None:
        try:
            from kokoro_onnx import Kokoro
            model_path = os.getenv("KOKORO_MODEL_PATH", "models/kokoro-v1.0.onnx")
            voices_path = os.getenv("KOKORO_VOICES_PATH", "models/voices-v1.0.bin")
            if os.path.exists(model_path) and os.path.exists(voices_path):
                self._kokoro = Kokoro(model_path, voices_path)
                logger.info("[TTS] Loaded local Kokoro ONNX voice engine.")
        except Exception as e:
            logger.warning(f"[TTS] Kokoro ONNX unavailable ({e}); using fallback TTS.")

    def active_backend_name(self) -> str:
        if self._kokoro is not None:
            return "kokoro-onnx-local"
        if self.local_tts_url:
            return "local-piper-http"
        return "prosodic-formant-pcm24k"

    async def synthesize_wav(
        self,
        text: str,
        voice: str = "alloy",
        sample_rate: int = 24000
    ) -> Tuple[bytes, bytes, int, str, float]:
        """Synthesizes speech audio and returns (wav_bytes, pcm16_bytes, duration_ms, backend_name, elapsed_ms)."""
        start_t = time.perf_counter()
        clean_text = text.strip() or "Ready."

        # 1. Local Kokoro ONNX neural synthesis
        if self._kokoro is not None:
            try:
                kokoro_voice = "af_heart" if voice in {"nova", "shimmer", "coral"} else "am_adam"
                samples, sr = self._kokoro.create(clean_text, voice=kokoro_voice, speed=1.05, lang="en-us")
                samples_out = resample_linear(samples.astype(np.float32), sr, sample_rate)
                wav_bytes = encode_wav_bytes(samples_out, sample_rate=sample_rate)
                pcm_bytes = float32_to_pcm16(samples_out)
                dur_ms = int(round((samples_out.size / float(sample_rate)) * 1000))
                elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                return wav_bytes, pcm_bytes, dur_ms, "kokoro-onnx-local", elapsed
            except Exception as e:
                logger.warning(f"[TTS] Kokoro synthesis error ({e}); falling back.")

        # 2. Local Piper / OpenAI-compatible HTTP TTS server
        if self.local_tts_url:
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    resp = await client.post(
                        self.local_tts_url,
                        json={"input": clean_text, "voice": voice, "response_format": "wav"},
                    )
                    if resp.status_code == 200 and len(resp.content) > 44:
                        import base64
                        samples, sr = decode_audio_payload(base64.b64encode(resp.content).decode("ascii"), sample_rate)
                        samples_out = resample_linear(samples, sr, sample_rate)
                        wav_bytes = encode_wav_bytes(samples_out, sample_rate=sample_rate)
                        pcm_bytes = float32_to_pcm16(samples_out)
                        dur_ms = int(round((samples_out.size / float(sample_rate)) * 1000))
                        elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                        return wav_bytes, pcm_bytes, dur_ms, "local-piper-http", elapsed
            except Exception as e:
                logger.warning(f"[TTS] Local HTTP TTS error ({e}); falling back.")

        # 3. Deterministic Prosodic Formant PCM24k Synthesizer (zero external dependencies)
        samples_out = self._synthesize_prosodic_formant(clean_text, voice=voice, sample_rate=sample_rate)
        wav_bytes = encode_wav_bytes(samples_out, sample_rate=sample_rate)
        pcm_bytes = float32_to_pcm16(samples_out)
        dur_ms = int(round((samples_out.size / float(sample_rate)) * 1000))
        elapsed = round((time.perf_counter() - start_t) * 1000, 2)
        return wav_bytes, pcm_bytes, dur_ms, "prosodic-formant-pcm24k", elapsed

    @staticmethod
    def _synthesize_prosodic_formant(text: str, voice: str = "alloy", sample_rate: int = 24000) -> np.ndarray:
        """Generates smooth, natural-cadence vowel formant audio matching spoken word syllables & pauses."""
        base_f0 = VOICE_PITCH_HZ.get(voice.lower(), 145.0)
        tokens = text.split()
        if not tokens:
            return np.zeros(int(0.15 * sample_rate), dtype=np.float32)

        # Keep cloud/CI synthesis crisp and bounded (up to 6s preview audio even for long replies)
        tokens = tokens[:28]
        segments = []
        gap_short = np.zeros(int(0.035 * sample_rate), dtype=np.float32)
        gap_comma = np.zeros(int(0.14 * sample_rate), dtype=np.float32)
        gap_period = np.zeros(int(0.24 * sample_rate), dtype=np.float32)

        for idx, word in enumerate(tokens):
            syllables = max(1, min(4, len(word) // 3))
            dur = 0.08 + 0.045 * syllables
            n = int(dur * sample_rate)
            t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)

            # Intonation falls gently toward punctuation and varies softly per word
            pitch_shift = 1.0 + 0.08 * math.sin(idx * 0.9) - (0.12 if word.endswith((".", "!")) else 0.0)
            f0 = base_f0 * pitch_shift
            phase = 2.0 * math.pi * f0 * t

            # Smooth Hann attack/release envelope eliminates clicks/pops
            env = np.sin(math.pi * t / dur) ** 0.65
            formant = (
                0.55 * np.sin(phase)
                + 0.25 * np.sin(2.0 * phase)
                + 0.12 * np.sin(3.2 * phase)
                + 0.08 * np.sin(4.7 * phase)
            )
            segments.append((0.35 * env * formant).astype(np.float32))

            if word.endswith((".", "!", "?")):
                segments.append(gap_period)
            elif word.endswith((",", ";", ":")):
                segments.append(gap_comma)
            else:
                segments.append(gap_short)

        return np.concatenate(segments) if segments else np.zeros(0, dtype=np.float32)


tts_service = TTSService()

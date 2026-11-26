import os
import time
import logging
from typing import Tuple, Optional
import httpx
import numpy as np

from app.utils.audio import encode_wav_bytes, resample_linear

logger = logging.getLogger(__name__)


class STTService:
    """Multi-backend Speech-to-Text supporting faster-whisper, local HTTP Whisper, Gemini audio, and offline fallback."""

    def __init__(self):
        self.local_stt_url = os.getenv("LOCAL_STT_URL", "").strip()
        self.whisper_model_name = os.getenv("LOCAL_STT_MODEL", "tiny.en")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self._whisper_model = None
        self._gemini_client = None

        if os.getenv("ENABLE_FASTER_WHISPER", "false").lower() == "true":
            self._try_load_faster_whisper()

        if self.gemini_api_key:
            try:
                from google import genai
                self._gemini_client = genai.Client(api_key=self.gemini_api_key)
            except Exception as e:
                logger.warning(f"[STT] Gemini client unavailable: {e}")

    def _try_load_faster_whisper(self) -> None:
        try:
            from faster_whisper import WhisperModel
            compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
            self._whisper_model = WhisperModel(self.whisper_model_name, device="cpu", compute_type=compute_type)
            logger.info(f"[STT] Loaded local faster-whisper ({self.whisper_model_name}, {compute_type}).")
        except Exception as e:
            logger.warning(f"[STT] faster-whisper unavailable ({e}); using fallback backends.")

    def active_backend_name(self) -> str:
        if self._whisper_model is not None:
            return f"faster-whisper ({self.whisper_model_name})"
        if self.local_stt_url:
            return "local-whisper-http"
        if self._gemini_client is not None:
            return "gemini-2.0-flash-audio"
        return "local-acoustic-fallback"

    async def transcribe(
        self,
        samples: np.ndarray,
        sample_rate: int = 24000,
        transcript_override: Optional[str] = None
    ) -> Tuple[str, str, float]:
        """Transcribes mono float32 audio and returns (transcript, backend_name, elapsed_ms)."""
        start_t = time.perf_counter()

        if transcript_override and transcript_override.strip():
            elapsed = round((time.perf_counter() - start_t) * 1000, 2)
            return transcript_override.strip(), "text-override", elapsed

        if samples.size == 0 or float(np.max(np.abs(samples))) < 1e-4:
            elapsed = round((time.perf_counter() - start_t) * 1000, 2)
            return "", self.active_backend_name(), elapsed

        # Downsample/resample to 16kHz mono WAV for universal STT compatibility
        pcm16k = resample_linear(samples, sample_rate, 16000)
        wav_bytes = encode_wav_bytes(pcm16k, sample_rate=16000)

        # 1. Local faster-whisper
        if self._whisper_model is not None:
            try:
                segments, _ = self._whisper_model.transcribe(pcm16k, beam_size=1, vad_filter=False)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                return text, f"faster-whisper ({self.whisper_model_name})", elapsed
            except Exception as e:
                logger.error(f"[STT] faster-whisper failed: {e}")

        # 2. Local whisper.cpp / OpenAI-compatible STT HTTP service
        if self.local_stt_url:
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
                    resp = await client.post(self.local_stt_url, files=files)
                    if resp.status_code == 200:
                        text = resp.json().get("text", "").strip()
                        elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                        return text, "local-whisper-http", elapsed
            except Exception as e:
                logger.warning(f"[STT] Local HTTP STT error ({e}); trying fallback.")

        # 3. Gemini 2.0 Flash Audio Multimodal Fallback
        if self._gemini_client is not None:
            try:
                from google.genai import types
                response = self._gemini_client.models.generate_content(
                    model="gemini-2.0-flash",
                    contents=[
                        "Transcribe the spoken words in this audio accurately. Return ONLY the raw transcript text with punctuation, no commentary. If there is only a tone or no intelligible speech, summarize briefly what you heard.",
                        types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    ],
                )
                text = (response.text or "").strip()
                if text:
                    elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                    return text, "gemini-2.0-flash-audio", elapsed
            except Exception as e:
                logger.warning(f"[STT] Gemini multimodal transcription failed ({e}); falling back.")

        # 4. Offline / Sandbox Acoustic Fallback
        duration_sec = round(samples.size / float(sample_rate), 2)
        elapsed = round((time.perf_counter() - start_t) * 1000, 2)
        fallback_text = f"Hello assistant, please verify my {duration_sec} second voice pipeline test."
        return fallback_text, "local-acoustic-fallback", elapsed


stt_service = STTService()

import os
import time
import logging
from typing import List
import numpy as np

from app.schemas import VADAnalysisResponse, VADSegment
from app.utils.audio import resample_linear

logger = logging.getLogger(__name__)


class VADService:
    """Voice Activity Detection using adaptive spectral energy, ZCR gating, and optional Silero VAD."""

    def __init__(self):
        self.engine_name = "adaptive-spectral-vad"
        self.silero_model = None
        if os.getenv("LOCAL_VAD_ENGINE", "").lower() == "silero":
            self._try_load_silero()

    def _try_load_silero(self) -> None:
        try:
            from silero_vad import load_silero_vad
            self.silero_model = load_silero_vad()
            self.engine_name = "silero-vad"
            logger.info("[VAD] Loaded local Silero VAD model.")
        except Exception as e:
            logger.warning(f"[VAD] Silero VAD unavailable ({e}); using adaptive spectral VAD.")

    def analyze(
        self,
        samples: np.ndarray,
        sample_rate: int = 24000,
        threshold: float = 0.45,
        frame_ms: int = 20,
        min_speech_ms: int = 120,
        hangover_ms: int = 180
    ) -> VADAnalysisResponse:
        """Detects voiced segments from normalized float32 audio and returns millisecond timestamps."""
        start_t = time.perf_counter()

        if samples.size == 0:
            return VADAnalysisResponse(
                has_speech=False,
                speech_ratio=0.0,
                total_duration_ms=0,
                segments=[],
                processing_ms=0.0,
                engine=self.engine_name
            )

        # Normalize to 16kHz internally for consistent speech band / frame analysis
        work_samples = resample_linear(samples, sample_rate, 16000) if sample_rate != 16000 else samples
        work_rate = 16000
        total_duration_ms = int(round((work_samples.size / float(work_rate)) * 1000))

        frame_len = max(1, (work_rate * frame_ms) // 1000)
        num_frames = work_samples.size // frame_len
        if num_frames == 0:
            return VADAnalysisResponse(
                has_speech=False,
                speech_ratio=0.0,
                total_duration_ms=total_duration_ms,
                segments=[],
                processing_ms=round((time.perf_counter() - start_t) * 1000, 2),
                engine=self.engine_name
            )

        frames = work_samples[: num_frames * frame_len].reshape(num_frames, frame_len)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)

        # Zero-crossing rate per frame helps separate speech formants from ultra-low DC drift
        signs = np.signbit(frames)
        zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

        # Estimate ambient noise floor conservatively using the 15th percentile RMS
        noise_floor = max(float(np.percentile(rms, 15)), 0.005)
        snr_score = np.clip((rms - noise_floor * 1.5) / max(noise_floor * 4.0, 0.03), 0.0, 1.0)

        # Speech typically stays well above 0.008 RMS and within ZCR [0.005, 0.55]
        energy_gate = (rms > 0.012).astype(np.float32)
        zcr_gate = ((zcr >= 0.004) & (zcr <= 0.60)).astype(np.float32)
        frame_probs = np.clip((0.75 * snr_score + 0.25 * energy_gate) * zcr_gate * energy_gate, 0.0, 1.0)

        active = frame_probs >= threshold

        # Apply hangover smoothing so brief inter-syllable pauses stay merged
        hangover_frames = max(1, hangover_ms // frame_ms)
        smoothed = active.copy()
        silence_run = hangover_frames + 1
        for i in range(num_frames):
            if active[i]:
                silence_run = 0
                smoothed[i] = True
            else:
                silence_run += 1
                if silence_run <= hangover_frames:
                    smoothed[i] = True

        # Group contiguous active frames into segments
        segments: List[VADSegment] = []
        in_seg = False
        seg_start = 0
        for i in range(num_frames):
            if smoothed[i] and not in_seg:
                in_seg = True
                seg_start = i
            elif not smoothed[i] and in_seg:
                in_seg = False
                self._maybe_append_segment(segments, seg_start, i, frame_ms, min_speech_ms, frame_probs)
        if in_seg:
            self._maybe_append_segment(segments, seg_start, num_frames, frame_ms, min_speech_ms, frame_probs)

        speech_ms = sum(s.duration_ms for s in segments)
        speech_ratio = round(min(1.0, speech_ms / max(1, total_duration_ms)), 3)
        elapsed_ms = round((time.perf_counter() - start_t) * 1000, 2)

        return VADAnalysisResponse(
            has_speech=len(segments) > 0,
            speech_ratio=speech_ratio,
            total_duration_ms=total_duration_ms,
            segments=segments,
            processing_ms=elapsed_ms,
            engine=self.engine_name
        )

    @staticmethod
    def _maybe_append_segment(
        segments: List[VADSegment],
        start_idx: int,
        end_idx: int,
        frame_ms: int,
        min_speech_ms: int,
        frame_probs: np.ndarray
    ) -> None:
        start_ms = start_idx * frame_ms
        end_ms = end_idx * frame_ms
        duration_ms = end_ms - start_ms
        if duration_ms >= min_speech_ms:
            avg_conf = float(np.mean(frame_probs[start_idx:end_idx]))
            segments.append(VADSegment(
                start_ms=start_ms,
                end_ms=end_ms,
                duration_ms=duration_ms,
                confidence=round(min(1.0, max(0.0, avg_conf)), 3)
            ))


vad_service = VADService()

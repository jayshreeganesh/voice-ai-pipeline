import base64
import time
from typing import Dict
import numpy as np

from app.schemas import (
    VoiceTurnRequest,
    VoiceTurnResponse,
    VADAnalysisResponse,
    PipelineLatencyMetrics,
)
from app.utils.audio import decode_audio_payload, generate_synthetic_speech_wav
from app.services.vad_service import vad_service
from app.services.stt_service import stt_service
from app.services.llm_service import llm_service
from app.services.tts_service import tts_service


class VoicePipelineOrchestrator:
    """Coordinates the synchronous end-to-end VAD -> STT -> LLM -> TTS conversational turn."""

    async def process_turn(self, request: VoiceTurnRequest) -> VoiceTurnResponse:
        total_start = time.perf_counter()
        session_id = request.session_id or "default"

        if request.audio_base64:
            samples, sr = decode_audio_payload(request.audio_base64, default_sample_rate=request.sample_rate)
        elif request.transcript_override:
            # Generate matched speech envelope for clean VAD telemetry when text-testing
            synth_wav = generate_synthetic_speech_wav(
                speech_sec=0.8, leading_silence_sec=0.1, trailing_silence_sec=0.1, sample_rate=request.sample_rate
            )
            samples, sr = decode_audio_payload(base64.b64encode(synth_wav).decode("ascii"), request.sample_rate)
        else:
            raise ValueError("Either audio_base64 or transcript_override must be provided.")

        # 1. Voice Activity Detection (VAD)
        if request.skip_vad:
            vad_res = VADAnalysisResponse(
                has_speech=True,
                speech_ratio=1.0,
                total_duration_ms=int(round((samples.size / float(max(1, sr))) * 1000)),
                segments=[],
                processing_ms=0.0,
                engine="bypassed",
            )
        else:
            vad_res = vad_service.analyze(samples, sample_rate=sr)

        # Short-circuit pure silence only when no text override was supplied
        if not vad_res.has_speech and not request.transcript_override:
            empty_wav, _, empty_dur_ms, tts_backend, tts_ms = await tts_service.synthesize_wav(
                "I did not hear any speech. Please try speaking again.",
                voice=request.voice,
                sample_rate=request.sample_rate,
            )
            total_ms = round((time.perf_counter() - total_start) * 1000, 2)
            return VoiceTurnResponse(
                session_id=session_id,
                vad=vad_res,
                transcript="",
                response_text="I did not hear any speech. Please try speaking again.",
                audio_base64=base64.b64encode(empty_wav).decode("ascii"),
                sample_rate=request.sample_rate,
                audio_duration_ms=empty_dur_ms,
                backends_used={
                    "vad": vad_res.engine,
                    "stt": stt_service.active_backend_name(),
                    "llm": "vad-silence-gate",
                    "tts": tts_backend,
                },
                latency=PipelineLatencyMetrics(
                    vad_ms=vad_res.processing_ms,
                    stt_ms=0.0,
                    llm_ms=0.0,
                    tts_ms=tts_ms,
                    total_ms=total_ms,
                ),
            )

        # 2. Speech-to-Text (STT)
        transcript, stt_backend, stt_ms = await stt_service.transcribe(
            samples=samples,
            sample_rate=sr,
            transcript_override=request.transcript_override,
        )

        # 3. LLM Reasoning
        reply_text, llm_backend, llm_ms = await llm_service.generate_reply(
            user_text=transcript,
            session_id=session_id,
            instructions=request.instructions,
        )

        # 4. Text-to-Speech (TTS)
        wav_bytes, _, dur_ms, tts_backend, tts_ms = await tts_service.synthesize_wav(
            text=reply_text,
            voice=request.voice,
            sample_rate=request.sample_rate,
        )

        total_ms = round((time.perf_counter() - total_start) * 1000, 2)
        return VoiceTurnResponse(
            session_id=session_id,
            vad=vad_res,
            transcript=transcript,
            response_text=reply_text,
            audio_base64=base64.b64encode(wav_bytes).decode("ascii"),
            sample_rate=request.sample_rate,
            audio_duration_ms=dur_ms,
            backends_used={
                "vad": vad_res.engine,
                "stt": stt_backend,
                "llm": llm_backend,
                "tts": tts_backend,
            },
            latency=PipelineLatencyMetrics(
                vad_ms=vad_res.processing_ms,
                stt_ms=stt_ms,
                llm_ms=llm_ms,
                tts_ms=tts_ms,
                total_ms=total_ms,
            ),
        )


voice_pipeline = VoicePipelineOrchestrator()

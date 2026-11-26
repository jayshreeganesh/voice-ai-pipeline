from typing import List, Optional, Dict, Any, Literal
from pydantic import BaseModel, Field


class VADSegment(BaseModel):
    start_ms: int = Field(..., description="Start timestamp of detected speech segment in milliseconds")
    end_ms: int = Field(..., description="End timestamp of detected speech segment in milliseconds")
    duration_ms: int = Field(..., description="Segment duration in milliseconds")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Average speech confidence probability")


class VADAnalysisResponse(BaseModel):
    has_speech: bool
    speech_ratio: float = Field(..., ge=0.0, le=1.0)
    total_duration_ms: int
    segments: List[VADSegment]
    processing_ms: float
    engine: str


class PipelineLatencyMetrics(BaseModel):
    vad_ms: float = 0.0
    stt_ms: float = 0.0
    llm_ms: float = 0.0
    tts_ms: float = 0.0
    total_ms: float = 0.0


class VoiceTurnRequest(BaseModel):
    audio_base64: Optional[str] = Field(
        None,
        description="Base64-encoded PCM16 (24kHz/16kHz mono) or WAV audio payload"
    )
    transcript_override: Optional[str] = Field(
        None,
        max_length=2000,
        description="Optional text prompt to test LLM+TTS or fallback when no microphone audio is supplied"
    )
    sample_rate: int = Field(default=24000, ge=8000, le=48000)
    voice: str = Field(default="alloy", description="Target voice profile (alloy, echo, nova, onyx, shimmer)")
    instructions: str = Field(
        default="You are a concise, helpful voice AI assistant. Answer in 1 to 3 crisp spoken sentences.",
        max_length=1000
    )
    session_id: Optional[str] = Field(default="default")
    skip_vad: bool = Field(default=False)


class VoiceTurnResponse(BaseModel):
    session_id: str
    vad: VADAnalysisResponse
    transcript: str
    response_text: str
    audio_base64: str = Field(..., description="Base64-encoded WAV (PCM16 mono 24kHz) synthesized speech output")
    audio_format: str = "wav"
    sample_rate: int = 24000
    audio_duration_ms: int
    backends_used: Dict[str, str]
    latency: PipelineLatencyMetrics


class TTSSynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    voice: str = Field(default="alloy")
    sample_rate: int = Field(default=24000, ge=8000, le=48000)


class VADAnalyzeRequest(BaseModel):
    audio_base64: str = Field(..., description="Base64-encoded PCM16 or WAV audio bytes")
    sample_rate: int = Field(default=24000, ge=8000, le=48000)
    threshold: float = Field(default=0.45, ge=0.05, le=0.95)


class RealtimeSessionConfig(BaseModel):
    model: str = Field(default="local-voice-llama-3.2")
    modalities: List[str] = Field(default_factory=lambda: ["text", "audio"])
    instructions: str = Field(
        default="You are a helpful, ultra-responsive local Voice AI assistant. Reply concisely for natural speech."
    )
    voice: str = Field(default="alloy")
    input_audio_format: str = Field(default="pcm16")
    output_audio_format: str = Field(default="pcm16")
    sample_rate: int = Field(default=24000)
    turn_detection: Optional[Dict[str, Any]] = Field(
        default_factory=lambda: {
            "type": "server_vad",
            "threshold": 0.45,
            "prefix_padding_ms": 200,
            "silence_duration_ms": 500,
        }
    )


class HealthResponse(BaseModel):
    status: str
    version: str
    realtime_protocol: str
    endpoints: Dict[str, str]
    active_backends: Dict[str, str]

import os
import base64
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from app import __version__
from app.schemas import (
    VoiceTurnRequest,
    VoiceTurnResponse,
    TTSSynthesizeRequest,
    VADAnalyzeRequest,
    VADAnalysisResponse,
    HealthResponse,
)
from app.utils.audio import decode_audio_payload, generate_synthetic_speech_wav
from app.services.vad_service import vad_service
from app.services.stt_service import stt_service
from app.services.llm_service import llm_service
from app.services.tts_service import tts_service
from app.services.pipeline import voice_pipeline
from app.services.realtime_session import RealtimeVoiceSession


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[VoiceAI] Initializing Local Voice AI Pipeline v{__version__}...")
    print(f"[VoiceAI] Active backends -> VAD: {vad_service.engine_name} | STT: {stt_service.active_backend_name()} | LLM: {llm_service.active_backend_name()} | TTS: {tts_service.active_backend_name()}")
    yield
    print("[VoiceAI] Shutting down Local Voice AI Pipeline.")


app = FastAPI(
    title="Local Voice AI Pipeline (OpenAI Realtime-Compatible)",
    description=(
        "Full-duplex local Voice AI pipeline (VAD + STT + LLM + TTS) with an OpenAI Realtime API-compatible "
        "WebSocket server (/v1/realtime), REST voice endpoints, barge-in cancellation, and real-time latency telemetry."
    ),
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", summary="Voice Studio Interactive Playground", include_in_schema=False)
async def serve_playground():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Local Voice AI Pipeline is live. Visit /docs for Swagger UI.", "version": __version__}


@app.get("/health", response_model=HealthResponse, summary="Health Check & Backend Diagnostics", tags=["Diagnostics"])
async def health_check():
    return HealthResponse(
        status="healthy",
        version=__version__,
        realtime_protocol="openai-realtime-v1-compatible",
        endpoints={
            "realtime_ws": "/v1/realtime",
            "voice_turn": "/api/v1/voice/turn",
            "voice_upload": "/api/v1/voice/turn/upload",
            "vad_analyze": "/api/v1/vad/analyze",
            "tts_synthesize": "/api/v1/tts/synthesize",
        },
        active_backends={
            "vad": vad_service.engine_name,
            "stt": stt_service.active_backend_name(),
            "llm": llm_service.active_backend_name(),
            "tts": tts_service.active_backend_name(),
        },
    )


@app.post("/api/v1/vad/analyze", response_model=VADAnalysisResponse, summary="Analyze Audio with Local VAD", tags=["Pipeline Stages"])
async def analyze_vad(request: VADAnalyzeRequest):
    try:
        samples, sr = decode_audio_payload(request.audio_base64, default_sample_rate=request.sample_rate)
        return vad_service.analyze(samples, sample_rate=sr, threshold=request.threshold)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid audio payload: {e}")


@app.post("/api/v1/tts/synthesize", summary="Synthesize Text to 24kHz WAV Audio", tags=["Pipeline Stages"])
async def synthesize_tts(request: TTSSynthesizeRequest):
    wav_bytes, _, dur_ms, backend, elapsed_ms = await tts_service.synthesize_wav(
        text=request.text, voice=request.voice, sample_rate=request.sample_rate
    )
    return {
        "voice": request.voice,
        "sample_rate": request.sample_rate,
        "audio_duration_ms": dur_ms,
        "backend": backend,
        "processing_ms": elapsed_ms,
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
    }


@app.get("/api/v1/audio/sample-wav", summary="Generate Sample Speech Test WAV", tags=["Diagnostics"])
async def sample_test_wav():
    wav_bytes = generate_synthetic_speech_wav(speech_sec=1.2, leading_silence_sec=0.25, trailing_silence_sec=0.25)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/api/v1/voice/turn", response_model=VoiceTurnResponse, summary="Run Complete Voice AI Turn (VAD -> STT -> LLM -> TTS)", tags=["Voice Pipeline"])
async def execute_voice_turn(request: VoiceTurnRequest):
    if not request.audio_base64 and not request.transcript_override:
        raise HTTPException(
            status_code=422,
            detail="Provide either audio_base64 (WAV/PCM16) or transcript_override.",
        )
    try:
        return await voice_pipeline.process_turn(request)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Pipeline error: {e}")


@app.post("/api/v1/voice/turn/upload", response_model=VoiceTurnResponse, summary="Upload Audio File for Voice AI Turn", tags=["Voice Pipeline"])
async def execute_voice_upload(
    file: UploadFile = File(...),
    voice: str = Form("alloy"),
    session_id: str = Form("default"),
    instructions: str = Form("You are a concise, helpful voice AI assistant. Answer in 1 to 3 crisp spoken sentences."),
):
    raw = await file.read()
    if len(raw) < 16:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file is empty.")
    req = VoiceTurnRequest(
        audio_base64=base64.b64encode(raw).decode("ascii"),
        voice=voice,
        session_id=session_id,
        instructions=instructions,
    )
    return await voice_pipeline.process_turn(req)


@app.websocket("/v1/realtime")
async def openai_realtime_websocket(websocket: WebSocket):
    """OpenAI Realtime API-compatible full-duplex WebSocket endpoint."""
    await websocket.accept()
    session = RealtimeVoiceSession(websocket)
    await session.start()
    try:
        while True:
            raw_msg = await websocket.receive_text()
            await session.handle_client_event(raw_msg)
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()

import base64
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.utils.audio import encode_wav_bytes, generate_synthetic_speech_wav

client = TestClient(app)


def test_health_endpoint_reports_all_backends():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["realtime_protocol"] == "openai-realtime-v1-compatible"
    assert set(data["active_backends"].keys()) == {"vad", "stt", "llm", "tts"}


def test_playground_and_sample_wav_endpoints():
    home = client.get("/")
    assert home.status_code == 200
    assert "Local Voice AI Pipeline" in home.text

    wav_resp = client.get("/api/v1/audio/sample-wav")
    assert wav_resp.status_code == 200
    assert wav_resp.headers["content-type"] == "audio/wav"
    assert wav_resp.content[:4] == b"RIFF"


def test_vad_and_tts_standalone_endpoints():
    wav_bytes = generate_synthetic_speech_wav(speech_sec=0.9, leading_silence_sec=0.2, trailing_silence_sec=0.2)
    vad_resp = client.post("/api/v1/vad/analyze", json={
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "sample_rate": 24000,
    })
    assert vad_resp.status_code == 200
    assert vad_resp.json()["has_speech"] is True

    tts_resp = client.post("/api/v1/tts/synthesize", json={
        "text": "Testing local neural audio synthesis.",
        "voice": "nova",
        "sample_rate": 24000,
    })
    assert tts_resp.status_code == 200
    tts_data = tts_resp.json()
    assert tts_data["audio_duration_ms"] > 200
    decoded = base64.b64decode(tts_data["audio_base64"])
    assert decoded[:4] == b"RIFF"


def test_voice_turn_audio_and_text_and_silence_gating():
    # 1. Full audio turn
    wav_bytes = generate_synthetic_speech_wav(speech_sec=1.0, leading_silence_sec=0.2, trailing_silence_sec=0.2)
    resp = client.post("/api/v1/voice/turn", json={
        "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
        "voice": "alloy",
        "session_id": "test-audio-sess",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["vad"]["has_speech"] is True
    assert len(data["transcript"]) > 0
    assert len(data["response_text"]) > 10
    assert data["audio_duration_ms"] > 200
    assert data["latency"]["total_ms"] >= 0

    # 2. Silence short-circuit
    silence_wav = encode_wav_bytes(np.zeros(12000, dtype=np.float32), sample_rate=24000)
    silent_resp = client.post("/api/v1/voice/turn", json={
        "audio_base64": base64.b64encode(silence_wav).decode("ascii"),
    })
    assert silent_resp.status_code == 200
    assert silent_resp.json()["vad"]["has_speech"] is False
    assert silent_resp.json()["backends_used"]["llm"] == "vad-silence-gate"

    # 3. Validation error on empty payload
    bad_resp = client.post("/api/v1/voice/turn", json={})
    assert bad_resp.status_code == 422


def test_voice_turn_multipart_upload():
    wav_bytes = generate_synthetic_speech_wav(speech_sec=0.8)
    resp = client.post(
        "/api/v1/voice/turn/upload",
        files={"file": ("speech.wav", wav_bytes, "audio/wav")},
        data={"voice": "echo", "session_id": "upload-test"},
    )
    assert resp.status_code == 200
    assert resp.json()["vad"]["has_speech"] is True
    assert len(resp.json()["response_text"]) > 5

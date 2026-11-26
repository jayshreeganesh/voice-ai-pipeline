import base64
import json
from fastapi.testclient import TestClient

from app.main import app
from app.utils.audio import decode_audio_payload, float32_to_pcm16, generate_synthetic_speech_wav

client = TestClient(app)


def test_openai_realtime_websocket_text_and_audio_flow():
    with client.websocket_connect("/v1/realtime") as ws:
        # 1. Server must emit session.created immediately
        created = json.loads(ws.receive_text())
        assert created["type"] == "session.created"
        assert created["session"]["id"].startswith("sess_")

        # 2. Test session.update
        ws.send_text(json.dumps({
            "type": "session.update",
            "session": {"voice": "nova", "instructions": "Reply in one short sentence."},
        }))
        updated = json.loads(ws.receive_text())
        assert updated["type"] == "session.updated"
        assert updated["session"]["voice"] == "nova"

        # 3. Test conversation.item.create + response.create streaming deltas
        ws.send_text(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Verify real-time latency architecture."}],
            },
        }))
        item_created = json.loads(ws.receive_text())
        assert item_created["type"] == "conversation.item.created"

        ws.send_text(json.dumps({"type": "response.create"}))

        events = []
        for _ in range(150):
            evt = json.loads(ws.receive_text())
            events.append(evt)
            if evt["type"] == "response.done":
                break

        event_types = [e["type"] for e in events]
        assert "response.created" in event_types
        assert "response.output_item.added" in event_types
        assert "response.audio_transcript.delta" in event_types
        assert "response.audio.delta" in event_types
        assert "response.audio.done" in event_types
        assert "response.done" in event_types

        # Verify PCM16 audio chunks decoded properly
        audio_deltas = [e["delta"] for e in events if e["type"] == "response.audio.delta"]
        assert len(audio_deltas) >= 1
        assert len(base64.b64decode(audio_deltas[0])) > 0


def test_openai_realtime_audio_buffer_commit_and_server_vad():
    wav_bytes = generate_synthetic_speech_wav(speech_sec=0.8, leading_silence_sec=0.05, trailing_silence_sec=0.05)
    samples, _ = decode_audio_payload(base64.b64encode(wav_bytes).decode("ascii"))
    pcm_b64 = base64.b64encode(float32_to_pcm16(samples)).decode("ascii")

    with client.websocket_connect("/v1/realtime") as ws:
        assert json.loads(ws.receive_text())["type"] == "session.created"

        ws.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": pcm_b64}))
        # server_vad detects speech_started on active chunk
        speech_started = json.loads(ws.receive_text())
        assert speech_started["type"] == "input_audio_buffer.speech_started"

        # Explicit commit triggers STT + LLM + TTS streaming response
        ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
        seen = []
        for _ in range(150):
            evt = json.loads(ws.receive_text())
            seen.append(evt["type"])
            if evt["type"] == "response.done":
                break

        assert "input_audio_buffer.committed" in seen
        assert "conversation.item.created" in seen
        assert "response.done" in seen

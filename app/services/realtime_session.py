import asyncio
import base64
import json
import time
import uuid
import logging
from typing import Dict, Any, Optional
import numpy as np
from fastapi import WebSocket

from app.schemas import RealtimeSessionConfig
from app.utils.audio import pcm16_to_float32, strip_base64_prefix
from app.services.vad_service import vad_service
from app.services.stt_service import stt_service
from app.services.llm_service import llm_service
from app.services.tts_service import tts_service

logger = logging.getLogger(__name__)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


class RealtimeVoiceSession:
    """OpenAI Realtime API-compatible stateful WebSocket session with barge-in and streaming TTS."""

    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.session_id = _new_id("sess")
        self.config = RealtimeSessionConfig()
        self.audio_buffer = bytearray()
        self.speech_active = False
        self.speech_start_ms = 0
        self.silence_accum_ms = 0
        self._active_response_task: Optional[asyncio.Task] = None
        self._send_lock = asyncio.Lock()

    async def send_event(self, event_type: str, **payload: Any) -> None:
        event = {"event_id": _new_id("evt"), "type": event_type, **payload}
        async with self._send_lock:
            await self.ws.send_text(json.dumps(event))

    async def start(self) -> None:
        await self.send_event(
            "session.created",
            session={"id": self.session_id, **self.config.model_dump()},
        )

    async def handle_client_event(self, raw_message: str) -> None:
        try:
            event = json.loads(raw_message)
        except json.JSONDecodeError:
            await self.send_event("error", error={"type": "invalid_request_error", "message": "Malformed JSON payload."})
            return

        event_type = event.get("type", "")

        if event_type == "session.update":
            await self._on_session_update(event.get("session", {}))
        elif event_type == "input_audio_buffer.append":
            await self._on_audio_append(event.get("audio", ""))
        elif event_type == "input_audio_buffer.clear":
            self.audio_buffer.clear()
            self.speech_active = False
            await self.send_event("input_audio_buffer.cleared")
        elif event_type == "input_audio_buffer.commit":
            await self._commit_audio_and_respond(trigger_response=True)
        elif event_type == "conversation.item.create":
            await self._on_conversation_item_create(event.get("item", {}))
        elif event_type == "response.create":
            prompt_override = event.get("response", {}).get("instructions")
            await self._launch_response(user_text=None, override_instructions=prompt_override)
        elif event_type == "response.cancel":
            await self._cancel_active_response()
        else:
            await self.send_event(
                "error",
                error={"type": "unsupported_event", "message": f"Unsupported client event type: '{event_type}'"},
            )

    async def _on_session_update(self, session_patch: Dict[str, Any]) -> None:
        current = self.config.model_dump()
        for key in ["model", "modalities", "instructions", "voice", "input_audio_format", "output_audio_format", "sample_rate", "turn_detection"]:
            if key in session_patch and session_patch[key] is not None:
                current[key] = session_patch[key]
        self.config = RealtimeSessionConfig(**current)
        await self.send_event("session.updated", session={"id": self.session_id, **self.config.model_dump()})

    async def _on_audio_append(self, audio_b64: str) -> None:
        if not audio_b64:
            return
        chunk_bytes = base64.b64decode(strip_base64_prefix(audio_b64))
        self.audio_buffer.extend(chunk_bytes)

        # Server VAD speech detection & barge-in interruption
        if self.config.turn_detection and self.config.turn_detection.get("type") == "server_vad":
            threshold = float(self.config.turn_detection.get("threshold", 0.45))
            silence_limit = int(self.config.turn_detection.get("silence_duration_ms", 500))
            chunk_samples = pcm16_to_float32(chunk_bytes)
            chunk_ms = int(round((chunk_samples.size / float(self.config.sample_rate)) * 1000))
            vad_res = vad_service.analyze(chunk_samples, sample_rate=self.config.sample_rate, threshold=threshold, min_speech_ms=20)

            if vad_res.has_speech:
                self.silence_accum_ms = 0
                if not self.speech_active:
                    self.speech_active = True
                    # Barge-in: user started speaking while assistant audio was streaming
                    await self._cancel_active_response()
                    buf_ms = int(round((len(self.audio_buffer) / 2.0 / float(self.config.sample_rate)) * 1000))
                    self.speech_start_ms = max(0, buf_ms - chunk_ms)
                    await self.send_event(
                        "input_audio_buffer.speech_started",
                        audio_start_ms=self.speech_start_ms,
                        item_id=_new_id("item"),
                    )
            elif self.speech_active:
                self.silence_accum_ms += max(20, chunk_ms)
                if self.silence_accum_ms >= silence_limit:
                    self.speech_active = False
                    end_ms = int(round((len(self.audio_buffer) / 2.0 / float(self.config.sample_rate)) * 1000))
                    await self.send_event("input_audio_buffer.speech_stopped", audio_end_ms=end_ms)
                    await self._commit_audio_and_respond(trigger_response=True)

    async def _on_conversation_item_create(self, item: Dict[str, Any]) -> None:
        item_id = item.get("id") or _new_id("item")
        role = item.get("role", "user")
        content_parts = item.get("content", [])
        text_val = ""
        for part in content_parts:
            if isinstance(part, dict) and part.get("type") in {"input_text", "text"}:
                text_val += part.get("text", "")

        if text_val:
            llm_service.get_history(self.session_id).append({"role": role, "content": text_val})

        await self.send_event(
            "conversation.item.created",
            item={"id": item_id, "type": "message", "role": role, "content": content_parts},
        )

    async def _commit_audio_and_respond(self, trigger_response: bool = True) -> None:
        raw_pcm = bytes(self.audio_buffer)
        self.audio_buffer.clear()
        self.speech_active = False
        self.silence_accum_ms = 0

        item_id = _new_id("item")
        await self.send_event("input_audio_buffer.committed", item_id=item_id)

        samples = pcm16_to_float32(raw_pcm)
        transcript, stt_backend, stt_ms = await stt_service.transcribe(samples, sample_rate=self.config.sample_rate)

        await self.send_event(
            "conversation.item.created",
            item={
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_audio", "transcript": transcript}],
                "telemetry": {"stt_backend": stt_backend, "stt_ms": stt_ms},
            },
        )

        if trigger_response:
            await self._launch_response(user_text=transcript)

    async def _cancel_active_response(self) -> None:
        if self._active_response_task and not self._active_response_task.done():
            self._active_response_task.cancel()
            try:
                await self._active_response_task
            except asyncio.CancelledError:
                pass
            self._active_response_task = None
            await self.send_event("response.cancelled")

    async def _launch_response(self, user_text: Optional[str], override_instructions: Optional[str] = None) -> None:
        await self._cancel_active_response()

        if user_text is None:
            history = llm_service.get_history(self.session_id)
            user_text = next((m["content"] for m in reversed(history) if m["role"] == "user"), "Hello")

        self._active_response_task = asyncio.create_task(
            self._stream_response_turn(user_text=user_text, instructions=override_instructions or self.config.instructions)
        )

    async def _stream_response_turn(self, user_text: str, instructions: str) -> None:
        response_id = _new_id("resp")
        item_id = _new_id("item")
        turn_start = time.perf_counter()

        await self.send_event(
            "response.created",
            response={"id": response_id, "status": "in_progress", "voice": self.config.voice},
        )
        await self.send_event(
            "response.output_item.added",
            response_id=response_id,
            output_index=0,
            item={"id": item_id, "type": "message", "role": "assistant", "status": "in_progress"},
        )

        full_transcript = []
        llm_backend = "unknown"
        tts_backend = tts_service.active_backend_name()
        chunk_bytes_size = 4800  # 100ms chunks at 24kHz PCM16 mono

        try:
            async for sentence, backend in llm_service.stream_sentences(
                user_text=user_text, session_id=self.session_id, instructions=instructions
            ):
                llm_backend = backend
                full_transcript.append(sentence)

                if "text" in self.config.modalities or "audio" in self.config.modalities:
                    await self.send_event(
                        "response.audio_transcript.delta",
                        response_id=response_id,
                        item_id=item_id,
                        delta=sentence + " ",
                    )

                if "audio" in self.config.modalities:
                    _, pcm_bytes, _, tts_backend, _ = await tts_service.synthesize_wav(
                        text=sentence, voice=self.config.voice, sample_rate=self.config.sample_rate
                    )
                    for offset in range(0, len(pcm_bytes), chunk_bytes_size):
                        pcm_slice = pcm_bytes[offset : offset + chunk_bytes_size]
                        await self.send_event(
                            "response.audio.delta",
                            response_id=response_id,
                            item_id=item_id,
                            delta=base64.b64encode(pcm_slice).decode("ascii"),
                        )

            combined_text = " ".join(full_transcript).strip()
            total_ms = round((time.perf_counter() - turn_start) * 1000, 2)

            await self.send_event(
                "response.audio_transcript.done",
                response_id=response_id,
                item_id=item_id,
                transcript=combined_text,
            )
            await self.send_event("response.audio.done", response_id=response_id, item_id=item_id)
            await self.send_event(
                "response.done",
                response={
                    "id": response_id,
                    "status": "completed",
                    "transcript": combined_text,
                    "telemetry": {
                        "llm_backend": llm_backend,
                        "tts_backend": tts_backend,
                        "response_total_ms": total_ms,
                    },
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.exception("[Realtime] Error streaming response turn")
            await self.send_event("error", error={"type": "server_error", "message": str(e)})

    async def close(self) -> None:
        await self._cancel_active_response()
        llm_service.clear_history(self.session_id)

# 🎙️ Local Voice AI Pipeline (OpenAI Realtime-Compatible)

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![WebSockets](https://img.shields.io/badge/Protocol-OpenAI%20Realtime%20WS-10b981.svg)](/v1/realtime)
[![Docker](https://img.shields.io/badge/Docker%20Compose-Local%20Ollama%20Ready-2496ED.svg?logo=docker&logoColor=white)](docker-compose.yml)
[![Tests](https://img.shields.io/badge/pytest-10%20passed-brightgreen.svg?logo=pytest)](tests/)
[![Render](https://img.shields.io/badge/Render-Live%20Demo-46E3B7.svg?logo=render&logoColor=white)](https://voice-ai-pipeline-vyer.onrender.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **full-duplex Voice AI Pipeline (`Speech in -> VAD -> STT -> LLM -> TTS -> Speech out`)** engineered for **100% local privacy** via Ollama, faster-whisper, and Kokoro/Piper TTS—with seamless cloud fallback and an **OpenAI Realtime API-compatible WebSocket server (`/v1/realtime`)**.

---

## 🌟 Key Capabilities

- **🎛️ Adaptive Spectral VAD & Silero Integration:** Analyzes 20ms audio frames using ambient noise-floor estimation and Zero-Crossing Rate (ZCR) gating to detect speech boundaries, ignore room silence, and trigger **real-time barge-in interruptions**.
- **🗣️ Multi-Backend Local STT:** Supports local `faster-whisper` (`tiny.en`/`base` `int8`), `whisper.cpp` HTTP servers, or Gemini 2.0 Flash multimodal audio transcription fallback.
- **🧠 Sentence-Chunked Streaming LLM:** Connects locally to **Ollama (`llama3.2`)** or vLLM/LM Studio with conversational memory, splitting output at punctuation boundaries so TTS starts speaking immediately before reasoning completes.
- **🔊 24kHz PCM16 Voice Synthesis:** Plug-and-play support for local **Kokoro ONNX**, **Piper HTTP TTS**, and a zero-dependency **prosodic formant 24kHz PCM synthesizer** fallback.
- **🔌 OpenAI Realtime WebSocket Protocol (`/v1/realtime`):** Implements stateful `session.created`, `input_audio_buffer.append`, `input_audio_buffer.speech_started`, `response.audio_transcript.delta`, `response.audio.delta` (base64 PCM16), `response.cancel`, and `response.done`.
- **🎨 Interactive Voice Studio UI:** Dark-mode playground featuring live microphone waveform capture, no-mic simulator presets, **stage-by-stage latency waterfall (`VAD | STT | LLM | TTS`)**, and a real-time WebSocket JSON event inspector.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    Mic([Microphone / Web Client]) -->|PCM16 / WAV| WS[FastAPI /v1/realtime & REST API]
    WS --> VAD[1. Adaptive Spectral / Silero VAD]
    VAD -->|Voiced Segments| STT[2. faster-whisper / Multimodal STT]
    STT -->|Transcript| LLM[3. Ollama / Gemini Streaming LLM]
    LLM -->|Sentence Chunks| TTS[4. Kokoro / Piper / PCM24k TTS]
    TTS -->|audio.delta Stream| Mic
    VAD -.->|Barge-In Interrupt| TTS
```

---

## 🚀 Quick Start

### Option A: 100% Local Offline Stack (Docker Compose + Ollama)

```bash
git clone https://github.com/jayshreeganesh/voice-ai-pipeline.git
cd voice-ai-pipeline

# Launch FastAPI Voice Studio + Local Ollama container
docker compose up --build

# Pull a fast local conversational model inside Ollama
docker exec -it voice-ai-ollama ollama pull llama3.2
```

### Option B: Local Python Setup

```bash
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1
# Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Open your browser at:
- **Live Cloud Voice Studio:** [https://voice-ai-pipeline-vyer.onrender.com/](https://voice-ai-pipeline-vyer.onrender.com/)
- **Live Swagger API Docs:** [https://voice-ai-pipeline-vyer.onrender.com/docs](https://voice-ai-pipeline-vyer.onrender.com/docs)
- **Live Realtime WebSocket:** `wss://voice-ai-pipeline-vyer.onrender.com/v1/realtime`
- **Local Voice Studio:** [http://localhost:8000/](http://localhost:8000/)
- **Local API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Local Realtime WebSocket:** `ws://localhost:8000/v1/realtime`

---

## 📡 API Reference

| Endpoint | Method / Protocol | Description |
| :--- | :--- | :--- |
| `/v1/realtime` | `WebSocket` | OpenAI Realtime API-compatible bidirectional event stream |
| `/api/v1/voice/turn` | `POST` | Complete end-to-end turn (`VAD -> STT -> LLM -> TTS`) via base64 WAV or text override |
| `/api/v1/voice/turn/upload` | `POST` | Multipart `.wav` file upload returning transcript, reply, WAV audio, and latency breakdown |
| `/api/v1/vad/analyze` | `POST` | Standalone millisecond-accurate Voice Activity Detection |
| `/api/v1/tts/synthesize` | `POST` | Text-to-Speech synthesis returning 24kHz RIFF WAV audio |
| `/health` | `GET` | Active VAD/STT/LLM/TTS backend telemetry |

---

## 🧪 Running Automated Tests

```bash
pytest tests -v
```

---

## 📄 License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

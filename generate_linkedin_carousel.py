import os
from PIL import Image, ImageDraw, ImageFont


def draw_wrapped_text(draw, text, font, fill, x, y, max_width, line_spacing=6):
    words = text.split()
    lines = []
    curr = ""
    for w in words:
        test = (curr + " " + w).strip()
        bbox = font.getbbox(test)
        if (bbox[2] - bbox[0]) <= max_width:
            curr = test
        else:
            if curr:
                lines.append(curr)
            curr = w
    if curr:
        lines.append(curr)

    curr_y = y
    for line in lines:
        draw.text((x, curr_y), line, fill=fill, font=font)
        bbox = font.getbbox(line)
        curr_y += (bbox[3] - bbox[1]) + line_spacing
    return curr_y


def create_carousel():
    base_dir = r"C:\ag-prg\voice-ai-pipeline"
    output_pdf = os.path.join(base_dir, "LinkedIn_Carousel_Voice_AI_Pipeline.pdf")
    output_slides_dir = os.path.join(base_dir, "carousel_slides")
    os.makedirs(output_slides_dir, exist_ok=True)

    W, H = 1080, 1080
    font_dir = r"C:\Windows\Fonts"

    f_hero = ImageFont.truetype(os.path.join(font_dir, "segoeuib.ttf"), 46)
    f_title = ImageFont.truetype(os.path.join(font_dir, "segoeuib.ttf"), 30)
    f_card_title = ImageFont.truetype(os.path.join(font_dir, "segoeuib.ttf"), 20)
    f_sub = ImageFont.truetype(os.path.join(font_dir, "segoeui.ttf"), 17)
    f_badge = ImageFont.truetype(os.path.join(font_dir, "segoeuib.ttf"), 13)
    f_pill = ImageFont.truetype(os.path.join(font_dir, "segoeuib.ttf"), 15)
    f_pill_sub = ImageFont.truetype(os.path.join(font_dir, "segoeui.ttf"), 13)
    f_footer = ImageFont.truetype(os.path.join(font_dir, "segoeui.ttf"), 13)
    f_mono = ImageFont.truetype(os.path.join(font_dir, "consola.ttf"), 14)
    f_mono_sm = ImageFont.truetype(os.path.join(font_dir, "consola.ttf"), 13)

    slides = []

    # ==========================================
    # SLIDE 1: COVER SLIDE
    # ==========================================
    s1 = Image.new("RGB", (W, H), (11, 17, 32))
    d1 = ImageDraw.Draw(s1)
    d1.rectangle((0, 0, W, 8), fill=(16, 185, 129))

    d1.rounded_rectangle((60, 50, 420, 86), radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
    d1.text((75, 60), "PROJECT 6 • AI ENGINEERING PORTFOLIO", fill=(52, 211, 153), font=f_badge)
    d1.text((W - 160, 60), "Slide 1 of 8", fill=(148, 163, 184), font=f_badge)

    d1.text((60, 115), "Local Voice AI Pipeline\n(OpenAI Realtime Ready)", fill=(248, 250, 252), font=f_hero, spacing=10)
    d1.text((60, 235), "Speech In -> VAD -> STT -> Local LLM -> TTS -> Speech Out (Full-Duplex WebSockets)", fill=(148, 163, 184), font=f_sub)

    cards = [
        ("01", "Adaptive Spectral / Silero VAD", "Detects voiced speech boundaries in 20ms frames and triggers instant barge-in cancellation.", (16, 185, 129)),
        ("02", "Local Whisper STT Cascade", "Transcribes PCM16 audio via faster-whisper int8, HTTP Whisper, or multimodal fallback.", (56, 189, 248)),
        ("03", "Sentence-Chunked Streaming LLM", "Connects locally to Ollama (llama3.2) and flushes complete sentences early to TTS.", (168, 85, 247)),
        ("04", "OpenAI Realtime /v1/realtime WS", "Full-duplex bidirectional event protocol emitting audio.delta PCM16 frames in real time.", (245, 158, 11)),
    ]

    card_w, card_h = 460, 175
    positions = [(60, 290), (560, 290), (60, 485), (560, 485)]

    for (c_num, c_title, c_desc, c_accent), (cx, cy) in zip(cards, positions):
        d1.rounded_rectangle((cx, cy, cx + card_w, cy + card_h), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
        d1.rounded_rectangle((cx + 18, cy + 18, cx + 58, cy + 46), radius=6, fill=(30, 41, 59), outline=c_accent)
        d1.text((cx + 28, cy + 24), c_num, fill=c_accent, font=f_badge)
        d1.text((cx + 70, cy + 22), c_title, fill=(248, 250, 252), font=f_card_title)
        draw_wrapped_text(d1, c_desc, f_sub, (148, 163, 184), cx + 20, cy + 68, card_w - 40, line_spacing=5)

    d1.rounded_rectangle((60, 685, W - 60, 835), radius=16, fill=(17, 24, 39), outline=(16, 185, 129), width=2)
    d1.text((90, 708), "PRIVACY-FIRST REAL-TIME CONVERSATIONAL VOICE ARCHITECTURE", fill=(52, 211, 153), font=f_badge)
    d1.text((90, 736), "Swipe through to explore how adaptive frame VAD, sentence-chunked LLM streaming,\n24kHz PCM synthesis, and barge-in cancellation cut voice turnaround latency.", fill=(226, 232, 240), font=f_sub, spacing=6)
    d1.text((90, 794), "FastAPI • WebSockets • NumPy VAD • faster-whisper • Ollama • Kokoro/Piper • Docker", fill=(148, 163, 184), font=f_footer)

    d1.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d1.text((60, H - 65), "Source Code: github.com/jayshreeganesh/voice-ai-pipeline", fill=(100, 116, 139), font=f_footer)
    d1.text((W - 270, H - 65), "Swipe for Challenge ->", fill=(52, 211, 153), font=f_pill)
    s1.save(os.path.join(output_slides_dir, "slide_1.png"))
    slides.append(s1)

    # ==========================================
    # SLIDE 2: CLOUD LOCK-IN VS LOCAL REALTIME
    # ==========================================
    s2 = Image.new("RGB", (W, H), (11, 17, 32))
    d2 = ImageDraw.Draw(s2)
    d2.rounded_rectangle((60, 50, 270, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d2.text((75, 57), "PILLAR 01: THE CHALLENGE", fill=(52, 211, 153), font=f_badge)
    d2.text((W - 160, 57), "Slide 2 of 8", fill=(148, 163, 184), font=f_badge)

    d2.text((60, 100), "Why Turn-Based Cloud Voice Bots Feel Robotic", fill=(248, 250, 252), font=f_title)
    d2.text((60, 142), "Waiting for full audio upload, full LLM completion, and full MP3 generation creates dead air.", fill=(148, 163, 184), font=f_sub)

    # Left Column
    d2.rounded_rectangle((60, 195, 520, 765), radius=14, fill=(15, 23, 42), outline=(239, 68, 68), width=2)
    d2.text((85, 218), "NAIVE TURN-BY-TURN", fill=(244, 63, 94), font=f_card_title)
    d2.rounded_rectangle((355, 216, 495, 244), radius=6, fill=(69, 10, 10))
    d2.text((370, 222), "HIGH LATENCY", fill=(248, 113, 113), font=f_badge)
    d2.text((85, 256), "Bottlenecks in naive voice wrappers:", fill=(148, 163, 184), font=f_sub)

    bad_items = [
        ("Serial Blocking Wait", "Waits until every LLM token finishes before sending a single byte to text-to-speech."),
        ("Audio Privacy Leaks", "Streams sensitive voice recordings and enterprise conversations to third-party servers."),
        ("Zero Barge-In Support", "Keeps talking over the user even when interrupted mid-sentence."),
        ("Vendor API Lock-In", "Expensive per-minute Realtime charges with brittle proprietary SDK dependencies.")
    ]
    for idx, (btitle, bdesc) in enumerate(bad_items):
        iy = 295 + idx * 110
        d2.rounded_rectangle((85, iy, 495, iy + 96), radius=8, fill=(30, 41, 59))
        d2.text((100, iy + 14), f"- {btitle}", fill=(254, 202, 202), font=f_pill)
        draw_wrapped_text(d2, bdesc, f_pill_sub, (203, 213, 225), 100, iy + 42, 380, line_spacing=4)

    # Right Column
    d2.rounded_rectangle((560, 195, 1020, 765), radius=14, fill=(15, 23, 42), outline=(16, 185, 129), width=2)
    d2.text((585, 218), "LOCAL STREAMING VOICE", fill=(52, 211, 153), font=f_card_title)
    d2.rounded_rectangle((840, 216, 995, 244), radius=6, fill=(6, 78, 59))
    d2.text((858, 222), "FULL-DUPLEX WS", fill=(110, 231, 183), font=f_badge)
    d2.text((585, 256), "Production engineering optimizations:", fill=(148, 163, 184), font=f_sub)

    good_items = [
        ("Sentence Chunk Streaming", "Streams LLM tokens into TTS at sentence boundaries for sub-second first audio."),
        ("100% Local-First Stack", "Supports Silero/Spectral VAD, faster-whisper, Ollama, and Kokoro/Piper offline."),
        ("Instant Barge-In Cancel", "Server VAD cancels active response tasks the millisecond new user speech starts."),
        ("OpenAI Realtime Protocol", "Drop-in /v1/realtime WebSocket event schema with modular local/cloud fallback.")
    ]
    for idx, (gtitle, gdesc) in enumerate(good_items):
        iy = 295 + idx * 110
        d2.rounded_rectangle((585, iy, 995, iy + 96), radius=8, fill=(30, 41, 59))
        d2.text((600, iy + 14), f"+ {gtitle}", fill=(187, 247, 208), font=f_pill)
        draw_wrapped_text(d2, gdesc, f_pill_sub, (203, 213, 225), 600, iy + 42, 380, line_spacing=4)

    d2.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d2.text((60, H - 65), "Natural conversational turn-taking engineered from raw 24kHz PCM16 frames.", fill=(100, 116, 139), font=f_footer)
    d2.text((W - 270, H - 65), "Next: Stage 1 VAD ->", fill=(52, 211, 153), font=f_pill)
    s2.save(os.path.join(output_slides_dir, "slide_2.png"))
    slides.append(s2)

    # ==========================================
    # SLIDE 3: ADAPTIVE VAD ENGINE
    # ==========================================
    s3 = Image.new("RGB", (W, H), (11, 17, 32))
    d3 = ImageDraw.Draw(s3)
    d3.rounded_rectangle((60, 50, 290, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d3.text((75, 57), "PILLAR 02: STAGE 1 — VAD", fill=(52, 211, 153), font=f_badge)
    d3.text((W - 160, 57), "Slide 3 of 8", fill=(148, 163, 184), font=f_badge)

    d3.text((60, 100), "Adaptive Spectral VAD & Barge-In Gate", fill=(248, 250, 252), font=f_title)
    d3.text((60, 142), "Filtering ambient room noise from true speech before touching Whisper or the LLM.", fill=(148, 163, 184), font=f_sub)

    vad_cards = [
        ("20MS FRAMES", "RMS Energy & Ambient Noise Floor", "Computes per-frame signal energy relative to the 15th-percentile background floor.", "snr_score = (rms - noise_floor * 1.5) / max(noise_floor * 4.0, 0.03)", (16, 185, 129)),
        ("ZCR GATE", "Zero-Crossing Rate Speech Filter", "Rejects DC electrical hum and ultrasonic hiss outside normal human ZCR [0.004, 0.60].", "zcr_gate = (zcr >= 0.004) & (zcr <= 0.60)", (56, 189, 248)),
        ("SMOOTHING", "180ms Hangover Padding", "Merges natural brief pauses between words so sentences never fragment prematurely.", "if silence_run <= hangover_frames: smoothed[i] = True", (168, 85, 247)),
        ("BARGE-IN", "Real-Time Turn Interruption", "Cancels active TTS streaming tasks immediately when input_audio_buffer.speech_started fires.", "await self._cancel_active_response()  # emits response.cancelled", (239, 68, 68)),
    ]

    for idx, (tag, title, desc, code, col) in enumerate(vad_cards):
        cy = 195 + idx * 145
        d3.rounded_rectangle((60, cy, W - 60, cy + 130), radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
        t_box = f_badge.getbbox(tag)
        bw = (t_box[2] - t_box[0]) + 26
        d3.rounded_rectangle((78, cy + 14, 78 + bw, cy + 40), radius=6, fill=(30, 41, 59), outline=col)
        d3.text((91, cy + 19), tag, fill=col, font=f_badge)
        d3.text((78 + bw + 16, cy + 16), title, fill=(248, 250, 252), font=f_card_title)
        d3.text((78, cy + 48), desc, fill=(148, 163, 184), font=f_sub)
        d3.rounded_rectangle((78, cy + 80, W - 78, cy + 116), radius=6, fill=(30, 41, 59))
        d3.text((95, cy + 90), code, fill=(110, 231, 183), font=f_mono_sm)

    d3.rounded_rectangle((60, 790, W - 60, 860), radius=10, fill=(17, 24, 39), outline=(16, 185, 129))
    d3.text((85, 805), "SILENCE SHORT-CIRCUIT SAVES GPU & API COMPUTE", fill=(52, 211, 153), font=f_badge)
    d3.text((85, 830), "Silent audio triggers vad-silence-gate in <1ms without wasting STT or LLM inference cycles.", fill=(226, 232, 240), font=f_sub)

    d3.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d3.text((60, H - 65), "Optional Silero VAD torch/ONNX hook supported via LOCAL_VAD_ENGINE=silero.", fill=(100, 116, 139), font=f_footer)
    d3.text((W - 270, H - 65), "Next: STT + LLM ->", fill=(52, 211, 153), font=f_pill)
    s3.save(os.path.join(output_slides_dir, "slide_3.png"))
    slides.append(s3)

    # ==========================================
    # SLIDE 4: MULTI-BACKEND STT & LLM STREAMING
    # ==========================================
    s4 = Image.new("RGB", (W, H), (11, 17, 32))
    d4 = ImageDraw.Draw(s4)
    d4.rounded_rectangle((60, 50, 320, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d4.text((75, 57), "PILLAR 03: STT + STREAMING LLM", fill=(56, 189, 248), font=f_badge)
    d4.text((W - 160, 57), "Slide 4 of 8", fill=(148, 163, 184), font=f_badge)

    d4.text((60, 100), "Local-First STT & Sentence-Chunked Reasoning", fill=(248, 250, 252), font=f_title)
    d4.text((60, 142), "Graceful local-to-cloud cascade keeps voice pipelines running everywhere.", fill=(148, 163, 184), font=f_sub)

    cascade_cards = [
        ("01", "STT Tier 1: faster-whisper (Local INT8)", "Zero-network CPU/GPU transcription using quantized CTranslate2 Whisper weights at 16kHz.", (56, 189, 248)),
        ("02", "STT Tier 2: Local HTTP / Gemini Audio Fallback", "Calls local whisper.cpp endpoints or Gemini 2.0 Flash audio part decoding cleanly.", (14, 165, 233)),
        ("03", "LLM Tier 1: Local Ollama / vLLM Streaming", "Streams NDJSON tokens from localhost:11434 (llama3.2) with rolling 12-turn memory.", (168, 85, 247)),
        ("04", "Sentence-Boundary TTS Flush Optimization", "Splits token streams on punctuation [.!?] so TTS speaks Sentence 1 while Sentence 2 generates.", (16, 185, 129))
    ]

    for idx, (num, title, desc, col) in enumerate(cascade_cards):
        sy = 195 + idx * 140
        d4.rounded_rectangle((60, sy, W - 60, sy + 120), radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
        d4.rounded_rectangle((78, sy + 14, 118, sy + 42), radius=6, fill=(30, 41, 59), outline=col)
        d4.text((88, sy + 19), num, fill=col, font=f_badge)
        d4.text((130, sy + 16), title, fill=(248, 250, 252), font=f_card_title)
        draw_wrapped_text(d4, desc, f_sub, (148, 163, 184), 78, sy + 50, W - 156, line_spacing=4)

    d4.rounded_rectangle((60, 780, W - 60, 860), radius=12, fill=(17, 24, 39), outline=(168, 85, 247))
    d4.text((85, 800), "BUILT-IN SESSION MEMORY BOUNDING", fill=(192, 132, 252), font=f_badge)
    d4.text((85, 825), "Tracks multi-turn dialogue context per session_id while bounding history for consistent TTFT.", fill=(226, 232, 240), font=f_sub)

    d4.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d4.text((60, H - 65), "Linear audio resampling converts 48kHz browser mic -> 24kHz Realtime -> 16kHz Whisper.", fill=(100, 116, 139), font=f_footer)
    d4.text((W - 270, H - 65), "Next: Realtime Spec ->", fill=(52, 211, 153), font=f_pill)
    s4.save(os.path.join(output_slides_dir, "slide_4.png"))
    slides.append(s4)

    # ==========================================
    # SLIDE 5: OPENAI REALTIME PROTOCOL (/v1/realtime)
    # ==========================================
    s5 = Image.new("RGB", (W, H), (11, 17, 32))
    d5 = ImageDraw.Draw(s5)
    d5.rounded_rectangle((60, 50, 320, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d5.text((75, 57), "PILLAR 04: REALTIME PROTOCOL", fill=(52, 211, 153), font=f_badge)
    d5.text((W - 160, 57), "Slide 5 of 8", fill=(148, 163, 184), font=f_badge)

    d5.text((60, 100), "OpenAI Realtime API Compatible WebSockets", fill=(248, 250, 252), font=f_title)
    d5.text((60, 142), "Standardized bidirectional JSON + base64 PCM16 event stream on ws://host/v1/realtime.", fill=(148, 163, 184), font=f_sub)

    d5.rounded_rectangle((60, 195, W - 60, 770), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    d5.rounded_rectangle((60, 195, W - 60, 255), radius=14, fill=(30, 41, 59))
    d5.text((85, 215), "REALTIME EVENT HANDSHAKE LOG", fill=(248, 250, 252), font=f_card_title)
    d5.rounded_rectangle((795, 214, 995, 240), radius=6, fill=(6, 78, 59))
    d5.text((810, 220), "24KHZ PCM16 MONO", fill=(110, 231, 183), font=f_badge)

    events = [
        ("SERVER ->", "session.created", '{"session": {"id": "sess_a1b2", "voice": "alloy", "turn_detection": "server_vad"}}', (52, 211, 153)),
        ("CLIENT <-", "session.update", '{"session": {"voice": "nova", "instructions": "Reply in crisp sentences"}}', (56, 189, 248)),
        ("CLIENT <-", "input_audio_buffer.append", '{"audio": "<base64 PCM16 frame chunks>"}', (56, 189, 248)),
        ("SERVER ->", "input_audio_buffer.speech_started", '{"audio_start_ms": 180, "barge_in_cancelled": true}', (251, 191, 36)),
        ("SERVER ->", "response.audio_transcript.delta", '{"delta": "Your local voice AI pipeline is active. "}', (52, 211, 153)),
        ("SERVER ->", "response.audio.delta", '{"delta": "<base64 PCM16 100ms chunk (4800 bytes)>"}', (192, 132, 252)),
        ("SERVER ->", "response.done", '{"status": "completed", "telemetry": {"llm_backend": "ollama"}}', (52, 211, 153)),
    ]

    for idx, (direction, etype, payload, col) in enumerate(events):
        ey = 275 + idx * 68
        d5.rounded_rectangle((85, ey, W - 85, ey + 56), radius=8, fill=(11, 17, 32), outline=(30, 41, 59))
        d5.text((100, ey + 10), direction, fill=col, font=f_badge)
        d5.text((200, ey + 9), etype, fill=(248, 250, 252), font=f_mono)
        d5.text((200, ey + 32), payload, fill=(148, 163, 184), font=f_mono_sm)

    d5.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d5.text((60, H - 65), "Protocol parity allows Realtime SDK clients to point directly at your local server.", fill=(100, 116, 139), font=f_footer)
    d5.text((W - 270, H - 65), "Next: Local TTS ->", fill=(52, 211, 153), font=f_pill)
    s5.save(os.path.join(output_slides_dir, "slide_5.png"))
    slides.append(s5)

    # ==========================================
    # SLIDE 6: LOCAL TTS & STAGE TELEMETRY
    # ==========================================
    s6 = Image.new("RGB", (W, H), (11, 17, 32))
    d6 = ImageDraw.Draw(s6)
    d6.rounded_rectangle((60, 50, 320, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d6.text((75, 57), "PILLAR 05: TTS & TELEMETRY", fill=(245, 158, 11), font=f_badge)
    d6.text((W - 160, 57), "Slide 6 of 8", fill=(148, 163, 184), font=f_badge)

    d6.text((60, 100), "24kHz TTS Synthesis & Latency Waterfall", fill=(248, 250, 252), font=f_title)
    d6.text((60, 142), "Every turn reports exact millisecond cost across VAD, STT, LLM reasoning, and audio out.", fill=(148, 163, 184), font=f_sub)

    # Voice Profiles Table
    d6.rounded_rectangle((60, 195, W - 60, 500), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    d6.rounded_rectangle((60, 195, W - 60, 250), radius=14, fill=(30, 41, 59))
    d6.text((85, 213), "TTS BACKENDS & VOICE PRESETS", fill=(248, 250, 252), font=f_card_title)

    tts_rows = [
        ("Kokoro ONNX (Local)", "ENABLE_KOKORO_TTS=true", "High-fidelity 24kHz local neural voices (af_heart / am_adam)"),
        ("Piper HTTP TTS", "LOCAL_TTS_URL", "Fast embedded Raspberry/CPU neural voice microservice"),
        ("Formant PCM24k", "Zero-Dependency", "Prosodic multi-formant fallback (alloy, echo, nova, onyx, shimmer)"),
    ]
    for idx, (backend, flag, desc) in enumerate(tts_rows):
        ry = 270 + idx * 72
        t_box = f_pill.getbbox(backend)
        bw = (t_box[2] - t_box[0]) + 28
        d6.rounded_rectangle((85, ry, 85 + bw, ry + 34), radius=6, fill=(30, 41, 59), outline=(245, 158, 11))
        d6.text((99, ry + 7), backend, fill=(251, 191, 36), font=f_pill)
        d6.text((85 + bw + 18, ry + 8), flag, fill=(56, 189, 248), font=f_mono_sm)
        d6.text((85, ry + 42), desc, fill=(203, 213, 225), font=f_sub)

    # Latency Waterfall Graphic
    d6.rounded_rectangle((60, 525, W - 60, 775), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    d6.text((85, 550), "STAGE-BY-STAGE TELEMETRY WATERFALL", fill=(52, 211, 153), font=f_badge)

    stages = [
        ("1. Adaptive VAD", "~1.4 ms", 120, (16, 185, 129)),
        ("2. STT Decode", "~90 - 250 ms", 280, (56, 189, 248)),
        ("3. Streaming LLM", "~180 ms TTFT", 340, (168, 85, 247)),
        ("4. PCM24k TTS", "~35 - 120 ms", 220, (245, 158, 11)),
    ]
    for idx, (sname, stime, bar_w, scol) in enumerate(stages):
        sy = 588 + idx * 44
        d6.text((85, sy), sname, fill=(226, 232, 240), font=f_pill)
        d6.rounded_rectangle((280, sy + 2, 280 + bar_w, sy + 22), radius=6, fill=scol)
        d6.text((280 + bar_w + 18, sy + 1), stime, fill=(148, 163, 184), font=f_mono)

    d6.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d6.text((60, H - 65), "Returns standard RIFF WAVE (24kHz mono PCM16) playable in any audio engine.", fill=(100, 116, 139), font=f_footer)
    d6.text((W - 270, H - 65), "Next: Voice Studio UI ->", fill=(52, 211, 153), font=f_pill)
    s6.save(os.path.join(output_slides_dir, "slide_6.png"))
    slides.append(s6)

    # ==========================================
    # SLIDE 7: VOICE STUDIO PLAYGROUND UI
    # ==========================================
    s7 = Image.new("RGB", (W, H), (11, 17, 32))
    d7 = ImageDraw.Draw(s7)
    d7.rounded_rectangle((60, 50, 310, 80), radius=6, fill=(30, 41, 59), outline=(51, 65, 85))
    d7.text((75, 57), "PILLAR 06: VOICE STUDIO UI", fill=(52, 211, 153), font=f_badge)
    d7.text((W - 160, 57), "Slide 7 of 8", fill=(148, 163, 184), font=f_badge)

    d7.text((60, 100), "Interactive Voice Studio & WS Inspector", fill=(248, 250, 252), font=f_title)
    d7.text((60, 142), "Test live microphone speech or mic-less presets with real-time OpenAI Realtime telemetry.", fill=(148, 163, 184), font=f_sub)

    ui_cards = [
        ("01", "Live Mic Capture & Waveform Canvas", "Records browser microphone audio via Web Audio API, draws real-time waveform, and encodes PCM16 WAV.", (16, 185, 129)),
        ("02", "Zero-Mic Simulator & Sample WAV Mode", "Includes one-click server WAV streaming and text presets so anyone can test immediately.", (56, 189, 248)),
        ("03", "Barge-In Cancel & Voice Selector", "Interrupt streaming turns mid-flight and switch between 5 calibrated voice pitch profiles.", (239, 68, 68)),
        ("04", "Live /v1/realtime JSON Event Console", "Inspect every inbound and outbound OpenAI Realtime WebSocket event frame as it streams.", (168, 85, 247)),
    ]

    for idx, (unum, utitle, udesc, uaccent) in enumerate(ui_cards):
        uy = 195 + idx * 140
        d7.rounded_rectangle((60, uy, W - 60, uy + 120), radius=12, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
        d7.rounded_rectangle((78, uy + 14, 118, uy + 42), radius=6, fill=(30, 41, 59), outline=uaccent)
        d7.text((88, uy + 19), unum, fill=uaccent, font=f_badge)
        d7.text((130, uy + 16), utitle, fill=(248, 250, 252), font=f_card_title)
        draw_wrapped_text(d7, udesc, f_sub, (148, 163, 184), 78, uy + 50, W - 156, line_spacing=4)

    d7.rounded_rectangle((60, 780, W - 60, 860), radius=12, fill=(17, 24, 39), outline=(16, 185, 129))
    d7.text((85, 800), "DOCKER COMPOSE + OLLAMA READY", fill=(52, 211, 153), font=f_badge)
    d7.text((85, 825), "Run 'docker compose up' for a 100% private offline Voice AI stack with Ollama llama3.2.", fill=(226, 232, 240), font=f_sub)

    d7.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d7.text((60, H - 65), "Repository: github.com/jayshreeganesh/voice-ai-pipeline", fill=(100, 116, 139), font=f_footer)
    d7.text((W - 270, H - 65), "Next: Architecture ->", fill=(52, 211, 153), font=f_pill)
    s7.save(os.path.join(output_slides_dir, "slide_7.png"))
    slides.append(s7)

    # ==========================================
    # SLIDE 8: ARCHITECTURE & LINKS (CTA)
    # ==========================================
    s8 = Image.new("RGB", (W, H), (11, 17, 32))
    d8 = ImageDraw.Draw(s8)
    d8.rounded_rectangle((60, 50, 360, 84), radius=8, fill=(30, 41, 59), outline=(51, 65, 85))
    d8.text((75, 59), "ARCHITECTURE & PRODUCTION STACK", fill=(52, 211, 153), font=f_badge)
    d8.text((W - 160, 59), "Slide 8 of 8", fill=(148, 163, 184), font=f_badge)

    d8.text((60, 105), "Full-Stack Voice AI Architecture", fill=(248, 250, 252), font=f_hero)
    d8.text((60, 168), "Open-source local-first Voice AI microservice implementing VAD + STT + LLM + TTS.", fill=(148, 163, 184), font=f_sub)

    d8.rounded_rectangle((60, 215, W - 60, 385), radius=14, fill=(15, 23, 42), outline=(51, 65, 85), width=2)
    d8.text((85, 235), "REALTIME AUDIO DATA FLOW", fill=(52, 211, 153), font=f_badge)
    steps = [
        ("Speech In", "Mic PCM16\nor WAV Upload"),
        ("VAD Gate", "20ms Frames\n& Barge-In"),
        ("Local STT", "faster-whisper\n/ Multimodal"),
        ("LLM Stream", "Ollama / Gemini\nSentences"),
        ("Speech Out", "24kHz PCM\naudio.delta")
    ]
    step_w = 165
    for idx, (stitle, ssub) in enumerate(steps):
        sx = 85 + idx * (step_w + 22)
        d8.rounded_rectangle((sx, 265, sx + step_w, 360), radius=10, fill=(30, 41, 59), outline=(16, 185, 129) if idx==4 else (51, 65, 85))
        d8.text((sx + 10, 280), stitle, fill=(248, 250, 252), font=f_pill)
        d8.text((sx + 10, 310), ssub, fill=(148, 163, 184), font=f_pill_sub, spacing=3)
        if idx < len(steps) - 1:
            d8.text((sx + step_w + 6, 305), "->", fill=(52, 211, 153), font=f_pill)

    d8.rounded_rectangle((60, 415, W - 60, 795), radius=16, fill=(17, 24, 39), outline=(16, 185, 129), width=2)
    d8.text((90, 440), "EXPLORE THE PROJECT & SOURCE CODE", fill=(52, 211, 153), font=f_badge)

    links = [
        ("GitHub Repository (Local Ollama + Realtime WS)", "https://github.com/jayshreeganesh/voice-ai-pipeline", "Complete source code, Dockerfile, docker-compose.yml, 10/10 tests & README."),
        ("Voice Studio Interactive Playground", "https://voice-ai-pipeline-vyer.onrender.com/", "Test microphone capture, server sample WAVs, barge-in & latency waterfall."),
        ("Swagger OpenAPI Documentation", "https://voice-ai-pipeline-vyer.onrender.com/docs", "REST endpoints for /voice/turn, /vad/analyze, /tts/synthesize & /v1/realtime.")
    ]

    for idx, (ltitle, lurl, ldesc) in enumerate(links):
        ly = 475 + idx * 98
        d8.rounded_rectangle((85, ly, W - 85, ly + 85), radius=10, fill=(15, 23, 42), outline=(51, 65, 85))
        d8.text((105, ly + 14), ltitle, fill=(248, 250, 252), font=f_pill)
        d8.text((105, ly + 38), lurl, fill=(56, 189, 248), font=f_mono)
        d8.text((105, ly + 60), ldesc, fill=(148, 163, 184), font=f_pill_sub)

    d8.text((60, 825), "Would you run voice AI locally with Ollama or rely on cloud Realtime APIs? Let's discuss!", fill=(226, 232, 240), font=f_sub)

    d8.line((60, H - 90, W - 60, H - 90), fill=(30, 41, 59), width=1)
    d8.text((60, H - 65), "AI Engineering Portfolio • Project 6 • FastAPI + WebSockets + Ollama + Docker", fill=(100, 116, 139), font=f_footer)
    d8.text((W - 300, H - 65), "Follow & Connect on LinkedIn", fill=(52, 211, 153), font=f_pill)
    s8.save(os.path.join(output_slides_dir, "slide_8.png"))
    slides.append(s8)

    first_slide = slides[0]
    first_slide.save(output_pdf, "PDF", resolution=150.0, save_all=True, append_images=slides[1:])
    print(f"SUCCESS: Generated {len(slides)} slides into {output_pdf}")


if __name__ == "__main__":
    create_carousel()

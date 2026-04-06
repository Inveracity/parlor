"""Parlor — on-device, real-time multimodal AI (voice + vision)."""

import asyncio
import base64
import json
import os
import platform
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import uvicorn
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

import litert_lm
import tts

HF_REPO = "litert-community/gemma-4-E2B-it-litert-lm"
HF_FILENAME = "gemma-4-E2B-it.litertlm"


def resolve_model_path() -> str:
    path = os.environ.get("MODEL_PATH", "")
    if path:
        return path
    from huggingface_hub import hf_hub_download
    print(f"Downloading {HF_REPO}/{HF_FILENAME} (first run only)...")
    return hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)


MODEL_PATH = resolve_model_path()
ENABLE_VISION = os.environ.get("ENABLE_VISION", "0").lower() in ("1", "true", "yes")
LLM_TIMEOUT_SEC = float(os.environ.get("LLM_TIMEOUT_SEC", "90"))

if ENABLE_VISION:
    SYSTEM_PROMPT = (
        "You are a friendly, conversational AI assistant. The user is talking to you "
        "through a microphone and showing you their camera. "
        "You MUST always use the respond_to_user tool to reply. "
        "First transcribe exactly what the user said, then write your response."
    )
else:
    SYSTEM_PROMPT = (
        "You are a friendly, conversational AI assistant. The user is talking to you "
        "through a microphone. "
        "You MUST always use the respond_to_user tool to reply. "
        "First transcribe exactly what the user said, then write your response."
    )

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')

# Limit concurrent TTS operations to prevent CPU memory exhaustion
tts_semaphore = asyncio.Semaphore(1)

engine = None
tts_backend = None


def parse_backend(value: str, default: litert_lm.Backend, label: str) -> litert_lm.Backend:
    """Parse backend string from env var to LiteRT backend enum."""
    if not value:
        return default
    value_lc = value.strip().lower()
    if value_lc == "cpu":
        return litert_lm.Backend.CPU
    if value_lc == "gpu":
        return litert_lm.Backend.GPU
    print(f"Invalid {label}={value!r}; expected 'cpu' or 'gpu'. Using default.", flush=True)
    return default


def load_models():
    global engine, tts_backend
    print(f"Loading Gemma 4 E2B from {MODEL_PATH}...")

    default_main_backend = litert_lm.Backend.CPU if platform.system() == "Linux" else litert_lm.Backend.GPU
    main_backend = parse_backend(os.environ.get("MAIN_BACKEND", ""), default_main_backend, "MAIN_BACKEND")
    audio_backend = parse_backend(os.environ.get("AUDIO_BACKEND", ""), litert_lm.Backend.CPU, "AUDIO_BACKEND")

    engine_kwargs = {
        "backend": main_backend,
        "audio_backend": audio_backend,
    }
    if ENABLE_VISION:
        vision_backend = parse_backend(os.environ.get("VISION_BACKEND", ""), main_backend, "VISION_BACKEND")
        engine_kwargs["vision_backend"] = vision_backend

    print(
        "Backends: "
        f"main={engine_kwargs['backend'].name.lower()} "
        f"audio={engine_kwargs['audio_backend'].name.lower()} "
        f"vision={engine_kwargs.get('vision_backend', litert_lm.Backend.CPU).name.lower() if ENABLE_VISION else 'disabled'}",
        flush=True,
    )

    engine = litert_lm.Engine(MODEL_PATH, **engine_kwargs)
    engine.__enter__()
    print(f"Engine loaded (vision: {'enabled' if ENABLE_VISION else 'disabled'}).")

    tts_backend = tts.load()


@asynccontextmanager
async def lifespan(app):
    await asyncio.get_event_loop().run_in_executor(None, load_models)
    yield


app = FastAPI(lifespan=lifespan)


def save_temp(data: bytes, suffix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name


def split_sentences(text: str) -> list[str]:
    """Split text into sentences for streaming TTS."""
    parts = SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()]


@app.get("/")
async def root():
    return HTMLResponse(content=(Path(__file__).parent / "index.html").read_text())


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    # Per-connection tool state captured via closure
    tool_result = {}

    def respond_to_user(transcription: str, response: str) -> str:
        """Respond to the user's voice message.

        Args:
            transcription: Exact transcription of what the user said in the audio.
            response: Your conversational response to the user. Keep it to 1-4 short sentences.
        """
        tool_result["transcription"] = transcription
        tool_result["response"] = response
        return "OK"

    conversation = engine.create_conversation(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
        tools=[respond_to_user],
    )
    conversation.__enter__()

    interrupted = asyncio.Event()
    msg_queue = asyncio.Queue()

    async def receiver():
        """Receive messages from WebSocket and route them."""
        try:
            while True:
                raw = await ws.receive_text()
                msg = json.loads(raw)
                if msg.get("type") == "interrupt":
                    interrupted.set()
                    print("Client interrupted")
                else:
                    await msg_queue.put(msg)
        except WebSocketDisconnect:
            await msg_queue.put(None)

    recv_task = asyncio.create_task(receiver())

    try:
        while True:
            msg = await msg_queue.get()
            if msg is None:
                break

            audio_path = image_path = None
            interrupted.clear()

            try:
                if msg.get("audio"):
                    audio_path = save_temp(base64.b64decode(msg["audio"]), ".wav")
                if msg.get("image") and ENABLE_VISION:
                    image_path = save_temp(base64.b64decode(msg["image"]), ".jpg")

                # Build multimodal content
                content = []
                if audio_path:
                    content.append({"type": "audio", "path": os.path.abspath(audio_path)})
                if image_path:
                    content.append({"type": "image", "path": os.path.abspath(image_path)})

                if audio_path and image_path:
                    content.append({"type": "text", "text": "The user just spoke to you (audio) while showing their camera (image). Respond to what they said, referencing what you see if relevant."})
                elif audio_path:
                    content.append({"type": "text", "text": "The user just spoke to you. Respond to what they said."})
                elif image_path:
                    content.append({"type": "text", "text": "The user is showing you their camera. Describe what you see."})
                else:
                    content.append({"type": "text", "text": msg.get("text", "Hello!")})

                # LLM inference
                t0 = time.time()
                tool_result.clear()

                try:
                    response = await asyncio.wait_for(
                        asyncio.get_event_loop().run_in_executor(
                            None, lambda: conversation.send_message({"role": "user", "content": content})
                        ),
                        timeout=LLM_TIMEOUT_SEC,
                    )
                except asyncio.TimeoutError:
                    print(f"LLM timed out after {LLM_TIMEOUT_SEC:.0f}s", flush=True)
                    await ws.send_text(json.dumps({
                        "type": "error",
                        "error": f"LLM timed out after {LLM_TIMEOUT_SEC:.0f}s",
                    }))
                    continue
                llm_time = time.time() - t0

                # Extract response from tool call or fallback to raw text
                if tool_result:
                    strip = lambda s: s.replace('<|"|>', "").strip()
                    transcription = strip(tool_result.get("transcription", ""))
                    text_response = strip(tool_result.get("response", ""))
                    print(f"LLM ({llm_time:.2f}s) [tool] heard: {transcription!r} → {text_response}")
                else:
                    transcription = None
                    text_response = response["content"][0]["text"]
                    print(f"LLM ({llm_time:.2f}s) [no tool]: {text_response}")

                if interrupted.is_set():
                    print("Interrupted after LLM, skipping response")
                    continue

                reply = {"type": "text", "text": text_response, "llm_time": round(llm_time, 2)}
                if transcription:
                    reply["transcription"] = transcription
                await ws.send_text(json.dumps(reply))

                if interrupted.is_set():
                    print("Interrupted before TTS, skipping audio")
                    continue

                # Streaming TTS: split into sentences and send chunks progressively
                sentences = split_sentences(text_response)
                if not sentences:
                    sentences = [text_response]

                tts_start = time.time()

                # Signal start of audio stream
                await ws.send_text(json.dumps({
                    "type": "audio_start",
                    "sample_rate": tts_backend.sample_rate,
                    "sentence_count": len(sentences),
                }))

                for i, sentence in enumerate(sentences):
                    if interrupted.is_set():
                        print(f"Interrupted during TTS (sentence {i+1}/{len(sentences)})")
                        break

                    try:
                        # Generate audio for this sentence (with concurrency limit)
                        async with tts_semaphore:
                            pcm = await asyncio.get_event_loop().run_in_executor(
                                None, lambda s=sentence: tts_backend.generate(s)
                            )

                        if interrupted.is_set():
                            break

                        # Convert to 16-bit PCM and send as base64
                        pcm_int16 = (pcm * 32767).clip(-32768, 32767).astype(np.int16)
                        await ws.send_text(json.dumps({
                            "type": "audio_chunk",
                            "audio": base64.b64encode(pcm_int16.tobytes()).decode(),
                            "index": i,
                        }))
                    except Exception as e:
                        print(f"TTS error on sentence {i+1}/{len(sentences)}: {e}")
                        await ws.send_text(json.dumps({
                            "type": "audio_error",
                            "index": i,
                            "error": str(e),
                        }))
                        break

                tts_time = time.time() - tts_start

                if not interrupted.is_set():
                    await ws.send_text(json.dumps({
                        "type": "audio_end",
                        "tts_time": round(tts_time, 2),
                    }))

            finally:
                for p in [audio_path, image_path]:
                    if p and os.path.exists(p):
                        os.unlink(p)

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        recv_task.cancel()
        conversation.__exit__(None, None, None)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

"""Parlor — web server for real-time multimodal AI (voice + vision)."""

import asyncio
import base64
import json
import os
import re
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

import notes
import tools
from ai import AIEngine, ENABLE_VISION, LLM_TIMEOUT_SEC, SYSTEM_PROMPT

SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])\s+')

tts_semaphore = asyncio.Semaphore(1)

ai_engine = AIEngine()


@asynccontextmanager
async def lifespan(app):
    await asyncio.get_event_loop().run_in_executor(None, ai_engine.load)
    yield
    ai_engine.close()


app = FastAPI(lifespan=lifespan)


def save_temp(data: bytes, suffix: str) -> str:
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name


def split_sentences(text: str) -> list[str]:
    parts = SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in parts if s.strip()]


@app.get("/")
async def root():
    return HTMLResponse(content=(Path(__file__).parent / "index.html").read_text())


@app.get("/notes")
async def get_notes():
    return notes.load()


@app.delete("/notes/{index}")
async def delete_note(index: int):
    all_notes = notes.load()
    if 0 <= index < len(all_notes):
        all_notes.pop(index)
        notes.save(all_notes)
        return {"ok": True}
    from fastapi import HTTPException
    raise HTTPException(status_code=404, detail="Note not found")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    await ws.send_text(json.dumps({
        "type": "config",
        "vision_enabled": ENABLE_VISION,
    }))

    conv_tools = tools.ConversationTools()

    assert ai_engine.engine is not None  # loaded in lifespan
    conversation = ai_engine.engine.create_conversation(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
        tools=[conv_tools.respond_to_user, conv_tools.write_note, conv_tools.list_notes],
    )
    conversation.__enter__()

    interrupted = asyncio.Event()
    msg_queue = asyncio.Queue()

    async def receiver():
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

                t0 = time.time()
                conv_tools.reset()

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
                except Exception as e:
                    print(f"LLM error: {e}", flush=True)
                    traceback.print_exc()
                    await ws.send_text(json.dumps({
                        "type": "error",
                        "error": f"LLM error: {e}",
                    }))
                    continue
                llm_time = time.time() - t0

                if conv_tools.response:
                    def _strip(s: str) -> str:
                        return s.replace('<|"|>', "").strip()
                    transcription = _strip(conv_tools.transcription)
                    text_response = _strip(conv_tools.response)
                    print(f"LLM ({llm_time:.2f}s) [tool] heard: {transcription!r} \u2192 {text_response}")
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

                if conv_tools.saved_note:
                    await ws.send_text(json.dumps({
                        "type": "note_saved",
                        "content": conv_tools.saved_note,
                    }))

                if interrupted.is_set():
                    print("Interrupted before TTS, skipping audio")
                    continue

                sentences = split_sentences(text_response)
                if not sentences:
                    sentences = [text_response]

                tts_start = time.time()

                assert ai_engine.tts_backend is not None  # loaded in lifespan
                tts_backend = ai_engine.tts_backend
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
                        async with tts_semaphore:
                            pcm = await asyncio.get_event_loop().run_in_executor(
                                None, lambda s=sentence: tts_backend.generate(s)
                            )

                        if interrupted.is_set():
                            break

                        pcm_int16 = (pcm * 32767).clip(-32768, 32767).astype(np.int16)
                        await ws.send_text(json.dumps({
                            "type": "audio_chunk",
                            "audio": base64.b64encode(pcm_int16.tobytes()).decode(),
                            "index": i,
                        }))
                    except Exception as e:
                        print(f"TTS error on sentence {i+1}/{len(sentences)}: {e}")
                        traceback.print_exc()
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

            except Exception as e:
                print(f"Error processing message: {e}", flush=True)
                traceback.print_exc()
                await ws.send_text(json.dumps({
                    "type": "error",
                    "error": f"Server error: {e}",
                }))
            finally:
                for p in [audio_path, image_path]:
                    if p and os.path.exists(p):
                        os.unlink(p)

    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Fatal WebSocket error: {e}", flush=True)
        traceback.print_exc()
    finally:
        recv_task.cancel()
        try:
            conversation.__exit__(None, None, None)
        except Exception as e:
            print(f"Error closing conversation: {e}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)

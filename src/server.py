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
# Flush a run-on past this many chars so TTS isn't starved waiting for punctuation.
MAX_SENTENCE_BUF = 160

tts_semaphore = asyncio.Semaphore(1)
# LiteRT-LM supports one session per engine; serialize conversation lifecycles so a
# new connection waits for the previous one's __exit__ to release the session.
engine_lock = asyncio.Lock()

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


def _extract_text(chunk) -> str:
    """Pull the text fragment out of a streamed chunk from send_message_async."""
    if not isinstance(chunk, dict):
        return ""
    c = chunk.get("content")
    if isinstance(c, list):
        out = []
        for item in c:
            if isinstance(item, dict) and item.get("type") == "text":
                out.append(item.get("text", ""))
        return "".join(out).replace('<|"|>', "")
    if isinstance(c, str):
        return c.replace('<|"|>', "")
    return ""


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

    async with engine_lock:
        conv_tools = tools.ConversationTools()

        assert ai_engine.engine is not None  # loaded in lifespan
        conversation = ai_engine.engine.create_conversation(
            messages=[{"role": "system", "content": SYSTEM_PROMPT}],
            tools=[conv_tools.write_note, conv_tools.list_notes],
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
                        try:
                            conversation.cancel_process()
                        except Exception as e:
                            print(f"cancel_process error: {e}", flush=True)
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
                        content.append({"type": "text", "text": "The user just spoke to you (audio) while showing you their camera (image). Respond to what they said, referencing what you see if relevant."})
                    elif audio_path:
                        content.append({"type": "text", "text": "The user just spoke to you. Respond to what they said."})
                    elif image_path:
                        content.append({"type": "text", "text": "The user is showing you their camera. Describe what you see."})
                    else:
                        content.append({"type": "text", "text": msg.get("text", "Hello!")})

                    conv_tools.reset()
                    loop = asyncio.get_event_loop()
                    sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

                    def llm_worker() -> tuple[str, float, float, int]:
                        """Stream the LLM; push complete sentences into sentence_queue.

                        Returns (full_text, llm_time, ttft, token_count).
                        """
                        buf = ""
                        full = ""
                        tokens = 0
                        ttft = -1.0
                        started = time.time()
                        try:
                            it = conversation.send_message_async({"role": "user", "content": content})
                            for chunk in it:
                                if ttft < 0:
                                    ttft = time.time() - started
                                tok = _extract_text(chunk)
                                if not tok:
                                    continue
                                tokens += 1
                                buf += tok
                                full += tok
                                while True:
                                    m = SENTENCE_SPLIT_RE.search(buf)
                                    if not m:
                                        break
                                    sentence = buf[:m.end()].strip()
                                    buf = buf[m.end():]
                                    if sentence:
                                        loop.call_soon_threadsafe(sentence_queue.put_nowait, sentence)
                                if len(buf) > MAX_SENTENCE_BUF:
                                    flush = buf.strip()
                                    buf = ""
                                    if flush:
                                        loop.call_soon_threadsafe(sentence_queue.put_nowait, flush)
                        finally:
                            tail = buf.strip()
                            if tail:
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, tail)
                            loop.call_soon_threadsafe(sentence_queue.put_nowait, None)
                        return full, time.time() - started, ttft, tokens

                    async def tts_consumer() -> float | None:
                        """Drain sentence_queue into TTS audio chunks. Returns tts_time
                        or None if no audio was produced."""
                        assert ai_engine.tts_backend is not None  # loaded in lifespan
                        tts_backend = ai_engine.tts_backend
                        i = 0
                        started: float | None = None
                        while True:
                            sentence = await sentence_queue.get()
                            if sentence is None or interrupted.is_set():
                                break
                            if started is None:
                                started = time.time()
                                await ws.send_text(json.dumps({
                                    "type": "audio_start",
                                    "sample_rate": tts_backend.sample_rate,
                                    "sentence_count": 0,
                                }))
                            try:
                                async with tts_semaphore:
                                    pcm = await loop.run_in_executor(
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
                                i += 1
                            except Exception as e:
                                print(f"TTS error on sentence {i+1}: {e}")
                                traceback.print_exc()
                                await ws.send_text(json.dumps({
                                    "type": "audio_error",
                                    "index": i,
                                    "error": str(e),
                                }))
                                break
                        return (time.time() - started) if started is not None else None

                    llm_future = loop.run_in_executor(None, llm_worker)
                    tts_task = asyncio.create_task(tts_consumer())

                    try:
                        full_text, llm_time, ttft, tokens = await asyncio.wait_for(
                            asyncio.shield(llm_future), timeout=LLM_TIMEOUT_SEC
                        )
                    except asyncio.TimeoutError:
                        print(f"LLM timed out after {LLM_TIMEOUT_SEC:.0f}s", flush=True)
                        try:
                            conversation.cancel_process()
                        except Exception:
                            pass
                        await tts_task
                        try:
                            await llm_future
                        except Exception:
                            pass
                        await ws.send_text(json.dumps({
                            "type": "error",
                            "error": f"LLM timed out after {LLM_TIMEOUT_SEC:.0f}s",
                        }))
                        continue
                    except Exception as e:
                        print(f"LLM stream error: {e}", flush=True)
                        traceback.print_exc()
                        await tts_task
                        await ws.send_text(json.dumps({
                            "type": "error",
                            "error": f"LLM error: {e}",
                        }))
                        continue

                    tok_per_sec = tokens / llm_time if llm_time > 0 else 0.0
                    print(
                        f"LLM ({llm_time:.2f}s ttft={ttft:.2f}s {tokens}tok {tok_per_sec:.1f}tok/s): {full_text!r}",
                        flush=True,
                    )

                    if interrupted.is_set():
                        print("Interrupted after LLM, skipping response")
                        await tts_task
                        continue

                    await ws.send_text(json.dumps({
                        "type": "text",
                        "text": full_text,
                        "llm_time": round(llm_time, 2),
                        "ttft": round(ttft, 2),
                        "decode_tokens": tokens,
                        "tok_per_sec": round(tok_per_sec, 1),
                    }))

                    if conv_tools.saved_note:
                        await ws.send_text(json.dumps({
                            "type": "note_saved",
                            "content": conv_tools.saved_note,
                        }))

                    tts_time = await tts_task

                    if not interrupted.is_set() and tts_time is not None:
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

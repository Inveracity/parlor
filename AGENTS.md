# AGENTS.md

Guidance for agents working in this repo. All source and commands live under `src/`; run commands from there.

## Commands

```bash
cd src
uv sync                 # install deps (creates .venv)
uv run server.py        # run server (macOS / CPU), then open http://localhost:8000
./start.sh              # NVIDIA GPU launch on Linux — sets CUDA env + LD_LIBRARY_PATH, must be used instead of plain `uv run server.py` for GPU TTS
```

No test suite. Dev checks (no config in `pyproject.toml`; tool defaults apply):

```bash
uv run ruff check .     # lint
uv run ty check         # typecheck
```

Benchmarks (not tests, require the stack to be runnable):

```bash
uv run python server.py &                           # server must be running first
uv run python benchmarks/bench.py                    # end-to-end WebSocket latency (SERVER_URL env optional)
uv run python benchmarks/benchmark_tts.py            # standalone kokoro-onnx vs mlx-audio comparison
```

## Environment

Python is pinned to `>=3.12,<3.13` — do not relax; installs fail on 3.13.

Models (~2.6 GB Gemma 4 E2B + TTS weights) auto-download from HuggingFace on first run. `MODEL_PATH` overrides the Gemma `.litertlm` path. Models (`*.onnx *.bin *.litertlm`) are gitignored.

Env vars beyond the README's `MODEL_PATH` / `PORT` (README is incomplete; trust `ai.py`, `start.sh`, `tts.py`):
- `MAIN_BACKEND`, `AUDIO_BACKEND`, `VISION_BACKEND` — `cpu` or `gpu`; LiteRT-LM backends. Linux defaults main to CPU, macOS to GPU.
- `ENABLE_VISION=1` — enables camera/vision path and adds `vision_backend`.
- `LLM_TIMEOUT_SEC` (default 90).
- `KOKORO_ONNX_PROVIDER` / `ONNX_PROVIDER` — ONNX Runtime provider; `start.sh` defaults to `CUDAExecutionProvider`.
- `KOKORO_ONNX` / `KOKORO_ONNX_REQUIRE_CUDA` — toggles set by `start.sh`.

## Architecture

Single-process FastAPI WebSocket server; entry is `src/server.py`.

- `server.py` — FastAPI app, `/` serves `index.html`, `/ws` is the audio+vision WS endpoint, `/notes` REST. Lifespan loads `AIEngine` on startup (in executor). Conversation tools (`respond_to_user`, `write_note`, `list_notes`) are LM-callable functions, not internal helpers.
- `ai.py` — `AIEngine` wraps a `litert_lm.Engine` + TTS backend. `_resolve_model_path()` downloads the model if `MODEL_PATH` unset.
- `tts.py` — platform-aware: `MLXBackend` (mlx-audio) on `darwin/arm64`, `ONNXBackend` (kokoro-onnx) elsewhere. Provider selected from env or availability.
- `tools.py` / `notes.py` — `ConversationTools` + persistent notepad at `~/.parlor/notes.json` (created lazily, outside the repo).

Deps are platform-conditional in `pyproject.toml`: macOS pulls `mlx-audio`, `misaki[en]`, `num2words`; Linux pulls `kokoro-onnx[gpu]` plus the `nvidia-*-cu12` wheels. The `start.sh` script welds those NVIDIA wheel lib dirs into `LD_LIBRARY_PATH` so onnxruntime can find `libcublasLt.so.12` / `libcudnn*.so` — replicating that manually is a common failure mode; prefer `./start.sh` on Linux GPU.

## Conventions

- One module per concern; flat layout in `src/` (no package nesting). Imports between modules are bare (`import notes`, `import tools`) — scripts are run with `src/` as CWD.
- No CI, no pre-commit, no formatter config. Keep edits minimal and consistent with existing style.
- `index.html` is the frontend (Silero VAD, camera, audio playback) and is served verbatim by the server — edit inline, no build step.
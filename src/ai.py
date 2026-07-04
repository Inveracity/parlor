"""Parlor AI engine — model loading, configuration, and conversation management."""

import os
import platform

import litert_lm
import tts

HF_REPO = "litert-community/gemma-4-E2B-it-litert-lm"
HF_FILENAME = "gemma-4-E2B-it.litertlm"


def _resolve_model_path() -> str:
    path = os.environ.get("MODEL_PATH", "")
    if path:
        return path
    from huggingface_hub import hf_hub_download
    print(f"Downloading {HF_REPO}/{HF_FILENAME} (first run only)...")
    return hf_hub_download(repo_id=HF_REPO, filename=HF_FILENAME)


MODEL_PATH = _resolve_model_path()
ENABLE_VISION = os.environ.get("ENABLE_VISION", "0").lower() in ("1", "true", "yes")
LLM_TIMEOUT_SEC = float(os.environ.get("LLM_TIMEOUT_SEC", "90"))

_NOTES_INSTR = (
    "You have a notepad - use write_note to save important information the user wants to remember, "
    "and list_notes to recall saved notes."
)
_REPLY_INSTR = "Reply to the user directly in plain text. Keep it to 1-4 short sentences."

if ENABLE_VISION:
    SYSTEM_PROMPT = (
        "You are a friendly, conversational AI assistant. The user is talking to you "
        "through a microphone and showing you their camera. "
        + _NOTES_INSTR + " " + _REPLY_INSTR
    )
else:
    SYSTEM_PROMPT = (
        "You are a friendly, conversational AI assistant. The user is talking to you "
        "through a microphone. "
        + _NOTES_INSTR + " " + _REPLY_INSTR
    )


def _parse_backend(value: str, default: litert_lm.Backend, label: str) -> litert_lm.Backend:
    if not value:
        return default
    value_lc = value.strip().lower()
    if value_lc == "cpu":
        return litert_lm.Backend.CPU
    if value_lc == "gpu":
        print("GPU Enabled _______________________ True")
        return litert_lm.Backend.GPU
    print(f"Invalid {label}={value!r}; expected 'cpu' or 'gpu'. Using default.", flush=True)
    return default


class AIEngine:
    """Holds the loaded LLM engine and TTS backend."""

    def __init__(self):
        self.engine: litert_lm.Engine | None = None
        self.tts_backend: tts.TTSBackend | None = None

    def load(self):
        print(f"Loading Gemma 4 E2B from {MODEL_PATH}...")

        default_main_backend = litert_lm.Backend.CPU if platform.system() == "Linux" else litert_lm.Backend.GPU
        main_backend = _parse_backend(os.environ.get("MAIN_BACKEND", ""), default_main_backend, "MAIN_BACKEND")
        audio_backend = _parse_backend(os.environ.get("AUDIO_BACKEND", ""), litert_lm.Backend.CPU, "AUDIO_BACKEND")

        # The Gemma audio encoder (speech-to-text) is hard-constrained to CPU by
        # the model artifact; requesting GPU is rejected at load time. Force CPU
        # here with a warning so the failure is obvious rather than a cryptic crash.
        if audio_backend != litert_lm.Backend.CPU:
            print("AUDIO_BACKEND!=cpu ignored: Gemma audio encoder is model-constrained to CPU.", flush=True)
            audio_backend = litert_lm.Backend.CPU

        cache_dir = os.path.expanduser(os.environ.get("LITERT_CACHE_DIR", "~/.parlor/litert-cache"))
        os.makedirs(cache_dir, exist_ok=True)
        enable_spec = os.environ.get("ENABLE_SPEC_DECODING", "1").lower() in ("1", "true", "yes")
        engine_kwargs = {
            "backend": main_backend,
            "audio_backend": audio_backend,
            "cache_dir": cache_dir,
            "enable_speculative_decoding": enable_spec,
        }
        vision_name = "disabled"
        if ENABLE_VISION:
            vision_backend = _parse_backend(os.environ.get("VISION_BACKEND", ""), main_backend, "VISION_BACKEND")
            engine_kwargs["vision_backend"] = vision_backend
            vision_name = vision_backend.name.lower()

        print(
            "Backends: "
            f"main={main_backend.name.lower()} "
            f"audio={audio_backend.name.lower()} "
            f"vision={vision_name} "
            f"spec={enable_spec}",
            flush=True,
        )

        self.engine = litert_lm.Engine(MODEL_PATH, **engine_kwargs)
        self.engine.__enter__()
        print(f"Engine loaded (vision: {'enabled' if ENABLE_VISION else 'disabled'}).")

        self.tts_backend = tts.load()

    def close(self):
        if self.engine is not None:
            self.engine.__exit__(None, None, None)

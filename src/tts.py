"""Platform-aware Kokoro TTS: mlx-audio on Apple Silicon, kokoro-onnx elsewhere."""

import os
import platform
import sys

import numpy as np


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


class TTSBackend:
    """Unified TTS interface."""

    sample_rate: int = 24000

    def generate(self, text: str, voice: str = "af_heart", speed: float = 1.1) -> np.ndarray:
        raise NotImplementedError


class MLXBackend(TTSBackend):
    """mlx-audio backend (Apple Silicon GPU via MLX)."""

    def __init__(self):
        from mlx_audio.tts.generate import load_model

        self._model = load_model("mlx-community/Kokoro-82M-bf16")
        self.sample_rate = self._model.sample_rate
        # Warmup: triggers pipeline init (phonemizer, spacy, etc.)
        list(self._model.generate(text="Hello", voice="af_heart", speed=1.0))

    def generate(self, text: str, voice: str = "af_heart", speed: float = 1.1) -> np.ndarray:
        results = list(self._model.generate(text=text, voice=voice, speed=speed))
        return np.concatenate([np.array(r.audio) for r in results])


class ONNXBackend(TTSBackend):
    """kokoro-onnx backend (ONNX Runtime provider: CUDA or CPU)."""

    def __init__(self):
        import kokoro_onnx
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download("fastrtc/kokoro-onnx", "kokoro-v1.0.onnx")
        voices_path = hf_hub_download("fastrtc/kokoro-onnx", "voices-v1.0.bin")

        available = ort.get_available_providers()
        selected_provider = os.environ.get("KOKORO_ONNX_PROVIDER") or os.environ.get("ONNX_PROVIDER")
        if not selected_provider:
            selected_provider = "CUDAExecutionProvider" if "CUDAExecutionProvider" in available else "CPUExecutionProvider"
        if selected_provider not in available:
            print(
                f"TTS: requested ONNX provider {selected_provider!r} not available; "
                f"falling back to {available[0] if available else 'CPUExecutionProvider'}"
            )
            selected_provider = available[0] if available else "CPUExecutionProvider"

        # kokoro-onnx reads ONNX_PROVIDER from the environment.
        os.environ["ONNX_PROVIDER"] = selected_provider

        self._model = kokoro_onnx.Kokoro(model_path, voices_path)
        self.sample_rate = 24000
        active_providers = []
        try:
            active_providers = list(self._model.sess.get_providers())
        except Exception:
            active_providers = []

        # Prefer reporting the actual active provider over the requested one.
        self.provider = active_providers[0] if active_providers else selected_provider

        require_cuda = os.environ.get("KOKORO_ONNX_REQUIRE_CUDA", "0").lower() in ("1", "true", "yes")
        if selected_provider == "CUDAExecutionProvider" and self.provider != "CUDAExecutionProvider":
            msg = (
                "TTS: requested CUDAExecutionProvider but active provider is "
                f"{self.provider!r}. Active providers: {active_providers}"
            )
            if require_cuda:
                raise RuntimeError(msg)
            print(msg)

        # Warmup: triggers provider/kernel JIT init so the first real request
        # doesn't pay compile cost (mirrors MLXBackend warmup above).
        try:
            self._model.create("Hello.", voice="af_heart", speed=1.0)
        except Exception as e:
            print(f"TTS warmup failed: {e}")

    def generate(self, text: str, voice: str = "af_heart", speed: float = 1.1) -> np.ndarray:
        stripped = text.strip()
        if not stripped or not any(c.isalnum() for c in stripped):
            return np.zeros((0,), dtype=np.float32)
        pcm, _sr = self._model.create(stripped, voice=voice, speed=speed)
        return pcm


def load() -> TTSBackend:
    """Load the best available TTS backend for this platform."""
    if _is_apple_silicon() and not os.environ.get("KOKORO_ONNX"):
        try:
            backend = MLXBackend()
            print(f"TTS: mlx-audio (Apple GPU, sample_rate={backend.sample_rate})")
            return backend
        except ImportError:
            print("TTS: mlx-audio not installed, falling back to kokoro-onnx")

    backend = ONNXBackend()
    provider = getattr(backend, "provider", "CPUExecutionProvider")
    print(f"TTS: kokoro-onnx ({provider}, sample_rate={backend.sample_rate})")
    return backend

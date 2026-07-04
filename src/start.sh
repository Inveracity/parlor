#!/usr/bin/env bash
set -euox pipefail

# LiteRT-LM backends:
#   MAIN_BACKEND=cpu  — Gemma prefill/decode. The `gpu` backend is WebGPU, which
#     on Linux falls back to the llvmpipe software Vulkan adapter (not NVIDIA
#     CUDA) and segfaults during audio-conditioned decode.
#   AUDIO_BACKEND=cpu — speech-to-text (audio encoder). Mandated CPU by the
#     Gemma model artifact; GPU is hard-rejected at load time.
#   (TTS is separate: kokoro-onnx on CUDA via CUDAExecutionProvider, below.)
export MAIN_BACKEND=cpu
export AUDIO_BACKEND=cpu
export ENABLE_VISION="0"
# Resolve script directory so this works from any current working directory.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

run_python() {
  if command -v uv >/dev/null 2>&1; then
    uv run python "$@"
  else
    python "$@"
  fi
}

# Prefer NVIDIA CUDA execution for kokoro-onnx.
export KOKORO_ONNX=1
export KOKORO_ONNX_PROVIDER="${KOKORO_ONNX_PROVIDER:-CUDAExecutionProvider}"
export ONNX_PROVIDER="${ONNX_PROVIDER:-$KOKORO_ONNX_PROVIDER}"
export KOKORO_ONNX_REQUIRE_CUDA="${KOKORO_ONNX_REQUIRE_CUDA:-1}"

# If CUDA/cuDNN libs are provided via pip wheels, add their lib dirs so
# onnxruntime can resolve libcublasLt.so.12 / libcudnn*.so at runtime.
if [[ "${ONNX_PROVIDER}" == "CUDAExecutionProvider" ]]; then
  CUDA_LIB_PATHS="$(find "$SCRIPT_DIR/.venv/lib" -type d -path '*/site-packages/nvidia/*/lib' 2>/dev/null | paste -sd: -)"
  if [[ -n "${CUDA_LIB_PATHS}" ]]; then
    export LD_LIBRARY_PATH="${CUDA_LIB_PATHS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    echo "Configured LD_LIBRARY_PATH for CUDA/cuDNN pip libs"
    if [[ -f "$SCRIPT_DIR/.venv/lib/python3.12/site-packages/nvidia/cublas/lib/libcublasLt.so.12" ]]; then
      echo "Found libcublasLt.so.12"
    fi
  else
    echo "Warning: NVIDIA pip CUDA libs not found in .venv; CUDA provider may fail"
  fi
fi

PORT="${PORT:-8000}"
echo "Starting server with ONNX provider: $ONNX_PROVIDER (port: $PORT)"
if command -v uv >/dev/null 2>&1; then
  exec uv run python server.py
fi
exec python server.py

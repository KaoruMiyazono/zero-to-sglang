#!/usr/bin/env bash
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$WORKDIR"

PYTHON="$WORKDIR/.conda/bin/python"
MODEL_DIR="$WORKDIR/models/Qwen3-0.6B"
LOG_DIR="$WORKDIR/logs"
CACHE_DIR="/tmp/sglang-study-cache"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing project Python environment: $PYTHON" >&2
  echo "Create it and install SGLang as described in Task1/README.md." >&2
  exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Missing model directory: $MODEL_DIR" >&2
  echo "Download Qwen/Qwen3-0.6B as described in Task1/README.md." >&2
  exit 1
fi

mkdir -p "$LOG_DIR" "$CACHE_DIR"/{huggingface,triton,torchinductor,sglang}
if curl -fsS --max-time 2 http://127.0.0.1:30000/health >/dev/null 2>&1; then
  echo "SGLang is already responding on 127.0.0.1:30000"
  exit 0
fi

HF_HOME="$CACHE_DIR/huggingface" \
XDG_CACHE_HOME="$CACHE_DIR" \
SGLANG_CACHE_DIR="$CACHE_DIR/sglang" \
TRITON_CACHE_DIR="$CACHE_DIR/triton" \
TORCHINDUCTOR_CACHE_DIR="$CACHE_DIR/torchinductor" \
nohup "$PYTHON" -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --served-model-name Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000 \
  --mem-fraction-static 0.3 \
  --context-length 8192 \
  --max-running-requests 2 \
  --attention-backend triton \
  --sampling-backend pytorch \
  >> "$LOG_DIR/task01-server.log" 2>&1 < /dev/null &
echo $! > "$LOG_DIR/task01-server.pid"
echo "Started SGLang; log: $LOG_DIR/task01-server.log"

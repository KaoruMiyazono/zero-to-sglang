#!/usr/bin/env bash
set -euo pipefail
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIDFILE="$WORKDIR/logs/task01-server.pid"
if [[ ! -f "$PIDFILE" ]]; then
  echo "No server PID file found."
  exit 0
fi
PID="$(cat "$PIDFILE")"
if kill -0 "$PID" 2>/dev/null; then
  kill -TERM "$PID"
  echo "Sent graceful stop to SGLang process $PID."
else
  echo "SGLang process $PID is not running."
fi
rm -f "$PIDFILE"

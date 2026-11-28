#!/usr/bin/env bash
# One-command start for the web app: starts the local server and opens the page in your browser.
#   bash webapp/start.sh            (Ctrl+C stops it)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python"
if [ ! -x "$PY" ]; then  # a git worktree: use the main project's Python environment
  PY="$(cd "$(git rev-parse --git-common-dir)/.." && pwd)/.venv/bin/python"
fi
exec "$PY" webapp/server.py --open "$@"

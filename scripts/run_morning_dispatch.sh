#!/bin/zsh
set -euo pipefail
umask 077

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUNTIME_HOME="$PROJECT_DIR/runtime"
SECRETS_HOME="${MORNING_DISPATCH_SECRETS_DIR:-$HOME/.morning-dispatch/secrets}"

mkdir -p \
  "$RUNTIME_HOME/data/db" \
  "$RUNTIME_HOME/logs" \
  "$SECRETS_HOME/gmail" \
  "$SECRETS_HOME/podcastindex" \
  "$SECRETS_HOME/podcasts" \
  "$SECRETS_HOME/tavily" \
  "$SECRETS_HOME/brave" \
  "$SECRETS_HOME/serpapi" \
  "$SECRETS_HOME/youtube"
chmod 700 \
  "$SECRETS_HOME" \
  "$SECRETS_HOME/gmail" \
  "$SECRETS_HOME/podcastindex" \
  "$SECRETS_HOME/podcasts" \
  "$SECRETS_HOME/tavily" \
  "$SECRETS_HOME/brave" \
  "$SECRETS_HOME/serpapi" \
  "$SECRETS_HOME/youtube"
cd "$PROJECT_DIR"

# Source machine-local overrides (gitignored). Put MORNING_DISPATCH_PUBLIC_BASE_URL
# and any other machine-specific values here instead of editing this script.
# Example: echo 'MORNING_DISPATCH_PUBLIC_BASE_URL=https://your-machine.ts.net' > runtime/local.env
if [[ -f "$RUNTIME_HOME/local.env" ]]; then
  # shellcheck disable=SC1091
  source "$RUNTIME_HOME/local.env"
fi

export MORNING_DISPATCH_HOME="$RUNTIME_HOME"
export MORNING_DISPATCH_DATA_DIR="$RUNTIME_HOME/data"
export MORNING_DISPATCH_SECRETS_DIR="$SECRETS_HOME"
export MORNING_DISPATCH_DB_PATH="$RUNTIME_HOME/data/db/morning_dispatch.sqlite3"
export MORNING_DISPATCH_RESEARCH_VERSION="${MORNING_DISPATCH_RESEARCH_VERSION:-1}"
export MORNING_DISPATCH_RELEASE_REVISION="${MORNING_DISPATCH_RELEASE_REVISION:-}"
export MORNING_DISPATCH_RELEASE_TIMESTAMP="${MORNING_DISPATCH_RELEASE_TIMESTAMP:-}"
export MORNING_DISPATCH_GMAIL_CLIENT_SECRET_PATH="${MORNING_DISPATCH_GMAIL_CLIENT_SECRET_PATH:-$SECRETS_HOME/gmail/gmail_client_secret.json}"
export MORNING_DISPATCH_GMAIL_CREDENTIALS_PATH="${MORNING_DISPATCH_GMAIL_CREDENTIALS_PATH:-$SECRETS_HOME/gmail/gmail_credentials.json}"
export MORNING_DISPATCH_PUBLIC_BASE_URL="${MORNING_DISPATCH_PUBLIC_BASE_URL:-http://127.0.0.1:8000}"
export MORNING_DISPATCH_GMAIL_REMOTE_MCP_ENABLED="false"
export MORNING_DISPATCH_LIBRARIAN_USE_MODEL="auto"
export MORNING_DISPATCH_MODEL_BASE_URL="http://127.0.0.1:1234/v1"
export MORNING_DISPATCH_LIBRARIAN_MODEL="Qwen3.6-27B-MLX-8bit"
export MORNING_DISPATCH_LIBRARIAN_MODEL_MAX_ITEMS="150"
export MORNING_DISPATCH_YOUTUBE_MAX_RESULTS="40"
export MORNING_DISPATCH_COLLECTIONS_MAX_RESULTS="50"
export MORNING_DISPATCH_MARKETS_MAX_CORE_COMPANIES="10"
export MORNING_DISPATCH_MARKETS_MAX_RELATED_COMPANIES="10"
export MORNING_DISPATCH_MODEL_CONCURRENCY="1"
export MORNING_DISPATCH_MODEL_TIMEOUT_SECONDS="90"
export MORNING_DISPATCH_SCHEDULER_ENABLED="true"
export MORNING_DISPATCH_SCHEDULER_INTERVAL_SECONDS="300"
export MORNING_DISPATCH_SCHEDULER_DAILY_RUN_TIME="05:00"
export MORNING_DISPATCH_SCHEDULER_TIMEZONE="America/Los_Angeles"
export MORNING_DISPATCH_HOST="${MORNING_DISPATCH_HOST:-0.0.0.0}"
export MORNING_DISPATCH_PORT="${MORNING_DISPATCH_PORT:-8000}"

if [[ -z "${MORNING_DISPATCH_PODCASTINDEX_API_KEY:-}" && -f "$SECRETS_HOME/podcastindex/api_key" ]]; then
  export MORNING_DISPATCH_PODCASTINDEX_API_KEY="$(< "$SECRETS_HOME/podcastindex/api_key")"
fi

if [[ -z "${MORNING_DISPATCH_PODCASTINDEX_API_SECRET:-}" && -f "$SECRETS_HOME/podcastindex/api_secret" ]]; then
  export MORNING_DISPATCH_PODCASTINDEX_API_SECRET="$(< "$SECRETS_HOME/podcastindex/api_secret")"
fi

if [[ -z "${MORNING_DISPATCH_PODCAST_TRANSCRIBE_COMMAND:-}" && -f "$SECRETS_HOME/podcasts/transcribe_command" ]]; then
  export MORNING_DISPATCH_PODCAST_TRANSCRIBE_COMMAND="$(< "$SECRETS_HOME/podcasts/transcribe_command")"
fi

if [[ -z "${MORNING_DISPATCH_YOUTUBE_API_KEY:-}" && -f "$SECRETS_HOME/youtube/api_key" ]]; then
  export MORNING_DISPATCH_YOUTUBE_API_KEY="$(< "$SECRETS_HOME/youtube/api_key")"
fi

# Read local model API key from oMLX settings if not already set.
# Override the settings path with OMLX_SETTINGS_PATH if your install differs.
if [[ -z "${MORNING_DISPATCH_MODEL_API_KEY:-}" ]]; then
  _omlx_settings="${OMLX_SETTINGS_PATH:-$HOME/.omlx/settings.json}"
  if [[ -f "$_omlx_settings" ]]; then
    export MORNING_DISPATCH_MODEL_API_KEY="$("$PROJECT_DIR/.venv/bin/python" -c "import json; print(json.load(open('$_omlx_settings'))['auth']['api_key'])")"
  fi
fi

exec "$PROJECT_DIR/.venv/bin/python" -m uvicorn backend.app.main:create_app --factory --host "$MORNING_DISPATCH_HOST" --port "$MORNING_DISPATCH_PORT"

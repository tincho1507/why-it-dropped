#!/usr/bin/env bash
# Start Phoenix on http://127.0.0.1:6006. Local only, no key, no telemetry, no calls to the internet.
cd "$(dirname "$0")/.." || exit 1
mkdir -p .phoenix
export PHOENIX_HOST=127.0.0.1 PHOENIX_PORT=6006 PHOENIX_WORKING_DIR="$PWD/.phoenix"
export PHOENIX_TELEMETRY_ENABLED=false PHOENIX_ALLOW_EXTERNAL_RESOURCES=false
export PHOENIX_DISABLE_MODEL_COST_AUTO_UPDATE=true
exec uvx --from arize-phoenix==23.4.0 phoenix serve

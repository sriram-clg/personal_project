#!/bin/sh
# Run this from inside the container so the archive is built from /app (where main.py lives).
# Pass CARTESIA_API_KEY (e.g. docker run -e CARTESIA_API_KEY=sk_car_... ... /app/deploy-from-docker.sh)
# Usage: ./deploy-from-docker.sh   or   sh /app/deploy-from-docker.sh
set -e
cd "$(dirname "$0")"
export PATH="${PATH}:/root/.cartesia/bin"

if [ -z "${CARTESIA_API_KEY}" ]; then
  echo "Error: CARTESIA_API_KEY is not set. Pass it with -e CARTESIA_API_KEY=sk_car_..."
  exit 1
fi

# Trim quotes and whitespace (e.g. from .env with KEY="value" or trailing newline)
key=$(echo "$CARTESIA_API_KEY" | sed -e 's/^[[:space:]"]*//' -e 's/[[:space:]"]*$//' -e 's/^"//' -e 's/"$//')
cartesia auth login "$key"
cartesia deploy --agent-id agent_kFNrNj5uoN7QxY6TABRxu1

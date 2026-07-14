"""
Start the same FastAPI app as `main` plus the Cartesia Line chat-completions HTTP API.

  PORT=8001 uv run python run_with_chat_api.py

`main.py` is unchanged. Endpoints: POST /v1/chat/completions, POST /v1/sessions,
DELETE /v1/sessions/{id}, plus Line POST /chats + WebSocket /ws from VoiceAgentApp.

Manual chat UI: http://127.0.0.1:8001/ui/
cartesia_chat_simulator: set CARTESIA_APP_BASE=http://127.0.0.1:8001 and CARTESIA_TRANSPORT=http (recommended).
"""

import os
from pathlib import Path

import uvicorn
from fastapi.staticfiles import StaticFiles

# Import the voice app first (loads env, installs logging, etc.)
import main as main_mod

from src.api.cartesia_chat_completions import mount

mount(
    main_mod.app.fastapi_app,
    get_agent=main_mod.get_agent,
    pre_call_handler=main_mod.pre_call_handler,
)

static_dir = Path(__file__).parent / "frontend"
if static_dir.exists():
    main_mod.app.fastapi_app.mount(
        "/ui",
        StaticFiles(directory=static_dir, html=True),
        name="cartesia-chat-ui",
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8001))
    uvicorn.run(main_mod.app.fastapi_app, host="0.0.0.0", port=port)

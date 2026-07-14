"""
MongoDB layer for user_sessions: upsert on session start (list session_id / state,
created_at, updated_at), append session_id on resume, handoff dumps update state and
updated_at.
"""

from src.db.serialize import (
    conv_history_from_json,
    conv_history_to_json_safe,
    merged_history_to_json_safe,
)
from src.db.sessions import (
    find_sessions_for_base_user_project,
    get_session_by_user_project,
    resolve_unique_user_project_id,
    update_session_state,
    upsert_user_session,
)

__all__ = [
    "conv_history_from_json",
    "conv_history_to_json_safe",
    "merged_history_to_json_safe",
    "find_sessions_for_base_user_project",
    "get_session_by_user_project",
    "resolve_unique_user_project_id",
    "update_session_state",
    "upsert_user_session",
]

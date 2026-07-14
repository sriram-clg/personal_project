"""
MongoDB operations for the session store collection.

Database and collection names come from ``MONGO_DB_NAME`` and
``MONGO_COLLECTION_NAME`` (or ``MONGO_SESSIONS_COLLECTION``).

Documents use list fields:
- session_id: ordered Cartesia / Langfuse call IDs per segment (append on resume).
- state: ordered handoff snapshots; first dump after a new segment appends, later dumps replace last.
"""

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Literal

from motor.motor_asyncio import AsyncIOMotorClient

from src.logging.observability_tracing import mongodb_span_begin, mongodb_span_end

logger = logging.getLogger(__name__)

SessionMode = Literal["new", "resume"]


def _mongo_db_name() -> str:
    name = (os.getenv("MONGO_DB_NAME") or "").strip()
    if not name:
        raise ValueError("MONGO_DB_NAME must be set when using MongoDB session store")
    return name


def _mongo_collection_name() -> str:
    name = (
        os.getenv("MONGO_COLLECTION_NAME") or os.getenv("MONGO_SESSIONS_COLLECTION") or ""
    ).strip()
    if not name:
        raise ValueError(
            "MONGO_COLLECTION_NAME or MONGO_SESSIONS_COLLECTION must be set "
            "when using MongoDB session store"
        )
    return name


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _get_client() -> AsyncIOMotorClient:
    uri = os.getenv("MONGO_ENDPOINT") or os.getenv("MONGODB_URI") or ""
    if not uri:
        raise ValueError("MONGO_ENDPOINT or MONGODB_URI must be set")
    return AsyncIOMotorClient(uri)


def _resume_upsert_pipeline(
    user_id_project_id: str,
    project_config: dict[str, Any],
    session_id: str,
    *,
    insert_at: datetime,
) -> list[dict[str, Any]]:
    """Append session_id if not already last; coerce legacy scalars; preserve state list."""
    return [
        {
            "$set": {
                "user_id_project_id": user_id_project_id,
                "project_config": project_config,
                "session_id": {
                    "$let": {
                        "vars": {
                            "cur": {
                                "$cond": [
                                    {"$eq": [{"$type": "$session_id"}, "string"]},
                                    ["$session_id"],
                                    {"$ifNull": ["$session_id", []]},
                                ]
                            }
                        },
                        "in": {
                            "$cond": [
                                {"$eq": [{"$size": "$$cur"}, 0]},
                                [session_id],
                                {
                                    "$cond": [
                                        {
                                            "$eq": [
                                                {"$arrayElemAt": ["$$cur", -1]},
                                                session_id,
                                            ]
                                        },
                                        "$$cur",
                                        {"$concatArrays": ["$$cur", [session_id]]},
                                    ]
                                },
                            ]
                        },
                    }
                },
                "state": {
                    "$cond": [
                        {"$eq": [{"$type": "$state"}, "array"]},
                        {"$ifNull": ["$state", []]},
                        {
                            "$cond": [
                                {"$eq": [{"$type": "$state"}, "object"]},
                                {"$cond": [{"$eq": ["$state", {}]}, [], ["$state"]]},
                                [],
                            ]
                        },
                    ]
                },
            }
        },
        {
            "$setOnInsert": {
                "created_at": insert_at,
                "updated_at": insert_at,
            }
        },
    ]


def _dump_state_pipeline(state: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Normalize session_id and state to arrays; append or replace last state entry.
    `state` is embedded as a BSON constant in the pipeline.
    """
    return [
        {
            "$set": {
                "session_id": {
                    "$cond": [
                        {"$eq": [{"$type": "$session_id"}, "string"]},
                        ["$session_id"],
                        {"$ifNull": ["$session_id", []]},
                    ]
                }
            }
        },
        {
            "$set": {
                "state": {
                    "$let": {
                        "vars": {
                            "sa": {
                                "$cond": [
                                    {"$eq": [{"$type": "$session_id"}, "string"]},
                                    ["$session_id"],
                                    {"$ifNull": ["$session_id", []]},
                                ]
                            },
                            "ta": {
                                "$cond": [
                                    {"$eq": [{"$type": "$state"}, "array"]},
                                    {"$ifNull": ["$state", []]},
                                    {
                                        "$cond": [
                                            {"$eq": [{"$type": "$state"}, "object"]},
                                            {
                                                "$cond": [
                                                    {"$eq": ["$state", {}]},
                                                    [],
                                                    ["$state"],
                                                ]
                                            },
                                            [],
                                        ]
                                    },
                                ]
                            },
                        },
                        "in": {
                            "$let": {
                                "vars": {
                                    "szS": {"$size": "$$sa"},
                                    "szT": {"$size": "$$ta"},
                                },
                                "in": {
                                    "$cond": [
                                        {
                                            "$and": [
                                                {"$eq": ["$$szS", 0]},
                                                {"$eq": ["$$szT", 0]},
                                            ]
                                        },
                                        [state],
                                        {
                                            "$cond": [
                                                {"$lt": ["$$szT", "$$szS"]},
                                                {"$concatArrays": ["$$ta", [state]]},
                                                {
                                                    "$cond": [
                                                        {"$eq": ["$$szT", 0]},
                                                        [state],
                                                        {
                                                            "$concatArrays": [
                                                                {
                                                                    "$slice": [
                                                                        "$$ta",
                                                                        {
                                                                            "$subtract": [
                                                                                "$$szT",
                                                                                1,
                                                                            ]
                                                                        },
                                                                    ]
                                                                },
                                                                [state],
                                                            ]
                                                        },
                                                    ]
                                                },
                                            ]
                                        },
                                    ]
                                },
                            }
                        },
                    }
                }
            }
        },
        {
            "$set": {
                "session_id": {
                    "$cond": [
                        {"$eq": [{"$type": "$session_id"}, "string"]},
                        ["$session_id"],
                        {"$ifNull": ["$session_id", []]},
                    ]
                }
            }
        },
    ]


def _session_key_regex(base_user_id_project_id: str) -> str:
    """Match base key or base_N suffix keys for the same user/project pair."""
    return f"^{re.escape(base_user_id_project_id)}(_\\d+)?$"


def _call_number_from_session_key(key: str, base_user_id_project_id: str) -> int | None:
    if key == base_user_id_project_id:
        return 1
    m = re.fullmatch(re.escape(base_user_id_project_id) + r"_(\d+)$", key)
    if m:
        return int(m.group(1))
    return None


async def find_sessions_for_base_user_project(
    base_user_id_project_id: str,
    env: Any | None = None,
) -> tuple[list[dict[str, Any]], BaseException | None]:
    """
    Return all session documents for a user/project pair (base key and suffixed keys).
    """
    db_name = _mongo_db_name()
    collection_name = _mongo_collection_name()
    meta = {
        "db": db_name,
        "collection": collection_name,
        "operation": "read",
        "base_user_id_project_id": base_user_id_project_id,
    }
    span, t0 = mongodb_span_begin(env, "mongodb_read", meta)
    docs: list[dict[str, Any]] = []
    err: BaseException | None = None
    try:
        client = _get_client()
        db = client[db_name]
        coll = db[collection_name]
        cursor = coll.find(
            {"user_id_project_id": {"$regex": _session_key_regex(base_user_id_project_id)}}
        )
        async for raw in cursor:
            raw.pop("_id", None)
            docs.append(dict(raw))
    except Exception as e:
        logger.exception("MongoDB find_sessions_for_base_user_project failed: %s", e)
        err = e
    finally:
        if span is not None:
            out: dict[str, Any] | None = None
            if err is None:
                out = {"found": len(docs)}
            mongodb_span_end(span, env, t0, output=out, error=err)
    return docs, err


async def resolve_unique_user_project_id(
    base_user_id_project_id: str,
    env: Any | None = None,
) -> tuple[str, int, BaseException | None]:
    """
    Allocate a unique session key and call number for a user/project pair.

    First call uses the base key; later calls use ``{base}_{n}`` where *n* is the
    next call index (2, 3, ...). The returned call_number tracks how many calls
    this user/project pair has had.
    """
    existing, err = await find_sessions_for_base_user_project(base_user_id_project_id, env=env)
    if err is not None:
        return (base_user_id_project_id, 1, err)
    if not existing:
        return (base_user_id_project_id, 1, None)

    max_call = 0
    for doc in existing:
        key = str(doc.get("user_id_project_id") or "")
        parsed = _call_number_from_session_key(key, base_user_id_project_id)
        if parsed is not None:
            max_call = max(max_call, parsed)
        call_number = doc.get("call_number")
        if isinstance(call_number, int):
            max_call = max(max_call, call_number)

    next_call = max_call + 1
    return (f"{base_user_id_project_id}_{next_call}", next_call, None)


async def upsert_user_session(
    user_id_project_id: str,
    session_id: str,
    project_config: dict[str, Any],
    *,
    session_mode: SessionMode = "new",
    base_user_id_project_id: str | None = None,
    call_number: int | None = None,
    env: Any | None = None,
) -> None:
    """
    Upsert one document in user_sessions by user_id_project_id.

    - session_mode \"new\": reset session_id to [session_id], state to [].
      Sets created_at and updated_at to the same current UTC time.
    - session_mode \"resume\": append session_id if not already last; keep state list.
      On insert only, sets created_at and updated_at via $setOnInsert.
    """
    db_name = _mongo_db_name()
    collection_name = _mongo_collection_name()
    meta = {
        "db": db_name,
        "collection": collection_name,
        "operation": "write",
        "op": "upsert",
        "session_mode": session_mode,
        "user_id_project_id": user_id_project_id,
        "session_id": session_id,
    }
    span, t0 = mongodb_span_begin(env, "mongodb_upsert", meta)
    err: BaseException | None = None
    try:
        client = _get_client()
        db = client[db_name]
        coll = db[collection_name]
        now = _utc_now()
        if session_mode == "new":
            set_fields: dict[str, Any] = {
                "user_id_project_id": user_id_project_id,
                "session_id": [session_id],
                "project_config": project_config,
                "state": [],
                "created_at": now,
                "updated_at": now,
            }
            if base_user_id_project_id is not None:
                set_fields["base_user_id_project_id"] = base_user_id_project_id
            if call_number is not None:
                set_fields["call_number"] = call_number
            pipeline: list[dict[str, Any]] = [{"$set": set_fields}]
        else:
            pipeline = _resume_upsert_pipeline(
                user_id_project_id, project_config, session_id, insert_at=now
            )
        await coll.update_one(
            {"user_id_project_id": user_id_project_id},
            pipeline,
            upsert=True,
        )
    except Exception as e:
        logger.exception("MongoDB upsert_user_session failed: %s", e)
        err = e
    finally:
        if span is not None:
            mongodb_span_end(
                span,
                env,
                t0,
                output={"upsert": True} if err is None else None,
                error=err,
            )


async def get_session_by_user_project(
    user_id_project_id: str,
    env: Any | None = None,
) -> tuple[dict[str, Any] | None, BaseException | None]:
    """
    Fetch the user_sessions document by user_id_project_id.
    Returns (document, error). On Mongo failure, document is None and error is set.
    """
    db_name = _mongo_db_name()
    collection_name = _mongo_collection_name()
    meta = {
        "db": db_name,
        "collection": collection_name,
        "operation": "read",
        "user_id_project_id": user_id_project_id,
    }
    span, t0 = mongodb_span_begin(env, "mongodb_read", meta)
    doc: dict[str, Any] | None = None
    err: BaseException | None = None
    try:
        client = _get_client()
        db = client[db_name]
        coll = db[collection_name]
        raw = await coll.find_one({"user_id_project_id": user_id_project_id})
        if raw is None:
            doc = None
        else:
            raw.pop("_id", None)
            doc = dict(raw)
    except Exception as e:
        logger.exception("MongoDB get_session_by_user_project failed: %s", e)
        err = e
    finally:
        if span is not None:
            out: dict[str, Any] | None = None
            if err is None and doc is not None:
                out = {"found": True, "keys": list(doc.keys())[:40]}
            elif err is None:
                out = {"found": False}
            mongodb_span_end(span, env, t0, output=out, error=err)
    return doc, err


async def update_session_state(
    user_id_project_id: str,
    session_id: str,
    state: dict[str, Any],
    env: Any | None = None,
) -> None:
    """
    Persist handoff snapshot: match by user_id_project_id only.

    Appends a new state object when len(state) < len(session_id) (first dump of a
    segment); otherwise replaces the last element. session_id argument is for tracing only.
    Legacy documents with scalar session_id or object state are coerced in the pipeline.
    Sets updated_at to the current UTC time on every successful update.
    """
    conv = state.get("conv_history") or []
    conv_len = len(conv) if isinstance(conv, list) else 0
    db_name = _mongo_db_name()
    collection_name = _mongo_collection_name()
    meta = {
        "db": db_name,
        "collection": collection_name,
        "operation": "dump",
        "user_id_project_id": user_id_project_id,
        "session_id": session_id,
        "conv_history_events": conv_len,
        "node_id": str(state.get("node_id") or "")[:120],
    }
    span, t0 = mongodb_span_begin(env, "mongodb_dump", meta)
    err: BaseException | None = None
    matched: int | None = None
    modified: int | None = None
    try:
        client = _get_client()
        db = client[db_name]
        coll = db[collection_name]
        dump_pipeline = _dump_state_pipeline(state) + [
            {"$set": {"updated_at": _utc_now()}}
        ]
        result = await coll.update_one(
            {"user_id_project_id": user_id_project_id},
            dump_pipeline,
        )
        matched = result.matched_count
        modified = result.modified_count
        if result.matched_count == 0:
            logger.warning(
                "update_session_state: no document matched user_id_project_id=%r",
                user_id_project_id,
            )
    except Exception as e:
        logger.exception("MongoDB update_session_state failed: %s", e)
        err = e
    finally:
        if span is not None:
            out = None
            if err is None:
                out = {
                    "matched_count": matched,
                    "modified_count": modified,
                }
            mongodb_span_end(span, env, t0, output=out, error=err)

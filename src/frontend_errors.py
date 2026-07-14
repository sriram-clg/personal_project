"""
Frontend error registry and AgentSendCustom emitter.

Source of truth: docs/error_codes_frontend.csv
Feature flag: FRONTEND_ERRORS_ENABLED (default true when unset; set false to disable streaming)
"""

from __future__ import annotations

import csv
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

logger = logging.getLogger(__name__)

_CSV_PATH = Path(__file__).resolve().parent.parent / "docs" / "error_codes_frontend.csv"
_SCHEMA_VERSION = 1

# failure_id -> suggested_action
_SUGGESTED_ACTIONS: dict[str, str] = {
    "flow_config_validation_failed": "contact_recruiter",
    "silence_timeout": "check_microphone",
}

# failure_id -> default severity when not overridden
_DEFAULT_SEVERITY: dict[str, str] = {
    "silence_timeout": "warning",
}


def frontend_errors_enabled() -> bool:
    raw = os.getenv("FRONTEND_ERRORS_ENABLED", "true").strip().lower()
    return raw not in ("0", "false", "no", "off")


@dataclass(frozen=True)
class ErrorDefinition:
    code: int
    http_meaning: str
    component: str
    failure_description: str
    failure_id: str
    stream_to_frontend: bool
    candidate_message: str

    def to_metadata_dict(
        self,
        *,
        error_id: str | None = None,
        severity: str | None = None,
        recoverable: bool = True,
        suggested_action: str | None = None,
    ) -> dict[str, Any]:
        fid = self.failure_id
        sev = severity or _DEFAULT_SEVERITY.get(fid, "fatal")
        action = suggested_action or _SUGGESTED_ACTIONS.get(fid, "rejoin")
        return {
            "type": "frontend_error",
            "schema_version": _SCHEMA_VERSION,
            "error_id": error_id or str(uuid.uuid4()),
            "code": self.code,
            "http_meaning": self.http_meaning,
            "component": self.component,
            "failure_id": fid,
            "failure_description": self.failure_description,
            "message": self.candidate_message,
            "stream_to_frontend": self.stream_to_frontend,
            "severity": sev,
            "recoverable": recoverable,
            "suggested_action": action,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
        }

    def to_http_detail(self, **kwargs: Any) -> dict[str, Any]:
        """Same shape as custom metadata for HTTP error bodies."""
        return self.to_metadata_dict(**kwargs)


def _parse_stream_flag(raw: str) -> bool:
    s = (raw or "").strip().lower()
    if s in ("yes", "true", "1"):
        return True
    if s in ("no", "false", "0"):
        return False
    # LLM rows: stream only after graceful handling fails
    return False


def _load_registry_from_csv(path: Path | None = None) -> dict[str, ErrorDefinition]:
    csv_path = path or _CSV_PATH
    registry: dict[str, ErrorDefinition] = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            failure_id = (row.get("failure_id") or "").strip()
            if not failure_id:
                continue
            code_raw = row.get("Code") or row.get("\ufeffCode")
            try:
                code = int(code_raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            registry[failure_id] = ErrorDefinition(
                code=code,
                http_meaning=(row.get("HTTP Standard Meaning") or "").strip(),
                component=(row.get("Component") or "").strip(),
                failure_description=(row.get("Failure Description") or "").strip(),
                failure_id=failure_id,
                stream_to_frontend=_parse_stream_flag(
                    row.get("To be streamed to Frontend") or ""
                ),
                candidate_message=(row.get("Standard Text for the candidate") or "").strip(),
            )
    return registry


FRONTEND_ERROR_REGISTRY: dict[str, ErrorDefinition] = _load_registry_from_csv()


def resolve_frontend_error(
    code: int,
    component: str,
    failure_id: str,
) -> ErrorDefinition:
    """Resolve by failure_id; fall back to code+component match or synthetic definition."""
    if failure_id in FRONTEND_ERROR_REGISTRY:
        return FRONTEND_ERROR_REGISTRY[failure_id]
    for defn in FRONTEND_ERROR_REGISTRY.values():
        if defn.code == code and defn.component == component:
            return defn
    return ErrorDefinition(
        code=code,
        http_meaning="Unknown error",
        component=component,
        failure_description=failure_id,
        failure_id=failure_id,
        stream_to_frontend=True,
        candidate_message=(
            "We're having trouble continuing your session. Please try rejoining in a moment."
        ),
    )


def build_frontend_error_metadata(
    code: int,
    component: str,
    failure_id: str,
    *,
    severity: str | None = None,
    recoverable: bool = True,
    suggested_action: str | None = None,
    error_id: str | None = None,
) -> dict[str, Any]:
    defn = resolve_frontend_error(code, component, failure_id)
    return defn.to_metadata_dict(
        error_id=error_id,
        severity=severity,
        recoverable=recoverable,
        suggested_action=suggested_action,
    )


def _agent_send_custom(metadata: dict[str, Any]) -> Any:
    from line.events import AgentSendCustom  # type: ignore

    return AgentSendCustom(metadata=metadata)


def yield_frontend_error(
    code: int,
    component: str,
    failure_id: str,
    *,
    severity: str | None = None,
    recoverable: bool = True,
    suggested_action: str | None = None,
    force_stream: bool = False,
) -> Iterator[Any]:
    """Sync iterator yielding a single AgentSendCustom when enabled and stream_to_frontend."""
    if not frontend_errors_enabled():
        logger.warning(
            "frontend_error suppressed (FRONTEND_ERRORS_ENABLED=false): %s/%s/%s",
            code,
            component,
            failure_id,
        )
        return
    defn = resolve_frontend_error(code, component, failure_id)
    if not defn.stream_to_frontend and not force_stream:
        logger.error(
            "frontend_error log-only (stream_to_frontend=false): code=%s component=%s failure_id=%s",
            code,
            component,
            failure_id,
            extra={"failure_description": defn.failure_description},
        )
        return
    meta = defn.to_metadata_dict(
        severity=severity,
        recoverable=recoverable,
        suggested_action=suggested_action,
    )
    logger.info(
        "frontend_error emit: code=%s component=%s failure_id=%s error_id=%s",
        code,
        component,
        failure_id,
        meta.get("error_id"),
    )
    yield _agent_send_custom(meta)


async def emit_frontend_error(
    code: int,
    component: str,
    failure_id: str,
    *,
    severity: str | None = None,
    recoverable: bool = True,
    suggested_action: str | None = None,
    force_stream: bool = False,
) -> AsyncIterator[Any]:
    for ev in yield_frontend_error(
        code,
        component,
        failure_id,
        severity=severity,
        recoverable=recoverable,
        suggested_action=suggested_action,
        force_stream=force_stream,
    ):
        yield ev


def classify_llm_failure(exc: BaseException) -> tuple[int, str]:
    """Map an exception to (http_code, failure_id) for terminal LLM failures."""
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    if "timeout" in msg or "timeout" in name or "timed out" in msg:
        return 504, "llm_request_timed_out"
    if "rate" in msg and "limit" in msg:
        return 502, "llm_rate_limit"
    if "empty" in msg or "unparseable" in msg or "no content" in msg:
        return 502, "llm_empty_response"
    status = getattr(exc, "status_code", None)
    if status is not None:
        try:
            sc = int(status)
            if sc >= 500:
                return 502, "llm_api_error"
            if sc == 429:
                return 502, "llm_rate_limit"
        except (TypeError, ValueError):
            pass
    return 502, "llm_api_error"

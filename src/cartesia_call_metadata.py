"""
GET /agents/calls/{call_id} with retries (Cartesia Agents API).

Used by the voice app for Playground call metadata — not timeline parsing.
Timeline building and Mongo dumps live in the ``flow_evals`` repo.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)


def _build_auth_headers() -> dict[str, str] | None:
    cartesia_api_key = os.getenv("CARTESIA_API_KEY")
    if not cartesia_api_key:
        logger.warning("CARTESIA_API_KEY is not set; skipping call metadata retrieval")
        return None
    auth_value = (
        cartesia_api_key
        if cartesia_api_key.lower().startswith("bearer ")
        else f"Bearer {cartesia_api_key}"
    )
    return {
        "Cartesia-Version": "2026-03-01",
        "Authorization": auth_value,
    }


def _cartesia_fetch_retry_limit() -> int:
    try:
        return max(1, int(os.getenv("CARTESIA_RETRIES", os.getenv("LANGFUSE_RETRIES", "5"))))
    except ValueError:
        return 5


def _cartesia_http_timeout_sec() -> float:
    try:
        return max(1.0, float(os.getenv("CARTESIA_HTTP_TIMEOUT_SEC", "10")))
    except ValueError:
        return 10.0


def retrieve_call_metadata_by_id(call_id: str) -> dict[str, Any] | None:
    """
    Fetch a specific call via GET /agents/calls/{call_id}.

    Up to ``CARTESIA_RETRIES`` attempts (falling back to ``LANGFUSE_RETRIES``),
    with exponential backoff. HTTP 404 is not retried.
    """
    headers = _build_auth_headers()
    if not headers:
        return None

    url = f"https://api.cartesia.ai/agents/calls/{call_id}"
    retry_limits = _cartesia_fetch_retry_limit()
    timeout = _cartesia_http_timeout_sec()

    for attempt in range(retry_limits):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                code = getattr(exc.response, "status_code", None) or 0
                snippet = (
                    (exc.response.text[:500] + "...")
                    if exc.response and exc.response.text
                    else ""
                )
                logger.warning(
                    "GET %r attempt %s/%s HTTP %s: %s",
                    call_id,
                    attempt + 1,
                    retry_limits,
                    code,
                    snippet,
                )
                if code == 404:
                    logger.error(
                        "retrieve_call_metadata_by_id: Cartesia call %r not found (404)",
                        call_id,
                    )
                    return None
                if attempt == retry_limits - 1:
                    logger.error(
                        "retrieve_call_metadata_by_id: GET %r failed after %s attempts: HTTP %s",
                        call_id,
                        retry_limits,
                        code,
                    )
                    return None
                time.sleep(2**attempt)
                continue

            try:
                call_data = response.json()
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning(
                    "GET %r attempt %s/%s invalid JSON: %s",
                    call_id,
                    attempt + 1,
                    retry_limits,
                    exc,
                )
                if attempt == retry_limits - 1:
                    logger.error(
                        "retrieve_call_metadata_by_id: non-JSON body for %r after %s attempts",
                        call_id,
                        retry_limits,
                    )
                    return None
                time.sleep(2**attempt)
                continue

            if not isinstance(call_data, dict):
                logger.warning(
                    "GET %r attempt %s/%s JSON root is not an object",
                    call_id,
                    attempt + 1,
                    retry_limits,
                )
                if attempt == retry_limits - 1:
                    logger.error(
                        "retrieve_call_metadata_by_id: response not a JSON object for %r",
                        call_id,
                    )
                    return None
                time.sleep(2**attempt)
                continue

            return call_data

        except (requests.ConnectionError, requests.Timeout) as exc:
            logger.warning(
                "GET %r attempt %s/%s network error: %s",
                call_id,
                attempt + 1,
                retry_limits,
                exc,
            )
            if attempt == retry_limits - 1:
                logger.error(
                    "retrieve_call_metadata_by_id: GET %r failed after %s attempts: %s",
                    call_id,
                    retry_limits,
                    exc,
                )
                return None
            time.sleep(2**attempt)
        except requests.RequestException as exc:
            logger.warning(
                "GET %r attempt %s/%s request error: %s",
                call_id,
                attempt + 1,
                retry_limits,
                exc,
            )
            if attempt == retry_limits - 1:
                logger.error(
                    "retrieve_call_metadata_by_id: GET %r failed after %s attempts: %s",
                    call_id,
                    retry_limits,
                    exc,
                )
                return None
            time.sleep(2**attempt)

    return None

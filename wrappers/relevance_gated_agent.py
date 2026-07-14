"""
RelevanceGatedAgent: buffers UserTextSent partial transcripts and only forwards
relevant batches to the wrapped agent.

This wrapper is intended for form-helper nodes where the agent should stay silent
unless the user asks a form-related question during entry.
"""

from __future__ import annotations

import logging
from typing import Any, AsyncIterator

from line.events import AgentSendCustom, CallEnded, CallStarted, UserTextSent, UserTurnEnded

try:
    from line.events import UserCustomSent
except ImportError:
    UserCustomSent = None

from agents.relevance_guard import (
    DEFAULT_RELEVANCE_MODEL,
    classify_partial_transcript_relevance_llm,
)
from src.cartetia_silence import is_silence_timeout_user_turn, silence_cartesia_log, silence_log_context

logger = logging.getLogger(__name__)


def _merge_filters(*filters: list[type] | tuple[type, ...]) -> list[type]:
    out: list[type] = []
    seen: set[type] = set()
    for seq in filters:
        for item in seq:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


class RelevanceGatedAgent:
    """Outer wrapper for partial transcript relevance gating."""

    def __init__(
        self,
        inner_agent: Any,
        *,
        relevance_model: str,
        api_key: str,
        relevance_prompt_obj: Any | None = None,
        api_base: str | None = None,
        batch_size: int = 5,
        agent_name: str | None = None,
        node_id: str | None = None,
        question_id: str | None = None,
        frontend_payload: dict[str, Any] | None = None,
        custom_handoff_type: str | None = None,
    ) -> None:
        self._inner = inner_agent
        self._relevance_model = relevance_model or DEFAULT_RELEVANCE_MODEL
        self._api_key = api_key
        self._api_base = api_base
        self._relevance_prompt_obj = relevance_prompt_obj
        self._batch_size = max(1, int(batch_size or 5))
        self._agent_name = (agent_name or "").strip() or "relevance_gate"
        self._node_id = (node_id or "").strip()
        self._question_id = (question_id or "").strip()
        self._frontend_payload = dict(frontend_payload or {})
        self._custom_handoff_type = (custom_handoff_type or "").strip()
        self._partial_batch: list[Any] = []
        self._entered_form_mode = False
        self._frontend_mode = "form"
        self._forwarded_text_this_turn = False
        self._bypass_after_handoff = False

        inner_filter = list(getattr(inner_agent, "run_filter", []) or [])
        extra_filter: list[type] = [CallStarted, UserTextSent, UserTurnEnded, CallEnded]
        if UserCustomSent is not None:
            extra_filter.append(UserCustomSent)
        self.run_filter = _merge_filters(inner_filter, extra_filter)
        self.cancel_filter = list(getattr(inner_agent, "cancel_filter", []) or [])

    def _reset_turn_state(self) -> None:
        self._partial_batch = []
        self._forwarded_text_this_turn = False

    def _clear_partial_batch(self) -> None:
        self._partial_batch = []

    def _inner_has_handed_off(self) -> bool:
        return bool(getattr(self._inner, "_handed_off", False))

    def _batch_text(self, batch_events: list[Any] | None = None) -> str:
        parts: list[str] = []
        last = None
        for item in batch_events or self._partial_batch:
            text = getattr(item, "content", "") or ""
            text = str(text).strip()
            if not text or text == last:
                continue
            parts.append(text)
            last = text
        return "\n".join(parts).strip()

    def _log_prefix(self) -> str:
        return (
            f"node_id={self._node_id or '-'} "
            f"question_id={self._question_id or '-'} "
            f"agent={self._agent_name}"
        )

    async def _emit_form_mode_once(self) -> AsyncIterator[Any]:
        if self._entered_form_mode:
            return
        self._entered_form_mode = True
        logger.info("[RelevanceGatedAgent] Entering form mode %s", self._log_prefix())
        yield AgentSendCustom(
            metadata={
                "type": "frontend_mode",
                "mode": "form",
                "node_id": self._node_id,
                "question_id": self._question_id,
                "custom_handoff_type": self._custom_handoff_type,
                "frontend": self._frontend_payload,
            }
        )

    async def _forward_to_inner(self, env: Any, event: Any) -> AsyncIterator[Any]:
        async for out in self._inner.process(env, event):
            yield out

    async def _forward_partial_events(self, env: Any, batch_events: list[Any]) -> AsyncIterator[Any]:
        if not batch_events:
            return
        self._forwarded_text_this_turn = True
        logger.info(
            "[RelevanceGatedAgent] Forwarding %s partial event(s) to inner %s",
            len(batch_events),
            self._log_prefix(),
        )
        for partial_event in batch_events:
            async for out in self._forward_to_inner(env, partial_event):
                yield out

    async def _classify_batch(
        self,
        batch_events: list[Any],
        *,
        trigger: str,
    ) -> tuple[str, str, dict[str, Any] | None]:
        batch_text = self._batch_text(batch_events)
        if not batch_text:
            logger.info(
                "[RelevanceGatedAgent] Empty partial batch ignored trigger=%s %s",
                trigger,
                self._log_prefix(),
            )
            return ("ignore", "", None)
        logger.info(
            "[RelevanceGatedAgent] Classifying partial batch trigger=%s size=%s text=%r %s",
            trigger,
            len(batch_events),
            batch_text[:300],
            self._log_prefix(),
        )
        result, llm_usage = await classify_partial_transcript_relevance_llm(
            self._relevance_prompt_obj,
            batch_text,
            model=self._relevance_model,
            api_key=self._api_key,
            api_base=self._api_base,
            node_id=self._node_id,
            question_id=self._question_id,
            frontend_context=self._frontend_payload,
        )
        classification = (result.get("classification") or "ignore").strip().lower()
        if classification not in {"relevant", "ignore"}:
            classification = "ignore"
        logger.info(
            "[RelevanceGatedAgent] Classification result=%s trigger=%s size=%s %s",
            classification,
            trigger,
            len(batch_events),
            self._log_prefix(),
        )
        return (classification, batch_text, llm_usage)

    async def _emit_partial_relevance(
        self,
        *,
        classification: str,
        batch_events: list[Any],
        batch_text: str,
        llm_usage: dict[str, Any] | None,
        trigger: str,
    ) -> AsyncIterator[Any]:
        yield AgentSendCustom(
            metadata={
                "type": "partial_relevance",
                "classification": classification,
                "node_id": self._node_id,
                "question_id": self._question_id,
                "batch_size": len(batch_events),
                "text": batch_text,
                "trigger": trigger,
                "forwarded_text_this_turn": self._forwarded_text_this_turn,
                "llm_usage": llm_usage or {},
            }
        )

    async def process(self, env: Any, event: Any) -> AsyncIterator[Any]:
        if self._bypass_after_handoff or self._inner_has_handed_off():
            if not self._bypass_after_handoff:
                logger.info("[RelevanceGatedAgent] Inner agent already handed off, disabling relevance gate %s", self._log_prefix())
            self._bypass_after_handoff = True
            self._reset_turn_state()
            async for out in self._forward_to_inner(env, event):
                yield out
            if self._inner_has_handed_off():
                logger.info("[RelevanceGatedAgent] Custom handoff completed, disabling relevance gate %s", self._log_prefix())
                self._bypass_after_handoff = True
            return

        if not self._entered_form_mode and isinstance(event, CallStarted):
            async for out in self._emit_form_mode_once():
                yield out

        if isinstance(event, CallEnded):
            logger.info("[RelevanceGatedAgent] Call ended, clearing state %s", self._log_prefix())
            self._reset_turn_state()
            async for out in self._forward_to_inner(env, event):
                yield out
            return

        if UserCustomSent is not None and isinstance(event, UserCustomSent):
            metadata = getattr(event, "metadata", {}) or {}
            logger.info(
                "[RelevanceGatedAgent] Received UserCustomSent metadata_type=%r, clearing buffered partials %s",
                metadata.get("type"),
                self._log_prefix(),
            )
            self._reset_turn_state()
            async for out in self._forward_to_inner(env, event):
                yield out
            return

        if isinstance(event, UserTurnEnded):
            logger.info(
                "[RelevanceGatedAgent] UserTurnEnded buffered=%s forwarded_text_this_turn=%s %s",
                len(self._partial_batch),
                self._forwarded_text_this_turn,
                self._log_prefix(),
            )
            batch_events = list(self._partial_batch)
            self._clear_partial_batch()
            if batch_events:
                classification, batch_text, llm_usage = await self._classify_batch(
                    batch_events,
                    trigger="turn_end_flush",
                )
                async for out in self._emit_partial_relevance(
                    classification=classification,
                    batch_events=batch_events,
                    batch_text=batch_text,
                    llm_usage=llm_usage,
                    trigger="turn_end_flush",
                ):
                    yield out
                if classification == "relevant":
                    async for out in self._forward_partial_events(env, batch_events):
                        yield out
                else:
                    logger.info(
                        "[RelevanceGatedAgent] Dropping turn-end partials after ignore classification %s",
                        self._log_prefix(),
                    )
            if self._forwarded_text_this_turn or is_silence_timeout_user_turn(event):
                if is_silence_timeout_user_turn(event) and not self._forwarded_text_this_turn:
                    silence_cartesia_log.info(
                        "silence_relevance_gate_forwarding_user_turn_ended %s node_id=%r question_id=%r",
                        silence_log_context(env),
                        self._node_id,
                        self._question_id,
                    )
                    logger.info(
                        "[RelevanceGatedAgent] Forwarding silence-timeout UserTurnEnded to inner %s",
                        self._log_prefix(),
                    )
                else:
                    logger.info(
                        "[RelevanceGatedAgent] Forwarding UserTurnEnded to inner %s",
                        self._log_prefix(),
                    )
                async for out in self._forward_to_inner(env, event):
                    yield out
            else:
                logger.info(
                    "[RelevanceGatedAgent] No relevant text forwarded this turn; swallowing UserTurnEnded %s",
                    self._log_prefix(),
                )
            self._reset_turn_state()
            return

        if isinstance(event, UserTextSent):
            if not self._entered_form_mode:
                async for out in self._emit_form_mode_once():
                    yield out
            self._partial_batch.append(event)
            logger.info(
                "[RelevanceGatedAgent] Buffered partial size=%s/%s text=%r %s",
                len(self._partial_batch),
                self._batch_size,
                (getattr(event, "content", "") or "")[:200],
                self._log_prefix(),
            )
            if len(self._partial_batch) < self._batch_size:
                return
            batch_events = list(self._partial_batch)
            self._clear_partial_batch()
            classification, batch_text, llm_usage = await self._classify_batch(
                batch_events,
                trigger="batch_full",
            )
            async for out in self._emit_partial_relevance(
                classification=classification,
                batch_events=batch_events,
                batch_text=batch_text,
                llm_usage=llm_usage,
                trigger="batch_full",
            ):
                yield out
            if classification != "relevant":
                logger.info(
                    "[RelevanceGatedAgent] Dropping full batch after ignore classification %s",
                    self._log_prefix(),
                )
                return
            async for out in self._forward_partial_events(env, batch_events):
                yield out
            return

        async for out in self._forward_to_inner(env, event):
            yield out

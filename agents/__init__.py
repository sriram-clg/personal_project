# Agent components. Import heavy modules from their submodules directly, e.g.
# ``from agents.connector_agent import AutoHandoffConnectorAgent`` (see ``src.langfuse_factory``).
#
# Do **not** import connector or wrappers here: ``guarded_llm_agent`` loads ``agents.input_guard``,
# which loads this package; pulling connector would re-enter ``wrappers.guarded_llm_agent`` mid-init.
from agents.input_guard import (
    DEFAULT_GUARD_MODEL,
    classify_candidate_input_llm,
)

__all__ = [
    "DEFAULT_GUARD_MODEL",
    "classify_candidate_input_llm",
]

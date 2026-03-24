"""Semantic consistency checking (V_con).

Uses an LLM-as-judge to verify that a Lean4 formal statement faithfully
captures the meaning of the corresponding informal (natural-language)
statement.  This is the *semantic consistency* gate described in the
LongCat-Flash-Prover paper.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConsistencyResult:
    """Outcome of a semantic consistency check.

    Attributes
    ----------
    is_consistent:
        ``True`` if the formal statement is semantically faithful to the
        informal statement.
    score:
        A consistency score in [0, 1] where 1 means perfect alignment.
    explanation:
        Free-text justification produced by the judge LLM.
    """

    is_consistent: bool
    score: float
    explanation: str


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a rigorous mathematical judge.  Your task is to determine whether a
Lean 4 formal statement is semantically consistent with the given informal
(natural-language) mathematical statement.

Criteria for consistency:
1. The formal statement must capture ALL quantifiers, conditions, and
   conclusions of the informal statement.
2. Types and structures must correspond correctly (e.g. "real number" ↔ ℝ).
3. The logical direction (implication vs biconditional) must match.
4. No additional assumptions may be introduced, and no conclusions may be
   omitted.

Respond with EXACTLY the following JSON (no markdown fences):
{
  "score": <float between 0.0 and 1.0>,
  "is_consistent": <true or false>,
  "explanation": "<brief justification>"
}
"""

_USER_TEMPLATE = """\
### Informal statement
{informal}

### Formal Lean 4 statement
{formal}
"""


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------


class SemanticConsistencyChecker:
    """LLM-as-judge semantic consistency checker.

    Parameters
    ----------
    llm_callable:
        Any callable with the signature
        ``(system: str, user: str) -> str`` that sends a prompt to an LLM
        and returns the raw text response.  This keeps the checker
        model-agnostic -- callers can wire up OpenAI, vLLM, or any other
        backend.
    threshold:
        Minimum score for a statement pair to be considered consistent.
    """

    DEFAULT_THRESHOLD: float = 0.7

    def __init__(
        self,
        llm_callable: LLMCallable,
        *,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self._llm = llm_callable
        self._threshold = threshold

    # -- public API --------------------------------------------------------

    def check(self, informal: str, formal: str) -> ConsistencyResult:
        """Compare *informal* and *formal* statements for semantic consistency.

        Returns a :class:`ConsistencyResult`.
        """
        user_msg = _USER_TEMPLATE.format(informal=informal, formal=formal)

        try:
            raw = self._llm(_SYSTEM_PROMPT, user_msg)
        except Exception:
            logger.exception("LLM call failed during semantic consistency check")
            return ConsistencyResult(
                is_consistent=False,
                score=0.0,
                explanation="LLM call failed; treating as inconsistent.",
            )

        return self._parse_response(raw)

    # -- internals ---------------------------------------------------------

    def _parse_response(self, raw: str) -> ConsistencyResult:
        """Extract structured fields from the LLM judge response."""
        # Try to parse as JSON directly.
        parsed = _try_parse_json(raw)
        if parsed is not None:
            return self._build_result(parsed)

        # Fall back: look for a JSON object embedded in the text.
        match = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
        if match:
            parsed = _try_parse_json(match.group())
            if parsed is not None:
                return self._build_result(parsed)

        # Last resort: unparseable response.
        logger.warning("Could not parse judge response: %s", raw[:300])
        return ConsistencyResult(
            is_consistent=False,
            score=0.0,
            explanation=f"Unparseable judge response: {raw[:200]}",
        )

    def _build_result(self, data: dict) -> ConsistencyResult:
        score = float(data.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        explicit_flag = data.get("is_consistent")
        is_consistent = (
            bool(explicit_flag) if explicit_flag is not None else score >= self._threshold
        )
        explanation = str(data.get("explanation", ""))
        return ConsistencyResult(
            is_consistent=is_consistent,
            score=score,
            explanation=explanation,
        )


# ---------------------------------------------------------------------------
# Type alias (for documentation / type-checkers)
# ---------------------------------------------------------------------------

from typing import Callable, Protocol, runtime_checkable  # noqa: E402


@runtime_checkable
class LLMCallable(Protocol):
    """Protocol for the LLM backend expected by :class:`SemanticConsistencyChecker`."""

    def __call__(self, system: str, user: str) -> str: ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _try_parse_json(text: str) -> dict | None:
    """Attempt to parse *text* as a JSON object, returning ``None`` on failure."""
    try:
        obj = json.loads(text.strip())
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    return None

"""
Auto-Formalization (AF) Pipeline.

The task of AF is to transform natural language problem statements into
formal statements in Lean4. Given an informal statement x, produce a
formal statement s_x = π_{θ_af}(x).

Tools: T_af = {V_syn, V_con}
  - V_syn: Statement Syntax Detection (compile with `:= by sorry`)
  - V_con: Semantic Consistency Detection (LLM-as-judge)

Supports two modes:
  - Single-turn: direct generation without tool interaction
  - TIR mode: multi-turn with tool feedback until verification passes
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from longcat_flash_prover.models.experts import (
    ExpertType,
    NativeFormalExpert,
    ToolSet,
    Trajectory,
)

logger = logging.getLogger(__name__)


@dataclass
class AFResult:
    """Result of auto-formalization for a single problem."""

    informal_statement: str
    formal_statement: str | None
    is_syntax_correct: bool = False
    is_semantically_consistent: bool = False
    trajectory: Trajectory | None = None

    @property
    def is_verified(self) -> bool:
        return self.is_syntax_correct and self.is_semantically_consistent


@dataclass
class AFBatchResult:
    """Batch result containing multiple AF attempts per problem."""

    informal_statement: str
    results: list[AFResult] = field(default_factory=list)

    @property
    def verified_results(self) -> list[AFResult]:
        return [r for r in self.results if r.is_verified]

    @property
    def best_formal_statement(self) -> str | None:
        verified = self.verified_results
        if verified:
            return verified[0].formal_statement
        return None


class AutoFormalizationPipeline:
    """
    Auto-Formalization pipeline implementing Section 2.1 of the paper.

    Given a natural language problem x, generates formal statement s_x in Lean4.
    Uses V_syn (syntax check via Lean4 Server with ':= by sorry') and
    V_con (semantic consistency via LLM-as-judge) for verification.
    """

    # Template for wrapping formal statement with 'sorry' placeholder
    SORRY_TEMPLATE = "{statement} := by sorry"

    # System prompt for the auto-formalizer
    AF_SYSTEM_PROMPT = (
        "You are an expert mathematician and Lean4 programmer. "
        "Given a mathematical problem in natural language, formalize it as a "
        "Lean4 theorem statement. Output ONLY the Lean4 code."
    )

    AF_TIR_PROMPT = (
        "You are an expert mathematician and Lean4 programmer. "
        "Given a mathematical problem in natural language, formalize it as a "
        "Lean4 theorem statement. You can interact with the Lean4 compiler "
        "to verify and refine your formalization. Output ONLY the Lean4 code."
    )

    def __init__(
        self,
        expert: NativeFormalExpert,
        tool_set: ToolSet | None = None,
        num_responses: int = 64,
        max_tir_rounds: int = 8,
    ):
        assert expert.expert_type == ExpertType.AUTO_FORMALIZATION
        self.expert = expert
        self.tool_set = tool_set
        self.num_responses = num_responses
        self.max_tir_rounds = max_tir_rounds

    def _build_prompt(self, informal_statement: str, use_tir: bool = False) -> str:
        system = self.AF_TIR_PROMPT if use_tir else self.AF_SYSTEM_PROMPT
        return (
            f"{system}\n\n"
            f"## Problem (Natural Language)\n{informal_statement}\n\n"
            f"## Lean4 Formalization\n"
        )

    def formalize_single(
        self, informal_statement: str, use_tir: bool = False
    ) -> AFResult:
        """Formalize a single informal statement."""
        prompt = self._build_prompt(informal_statement, use_tir=use_tir)

        if use_tir and self.tool_set is not None:
            # TIR mode: multi-turn with tool feedback (Section 2.1)
            trajectory = self.expert.generate_tir(
                prompt=prompt,
                tool_set=self.tool_set,
                max_rounds=self.max_tir_rounds,
            )
            formal = trajectory.final_output
            return AFResult(
                informal_statement=informal_statement,
                formal_statement=formal,
                is_syntax_correct=trajectory.is_verified,
                is_semantically_consistent=trajectory.is_verified,
                trajectory=trajectory,
            )
        else:
            # Single-turn mode
            response = self.expert.generate_single_turn(prompt=prompt)
            trajectory = Trajectory(
                prompt=prompt,
                responses=[response],
                final_output=response,
            )

            # Verify with tool set if available
            is_syntax_ok = False
            is_semantic_ok = False
            if self.tool_set is not None:
                feedbacks = self.tool_set.run_all(response)
                trajectory.tool_feedbacks.append(feedbacks)
                is_syntax_ok = all(fb.passed for fb in feedbacks)
                is_semantic_ok = is_syntax_ok
                trajectory.is_verified = is_syntax_ok

            return AFResult(
                informal_statement=informal_statement,
                formal_statement=response,
                is_syntax_correct=is_syntax_ok,
                is_semantically_consistent=is_semantic_ok,
                trajectory=trajectory,
            )

    def formalize_batch(
        self, informal_statement: str, use_tir: bool = False
    ) -> AFBatchResult:
        """
        Generate N formalizations for one problem (Eq 1 in the paper).

        D_af = {(x_i, s_{x_i}) | V_syn(s_{x_i}) = SORRY ∩ V_con(s_{x_i}) = 1}
        """
        batch_result = AFBatchResult(informal_statement=informal_statement)

        # First try single-turn for all N responses
        for _ in range(self.num_responses):
            result = self.formalize_single(informal_statement, use_tir=False)
            batch_result.results.append(result)

        # If no single-turn result passes, try TIR mode (Eq 2 in paper)
        if not batch_result.verified_results and use_tir:
            logger.info(
                "No single-turn AF passed; switching to TIR mode for: %s",
                informal_statement[:80],
            )
            # Select the response with fewest errors as starting point
            result = self.formalize_single(informal_statement, use_tir=True)
            batch_result.results.append(result)

        return batch_result

    def formalize_dataset(
        self,
        problems: list[str],
        use_tir: bool = True,
    ) -> list[AFBatchResult]:
        """Formalize a dataset of problems."""
        results = []
        for problem in problems:
            batch = self.formalize_batch(problem, use_tir=use_tir)
            results.append(batch)
            n_verified = len(batch.verified_results)
            logger.info(
                "AF: %d/%d verified for problem: %s",
                n_verified,
                len(batch.results),
                problem[:60],
            )
        return results

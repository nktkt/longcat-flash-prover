"""
Proving Pipeline.

The task of theorem proving is to generate a valid proof in Lean4.
Two proving schemas are supported:

1. Whole-Proof Generation: produce proof p_x in a single interaction
   p_x = π_{θ_pf}(x, s_x)

2. Sketch-Proof Generation: given a sketch d_x, complete each lemma's proof
   p_x = π_{θ_pf}(x, d_x)

Tools: T_pf = {V_syn, V_leg}
  - V_syn: Syntax Verification -> SORRY / PASS / FAIL
  - V_leg: Legality Detection (AST consistency check)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from longcat_flash_prover.models.experts import (
    ExpertType,
    NativeFormalExpert,
    ToolSet,
    Trajectory,
)
from longcat_flash_prover.pipeline.sketching import Sketch

logger = logging.getLogger(__name__)


class ProvingMode(Enum):
    """Proving mode."""

    WHOLE_PROOF = "whole_proof"
    SKETCH_PROOF = "sketch_proof"


@dataclass
class ProofResult:
    """Result of a proving attempt."""

    informal_statement: str
    formal_statement: str
    proof_code: str | None = None
    mode: ProvingMode = ProvingMode.WHOLE_PROOF
    is_syntax_valid: bool = False  # V_syn -> PASS
    is_legal: bool = False  # V_leg -> True
    trajectory: Trajectory | None = None

    @property
    def is_verified(self) -> bool:
        return self.is_syntax_valid and self.is_legal


@dataclass
class ProofBatchResult:
    """Batch result for a single problem's proving attempts."""

    informal_statement: str
    formal_statement: str
    mode: ProvingMode = ProvingMode.WHOLE_PROOF
    results: list[ProofResult] = field(default_factory=list)

    @property
    def verified_results(self) -> list[ProofResult]:
        return [r for r in self.results if r.is_verified]

    @property
    def is_solved(self) -> bool:
        return len(self.verified_results) > 0

    @property
    def best_proof(self) -> str | None:
        verified = self.verified_results
        return verified[0].proof_code if verified else None


class ProvingPipeline:
    """
    Proving pipeline implementing Section 2.1 of the paper.

    Supports whole-proof and sketch-proof generation modes.
    """

    WHOLE_PROOF_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a theorem statement, "
        "generate a complete formal proof in Lean4. The proof must compile "
        "without any 'sorry' placeholders."
    )

    WHOLE_PROOF_TIR_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a theorem statement, "
        "generate a complete formal proof in Lean4. You can interact with the "
        "Lean4 compiler to verify and fix your proof. No 'sorry' allowed."
    )

    SKETCH_PROOF_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a lemma-style sketch "
        "with some 'sorry' placeholders, complete the proof by filling in "
        "all sorry placeholders with valid proofs."
    )

    SKETCH_PROOF_TIR_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a lemma-style sketch "
        "with 'sorry' placeholders, complete each lemma's proof. You can "
        "interact with the Lean4 compiler. Replace all 'sorry' with valid proofs."
    )

    def __init__(
        self,
        expert: NativeFormalExpert,
        tool_set: ToolSet | None = None,
        num_responses: int = 64,
        max_tir_rounds: int = 8,
    ):
        assert expert.expert_type == ExpertType.PROVER
        self.expert = expert
        self.tool_set = tool_set
        self.num_responses = num_responses
        self.max_tir_rounds = max_tir_rounds

    def _build_whole_proof_prompt(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> str:
        system = self.WHOLE_PROOF_TIR_PROMPT if use_tir else self.WHOLE_PROOF_PROMPT
        return (
            f"{system}\n\n"
            f"## Problem\n{informal_statement}\n\n"
            f"## Theorem Statement (Lean4)\n```lean4\n{formal_statement}\n```\n\n"
            f"## Proof\n"
        )

    def _build_sketch_proof_prompt(
        self,
        informal_statement: str,
        sketch: Sketch,
        use_tir: bool = False,
    ) -> str:
        system = self.SKETCH_PROOF_TIR_PROMPT if use_tir else self.SKETCH_PROOF_PROMPT
        return (
            f"{system}\n\n"
            f"## Problem\n{informal_statement}\n\n"
            f"## Sketch (Lean4)\n```lean4\n{sketch.to_lean4()}\n```\n\n"
            f"## Complete Proof\n"
        )

    def prove_whole_single(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> ProofResult:
        """Generate a single whole-proof."""
        prompt = self._build_whole_proof_prompt(
            informal_statement, formal_statement, use_tir
        )

        if use_tir and self.tool_set is not None:
            trajectory = self.expert.generate_tir(
                prompt=prompt,
                tool_set=self.tool_set,
                max_rounds=self.max_tir_rounds,
            )
        else:
            response = self.expert.generate_single_turn(prompt=prompt)
            trajectory = Trajectory(
                prompt=prompt,
                responses=[response],
                final_output=response,
            )

        proof_code = trajectory.final_output
        is_syntax_ok = False
        is_legal_ok = False
        if self.tool_set is not None and proof_code:
            feedbacks = self.tool_set.run_all(proof_code)
            is_syntax_ok = all(fb.passed for fb in feedbacks)
            is_legal_ok = is_syntax_ok
        elif trajectory.is_verified:
            is_syntax_ok = True
            is_legal_ok = True

        return ProofResult(
            informal_statement=informal_statement,
            formal_statement=formal_statement,
            proof_code=proof_code,
            mode=ProvingMode.WHOLE_PROOF,
            is_syntax_valid=is_syntax_ok,
            is_legal=is_legal_ok,
            trajectory=trajectory,
        )

    def prove_sketch_single(
        self,
        informal_statement: str,
        sketch: Sketch,
        use_tir: bool = False,
    ) -> ProofResult:
        """Generate a single sketch-proof by completing all sorry placeholders."""
        prompt = self._build_sketch_proof_prompt(
            informal_statement, sketch, use_tir
        )

        if use_tir and self.tool_set is not None:
            trajectory = self.expert.generate_tir(
                prompt=prompt,
                tool_set=self.tool_set,
                max_rounds=self.max_tir_rounds,
            )
        else:
            response = self.expert.generate_single_turn(prompt=prompt)
            trajectory = Trajectory(
                prompt=prompt,
                responses=[response],
                final_output=response,
            )

        proof_code = trajectory.final_output
        is_syntax_ok = False
        is_legal_ok = False
        if self.tool_set is not None and proof_code:
            feedbacks = self.tool_set.run_all(proof_code)
            is_syntax_ok = all(fb.passed for fb in feedbacks)
            is_legal_ok = is_syntax_ok
        elif trajectory.is_verified:
            is_syntax_ok = True
            is_legal_ok = True

        return ProofResult(
            informal_statement=informal_statement,
            formal_statement=sketch.formal_statement,
            proof_code=proof_code,
            mode=ProvingMode.SKETCH_PROOF,
            is_syntax_valid=is_syntax_ok,
            is_legal=is_legal_ok,
            trajectory=trajectory,
        )

    def prove_whole_batch(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> ProofBatchResult:
        """
        Batch whole-proof generation (Eq 3 / Eq 4 in the paper).

        D_whole_pf = {(x_i, s_{x_i}, p_{x_i}) |
                      (x_i, s_{x_i}) ∈ D_af ∪ D'_af,
                      V_syn(p_{x_i}) = PASS ∩ V_leg(p_{x_i}) = 1}
        """
        batch = ProofBatchResult(
            informal_statement=informal_statement,
            formal_statement=formal_statement,
            mode=ProvingMode.WHOLE_PROOF,
        )

        # Single-turn attempts
        for _ in range(self.num_responses):
            result = self.prove_whole_single(
                informal_statement, formal_statement, use_tir=False
            )
            batch.results.append(result)

        # TIR fallback (Eq 4): select response with fewest errors, re-try with TIR
        if not batch.verified_results and use_tir:
            logger.info("No single-turn whole-proof passed; switching to TIR")
            result = self.prove_whole_single(
                informal_statement, formal_statement, use_tir=True
            )
            batch.results.append(result)

        return batch

    def prove_sketch_batch(
        self,
        informal_statement: str,
        sketch: Sketch,
        use_tir: bool = True,
    ) -> ProofBatchResult:
        """
        Batch sketch-proof generation (Eq 6 in the paper).

        D'_{sk,pf} = {(x_i, d_{x_i}, p^1_{x_i}, τ_{p^1_{x_i}}, ..., p^m_{x_i}) |
                      (x_i, d_{x_i}) ∈ D_sk ∪ D'_sk,
                      V_syn(p^m_{x_i}) = PASS ∩ V_leg(p^m_{x_i}) = 1}

        For sketch-proof, we directly use TIR mode to complete each lemma.
        """
        batch = ProofBatchResult(
            informal_statement=informal_statement,
            formal_statement=sketch.formal_statement,
            mode=ProvingMode.SKETCH_PROOF,
        )

        for _ in range(self.num_responses):
            result = self.prove_sketch_single(
                informal_statement, sketch, use_tir=use_tir
            )
            batch.results.append(result)

        return batch

    def prove(
        self,
        informal_statement: str,
        formal_statement: str,
        sketch: Sketch | None = None,
        use_tir: bool = True,
    ) -> ProofBatchResult:
        """
        Main proving entry point.

        If a sketch is provided, uses sketch-proof mode.
        Otherwise, uses whole-proof mode.
        Falls back from whole-proof to sketch-proof if initial attempts fail.
        """
        if sketch is not None:
            return self.prove_sketch_batch(
                informal_statement, sketch, use_tir=use_tir
            )

        # Try whole-proof first
        whole_result = self.prove_whole_batch(
            informal_statement, formal_statement, use_tir=use_tir
        )
        return whole_result

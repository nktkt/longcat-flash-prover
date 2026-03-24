"""
Sketching Pipeline.

The task of sketching is to generate a lemma-style sketch in Lean4 for a
given formal statement. A sketch d_x = [lemma_1, ..., lemma_n, s_x, body_x]
contains helper lemmas (with 'sorry') and a main proof body.

This is inspired by Divide and Conquer / Dynamic Programming:
  - Helper lemmas decompose the proof into manageable pieces
  - Each lemma can be referenced in subsequent proofs
  - The main body ties everything together

Tools: T_sk = {V_syn, V_theo}
  - V_syn: Syntax check (compile and check for SORRY result)
  - V_theo: Theorem consistency check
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
class Lemma:
    """A helper lemma in a sketch."""

    name: str
    statement: str
    proof: str | None = None  # None means unproved (sorry)

    @property
    def is_proved(self) -> bool:
        return self.proof is not None and "sorry" not in self.proof


@dataclass
class Sketch:
    """
    A lemma-style sketch for a theorem.

    d_x = [lemma_1, ..., lemma_n, s_x, body_x]
    """

    formal_statement: str
    lemmas: list[Lemma] = field(default_factory=list)
    main_body: str = ""
    raw_code: str = ""

    @property
    def num_unproved(self) -> int:
        return sum(1 for l in self.lemmas if not l.is_proved)

    def to_lean4(self) -> str:
        """Convert sketch to Lean4 code."""
        parts = []
        for lemma in self.lemmas:
            if lemma.proof:
                parts.append(f"lemma {lemma.name} : {lemma.statement} := by\n  {lemma.proof}")
            else:
                parts.append(f"lemma {lemma.name} : {lemma.statement} := by sorry")
        parts.append(f"{self.formal_statement} := by\n  {self.main_body}")
        return "\n\n".join(parts)


@dataclass
class SketchResult:
    """Result of sketching for a single problem."""

    informal_statement: str
    formal_statement: str
    sketch: Sketch | None = None
    is_syntax_correct: bool = False
    is_theorem_consistent: bool = False
    trajectory: Trajectory | None = None

    @property
    def is_verified(self) -> bool:
        return self.is_syntax_correct and self.is_theorem_consistent


@dataclass
class SketchBatchResult:
    """Batch result of sketching attempts."""

    informal_statement: str
    formal_statement: str
    results: list[SketchResult] = field(default_factory=list)

    @property
    def verified_results(self) -> list[SketchResult]:
        return [r for r in self.results if r.is_verified]

    @property
    def best_sketch(self) -> Sketch | None:
        verified = self.verified_results
        return verified[0].sketch if verified else None


class SketchingPipeline:
    """
    Sketching pipeline implementing Section 2.1 of the paper.

    Given (x, s_x), generates a lemma-style sketch d_x = π_{θ_sk}(x, s_x).
    """

    SKETCH_SYSTEM_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a theorem statement, "
        "decompose the proof into helper lemmas and a main proof body. "
        "Use 'sorry' as placeholder for unproved lemmas. "
        "This decomposition should make each piece easier to prove."
    )

    SKETCH_TIR_PROMPT = (
        "You are an expert Lean4 theorem prover. Given a theorem statement, "
        "decompose the proof into helper lemmas and a main proof body. "
        "You can interact with the Lean4 compiler to verify your sketch. "
        "Use 'sorry' as placeholder for unproved lemmas."
    )

    def __init__(
        self,
        expert: NativeFormalExpert,
        tool_set: ToolSet | None = None,
        num_responses: int = 64,
        max_tir_rounds: int = 8,
    ):
        assert expert.expert_type == ExpertType.SKETCHER
        self.expert = expert
        self.tool_set = tool_set
        self.num_responses = num_responses
        self.max_tir_rounds = max_tir_rounds

    def _build_prompt(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> str:
        system = self.SKETCH_TIR_PROMPT if use_tir else self.SKETCH_SYSTEM_PROMPT
        return (
            f"{system}\n\n"
            f"## Problem (Natural Language)\n{informal_statement}\n\n"
            f"## Formal Statement (Lean4)\n```lean4\n{formal_statement}\n```\n\n"
            f"## Lemma-Style Sketch\n"
        )

    def _parse_sketch(self, raw_output: str, formal_statement: str) -> Sketch:
        """Parse raw model output into a Sketch structure."""
        sketch = Sketch(
            formal_statement=formal_statement,
            raw_code=raw_output,
        )

        # Parse lemma blocks
        lines = raw_output.strip().split("\n")
        current_block: list[str] = []
        current_name = ""

        for line_idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("lemma ") or stripped.startswith("private lemma "):
                # Save previous block
                if current_name and current_block:
                    body = "\n".join(current_block)
                    is_sorry = "sorry" in body
                    sketch.lemmas.append(
                        Lemma(
                            name=current_name,
                            statement=body.split(":=")[0].strip() if ":=" in body else body,
                            proof=None if is_sorry else body.split(":= by")[-1].strip(),
                        )
                    )
                # Extract new lemma name
                parts = stripped.split()
                name_idx = 1 if parts[0] == "lemma" else 2
                current_name = parts[name_idx] if len(parts) > name_idx else f"lemma_{len(sketch.lemmas)}"
                current_block = [stripped]
            elif stripped.startswith("theorem ") or stripped.startswith("def "):
                # This is the main body
                if current_name and current_block:
                    body = "\n".join(current_block)
                    sketch.lemmas.append(
                        Lemma(
                            name=current_name,
                            statement=body,
                            proof=None if "sorry" in body else body,
                        )
                    )
                sketch.main_body = "\n".join(lines[line_idx:])
                break
            else:
                current_block.append(line)

        if not sketch.main_body:
            sketch.main_body = raw_output

        return sketch

    def sketch_single(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> SketchResult:
        """Generate a single sketch."""
        prompt = self._build_prompt(informal_statement, formal_statement, use_tir)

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

        sketch = self._parse_sketch(trajectory.final_output, formal_statement)

        is_syntax_ok = False
        is_theorem_ok = False
        if self.tool_set is not None and trajectory.final_output:
            feedbacks = self.tool_set.run_all(sketch.to_lean4())
            is_syntax_ok = all(fb.passed for fb in feedbacks)
            is_theorem_ok = is_syntax_ok
        elif trajectory.is_verified:
            is_syntax_ok = True
            is_theorem_ok = True

        return SketchResult(
            informal_statement=informal_statement,
            formal_statement=formal_statement,
            sketch=sketch,
            is_syntax_correct=is_syntax_ok,
            is_theorem_consistent=is_theorem_ok,
            trajectory=trajectory,
        )

    def sketch_batch(
        self,
        informal_statement: str,
        formal_statement: str,
        use_tir: bool = False,
    ) -> SketchBatchResult:
        """
        Generate N sketches for one problem (Eq 5 in the paper).

        D_sk = {(x_i, s_{x_i}, d^1_{x_i}, τ_{d^1_{x_i}}, ..., d^m_{x_i}) |
                (x_i, s_{x_i}) ∈ D_af ∪ D'_af,
                V_syn(d^m_{x_i}) = SORRY ∩ V_theo(d^m_{x_i}) = 1}
        """
        batch = SketchBatchResult(
            informal_statement=informal_statement,
            formal_statement=formal_statement,
        )

        # Single-turn attempts
        for _ in range(self.num_responses):
            result = self.sketch_single(
                informal_statement, formal_statement, use_tir=False
            )
            batch.results.append(result)

        # TIR fallback
        if not batch.verified_results and use_tir:
            logger.info("No single-turn sketch passed; switching to TIR mode")
            result = self.sketch_single(
                informal_statement, formal_statement, use_tir=True
            )
            batch.results.append(result)

        return batch

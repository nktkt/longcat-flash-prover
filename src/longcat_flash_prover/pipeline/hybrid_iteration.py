"""
Hybrid-Experts Iteration Framework.

This is the core data synthesis pipeline (Section 2.2 of the paper).
It iteratively optimizes three experts (AF, Sketcher, Prover) and uses
them to synthesize trajectories for training.

The pipeline produces 6 types of trajectory datasets:
  1. D_af:        Single-turn auto-formalization
  2. D'_af:       TIR auto-formalization
  3. D_whole_pf:  Single-turn whole-proof
  4. D'_whole_pf: TIR whole-proof
  5. D'_sk:       TIR sketching
  6. D'_sk_pf:    TIR sketch-proof

Synthesis follows a curriculum: single-turn first, then TIR.
The progressive approach lets the model perceive task difficulty
and adapt its tool usage.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from longcat_flash_prover.config import SynthesisConfig
from longcat_flash_prover.models.experts import ExpertType, NativeFormalExpert, ToolSet
from longcat_flash_prover.pipeline.auto_formalization import (
    AFBatchResult,
    AutoFormalizationPipeline,
)
from longcat_flash_prover.pipeline.proving import (
    ProofBatchResult,
    ProvingPipeline,
)
from longcat_flash_prover.pipeline.sketching import (
    SketchBatchResult,
    SketchingPipeline,
)

logger = logging.getLogger(__name__)


@dataclass
class TrajectorySet:
    """Collection of all 6 trajectory types from the synthesis pipeline."""

    # Single-turn trajectories (relatively simple tasks)
    d_af: list[AFBatchResult] = field(default_factory=list)
    d_whole_pf: list[ProofBatchResult] = field(default_factory=list)

    # TIR trajectories (more difficult tasks)
    d_af_tir: list[AFBatchResult] = field(default_factory=list)
    d_whole_pf_tir: list[ProofBatchResult] = field(default_factory=list)
    d_sk_tir: list[SketchBatchResult] = field(default_factory=list)
    d_sk_pf_tir: list[ProofBatchResult] = field(default_factory=list)

    @property
    def total_trajectories(self) -> int:
        return (
            len(self.d_af)
            + len(self.d_whole_pf)
            + len(self.d_af_tir)
            + len(self.d_whole_pf_tir)
            + len(self.d_sk_tir)
            + len(self.d_sk_pf_tir)
        )

    def get_sft_trajectories(self) -> list:
        """Get single-turn trajectories for cold-start SFT."""
        return self.d_af + self.d_whole_pf

    def get_tir_trajectories(self) -> list:
        """Get TIR trajectories for RL training."""
        return (
            self.d_af_tir
            + self.d_whole_pf_tir
            + self.d_sk_tir
            + self.d_sk_pf_tir
        )


@dataclass
class ProblemInstance:
    """A single problem instance with its synthesized data."""

    problem_id: str
    informal_statement: str
    formal_statement: str | None = None
    sketch: object | None = None  # Sketch from sketching pipeline
    proof: str | None = None
    is_solved: bool = False


class HybridExpertsIteration:
    """
    Hybrid-Experts Iteration Framework (Section 2.2).

    Orchestrates AF, Sketcher, and Prover experts to synthesize
    verified trajectories through a progressive pipeline:

    1. AF: x -> s_x (formalize)
    2. Whole-Proof: (x, s_x) -> p_x (prove directly)
    3. Sketch: (x, s_x) -> d_x (decompose)
    4. Sketch-Proof: (x, d_x) -> p_x (prove via sketch)

    Each step tries single-turn first, then falls back to TIR.
    """

    def __init__(
        self,
        af_expert: NativeFormalExpert,
        sketcher_expert: NativeFormalExpert,
        prover_expert: NativeFormalExpert,
        af_tool_set: ToolSet | None = None,
        sk_tool_set: ToolSet | None = None,
        pf_tool_set: ToolSet | None = None,
        config: SynthesisConfig | None = None,
    ):
        config = config or SynthesisConfig()

        self.af_pipeline = AutoFormalizationPipeline(
            expert=af_expert,
            tool_set=af_tool_set,
            num_responses=config.num_responses,
            max_tir_rounds=config.max_tir_rounds,
        )
        self.sketch_pipeline = SketchingPipeline(
            expert=sketcher_expert,
            tool_set=sk_tool_set,
            num_responses=config.num_responses,
            max_tir_rounds=config.max_tir_rounds,
        )
        self.proving_pipeline = ProvingPipeline(
            expert=prover_expert,
            tool_set=pf_tool_set,
            num_responses=config.num_responses,
            max_tir_rounds=config.max_tir_rounds,
        )
        self.config = config

    def synthesize_single(self, problem: ProblemInstance) -> ProblemInstance:
        """
        Run the full synthesis pipeline for a single problem.

        Steps 1-6 from Section 2.2:
        1. Auto-formalize x -> s_x
        2. If AF fails single-turn, use TIR mode
        3. Whole-proof (x, s_x) -> p_x
        4. If whole-proof fails, use TIR
        5. Sketch (x, s_x) -> d_x
        6. Sketch-proof (x, d_x) -> p_x via TIR
        """
        x = problem.informal_statement

        # Step 1-2: Auto-Formalization
        af_result = self.af_pipeline.formalize_batch(x, use_tir=True)
        formal = af_result.best_formal_statement
        if formal is None:
            logger.warning("AF failed for problem: %s", x[:60])
            return problem

        problem.formal_statement = formal

        # Step 3-4: Whole-Proof Generation
        proof_result = self.proving_pipeline.prove_whole_batch(
            x, formal, use_tir=True
        )
        if proof_result.is_solved:
            problem.proof = proof_result.best_proof
            problem.is_solved = True
            return problem

        # Step 5: Sketching (for problems that whole-proof couldn't solve)
        sketch_result = self.sketch_pipeline.sketch_batch(
            x, formal, use_tir=True
        )
        best_sketch = sketch_result.best_sketch
        if best_sketch is None:
            logger.warning("Sketching failed for problem: %s", x[:60])
            return problem

        problem.sketch = best_sketch

        # Step 6: Sketch-Proof Generation
        sketch_proof_result = self.proving_pipeline.prove_sketch_batch(
            x, best_sketch, use_tir=True
        )
        if sketch_proof_result.is_solved:
            problem.proof = sketch_proof_result.best_proof
            problem.is_solved = True

        return problem

    def synthesize_batch(
        self,
        problems: list[ProblemInstance],
    ) -> TrajectorySet:
        """
        Run synthesis pipeline for a batch of problems.

        Returns 6 trajectory sets (D_af, D'_af, D_whole_pf, etc.)
        organized by mode and task type.
        """
        trajectory_set = TrajectorySet()

        for problem in problems:
            x = problem.informal_statement
            logger.info("Synthesizing trajectories for: %s", x[:60])

            # --- Auto-Formalization ---
            af_result = self.af_pipeline.formalize_batch(x, use_tir=True)

            # Separate single-turn verified vs TIR verified
            for r in af_result.results:
                if r.is_verified:
                    if r.trajectory and r.trajectory.num_rounds > 1:
                        trajectory_set.d_af_tir.append(af_result)
                    else:
                        trajectory_set.d_af.append(af_result)
                    break

            formal = af_result.best_formal_statement
            if formal is None:
                continue

            problem.formal_statement = formal

            # --- Whole-Proof Generation ---
            wp_result = self.proving_pipeline.prove_whole_batch(
                x, formal, use_tir=True
            )

            if wp_result.is_solved:
                for r in wp_result.verified_results:
                    if r.trajectory and r.trajectory.num_rounds > 1:
                        trajectory_set.d_whole_pf_tir.append(wp_result)
                    else:
                        trajectory_set.d_whole_pf.append(wp_result)
                    break

                problem.proof = wp_result.best_proof
                problem.is_solved = True
                continue

            # --- Sketching (for unsolved problems) ---
            sk_result = self.sketch_pipeline.sketch_batch(
                x, formal, use_tir=True
            )
            best_sketch = sk_result.best_sketch
            if best_sketch is None:
                continue

            trajectory_set.d_sk_tir.append(sk_result)
            problem.sketch = best_sketch

            # --- Sketch-Proof Generation ---
            sp_result = self.proving_pipeline.prove_sketch_batch(
                x, best_sketch, use_tir=True
            )
            if sp_result.is_solved:
                trajectory_set.d_sk_pf_tir.append(sp_result)
                problem.proof = sp_result.best_proof
                problem.is_solved = True

        solved = sum(1 for p in problems if p.is_solved)
        logger.info(
            "Synthesis complete: %d/%d problems solved, %d total trajectories",
            solved,
            len(problems),
            trajectory_set.total_trajectories,
        )
        return trajectory_set

    def iterate(
        self,
        problems: list[ProblemInstance],
        num_iterations: int = 3,
    ) -> list[TrajectorySet]:
        """
        Run multiple iterations of the hybrid-experts framework.

        Each iteration:
        1. Synthesize trajectories with current experts
        2. Filter and curate data
        3. (External) Retrain experts on new data

        Section 2.3: Experts Self-Evolving
        """
        all_trajectory_sets = []

        for iteration in range(num_iterations):
            logger.info("=== Iteration %d/%d ===", iteration + 1, num_iterations)

            trajectory_set = self.synthesize_batch(problems)
            all_trajectory_sets.append(trajectory_set)

            # Filter solved problems - keep unsolved for next iteration
            unsolved = [p for p in problems if not p.is_solved]
            logger.info(
                "Iteration %d: %d unsolved problems remaining",
                iteration + 1,
                len(unsolved),
            )

            if not unsolved:
                logger.info("All problems solved!")
                break

            problems = unsolved

        return all_trajectory_sets

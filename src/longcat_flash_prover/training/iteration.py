"""
Iteration Phase (Section 3.1 of the paper).

In the iteration phase:
1. The cold-start model becomes the new expert
2. Trajectories for each native formal reasoning task are synthesized
   using this new expert
3. General data is also incorporated for informal reasoning
4. The model is trained using domain-mixed SFT + agentic TIR RL
5. Multiple iterations are performed to improve performance

The expert iteration cycle:
  Cold-start model -> Synthesize -> Train (SFT + RL) -> Better model
  -> Synthesize again -> ... -> Final LongCat-Flash-Prover
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from longcat_flash_prover.config import LongCatConfig
from longcat_flash_prover.data.difficulty import DifficultyEstimator
from longcat_flash_prover.data.sampling import DiversitySampler, TrajectoryStats
from longcat_flash_prover.data.synthesis import (
    SynthesisDataset,
    SynthesizedTrajectory,
    TrajectorySynthesizer,
)
from longcat_flash_prover.hispo.policy_optimization import HisPOTrainer
from longcat_flash_prover.training.sft import SFTTrainer

logger = logging.getLogger(__name__)


class IterationTrainer:
    """
    Iteration phase trainer.

    Each iteration:
    1. Synthesize trajectories with current model as expert
    2. Curate data (decontaminate, deduplicate, filter)
    3. Estimate difficulty, split into SFT and RL sets
    4. Domain-mixed SFT
    5. Agentic TIR RL (HisPO)
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: LongCatConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        self.synthesizer = TrajectorySynthesizer()
        self.difficulty_estimator = DifficultyEstimator()
        self.diversity_sampler = DiversitySampler(seed=config.training.seed)

    def _prepare_iteration_data(
        self,
        trajectories: list[SynthesizedTrajectory],
        general_data: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """
        Prepare data for one iteration.

        Returns:
            (sft_data, rl_data)
        """
        curated = self.synthesizer.curate(trajectories)

        # Difficulty estimation
        problem_ids = list({t.problem_id for t in curated.trajectories})
        success_counts: dict[str, int] = {}
        for t in curated.trajectories:
            success_counts[t.problem_id] = (
                success_counts.get(t.problem_id, 0) + 1
            )

        profile = self.difficulty_estimator.estimate(
            problem_ids=problem_ids,
            success_counts=success_counts,
            total_attempts=self.config.synthesis.num_responses,
        )

        # Split by difficulty for SFT and RL
        sft_problem_ids, rl_problem_ids = self.difficulty_estimator.get_training_split(
            profile
        )
        sft_ids_set = set(sft_problem_ids)
        rl_ids_set = set(rl_problem_ids)

        # Diversity sampling for SFT subset
        sft_trajectories = [
            t for t in curated.trajectories if t.problem_id in sft_ids_set
        ]
        sft_stats = [
            TrajectoryStats(
                trajectory_id=t.trajectory_id,
                problem_id=t.problem_id,
                trajectory_type=t.trajectory_type.value,
                length=t.token_count,
                num_tool_calls=t.num_tool_interactions,
            )
            for t in sft_trajectories
        ]
        sft_sampled = self.diversity_sampler.sample_one_per_prompt(sft_stats)
        selected_ids = {t.trajectory_id for t in sft_sampled.selected_trajectories}
        selected_sft = [t for t in sft_trajectories if t.trajectory_id in selected_ids]

        # Create SFT dataset
        sft_dataset = SynthesisDataset(trajectories=selected_sft)
        sft_data = self.synthesizer.create_sft_dataset(sft_dataset)

        # Mix with general data for SFT
        if general_data:
            sft_data.extend(general_data)

        # Create RL dataset (prompts only)
        rl_trajectories = [
            t for t in curated.trajectories if t.problem_id in rl_ids_set
        ]
        rl_dataset = SynthesisDataset(trajectories=rl_trajectories)
        rl_data = self.synthesizer.create_rl_dataset(rl_dataset)

        summary = self.difficulty_estimator.summary(profile)
        logger.info("Difficulty profile: %s", summary)
        logger.info("SFT data: %d samples, RL data: %d prompts", len(sft_data), len(rl_data))

        return sft_data, rl_data

    def train_iteration(
        self,
        trajectories: list[SynthesizedTrajectory],
        general_data: list[dict[str, Any]] | None = None,
        iteration_idx: int = 0,
        output_dir: str | Path = "./outputs",
    ) -> nn.Module:
        """
        Run a single iteration of SFT + RL.

        1. Prepare and split data
        2. Domain-mixed SFT
        3. Agentic TIR RL with HisPO
        """
        output_dir = Path(output_dir) / f"iteration_{iteration_idx}"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=== Iteration %d ===", iteration_idx + 1)

        # Prepare data
        sft_data, rl_data = self._prepare_iteration_data(
            trajectories, general_data
        )

        # Phase 1: Domain-mixed SFT
        logger.info("--- SFT Phase ---")
        sft_trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            learning_rate=self.config.training.cold_start.sft_lr,
            max_length=self.config.model.max_seq_length,
        )
        sft_trainer.train(
            train_data=sft_data,
            num_epochs=self.config.training.iteration.sft_epochs,
            batch_size=self.config.training.cold_start.sft_batch_size,
        )

        # Phase 2: Agentic TIR RL with HisPO
        logger.info("--- RL Phase (HisPO) ---")
        if rl_data:
            hispo_trainer = HisPOTrainer(
                policy_model=self.model,
                config=self.config.hispo,
            )
            # Wrap prompts as a simple iterable dataset
            prompt_dataset = [[d["prompt"] for d in rl_data]]
            hispo_trainer.train(
                dataset=prompt_dataset,
                num_steps=self.config.training.iteration.rl_steps,
            )
        else:
            logger.warning("No RL data available, skipping RL phase")

        # Save checkpoint
        torch.save(
            self.model.state_dict(),
            output_dir / "model.pt",
        )
        logger.info("Iteration %d model saved to %s", iteration_idx + 1, output_dir)

        return self.model

    def train(
        self,
        all_trajectories: list[list[SynthesizedTrajectory]],
        general_data: list[dict[str, Any]] | None = None,
        output_dir: str | Path = "./outputs",
    ) -> nn.Module:
        """
        Run the full iteration phase with multiple iterations.

        Args:
            all_trajectories: List of trajectory sets, one per iteration.
                If fewer sets than num_iterations, the last set is reused.
            general_data: General-purpose training data
            output_dir: Output directory
        """
        num_iterations = self.config.training.iteration.num_iterations

        for i in range(num_iterations):
            # Get trajectories for this iteration
            traj_idx = min(i, len(all_trajectories) - 1)
            trajectories = all_trajectories[traj_idx]

            self.model = self.train_iteration(
                trajectories=trajectories,
                general_data=general_data,
                iteration_idx=i,
                output_dir=output_dir,
            )

        return self.model

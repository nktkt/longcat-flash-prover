"""
Main Trainer for LongCat-Flash-Prover.

Orchestrates the full training pipeline:
1. Cold-start phase: SFT on synthesized trajectories
2. Iteration phase: multiple rounds of SFT + agentic TIR RL (HisPO)

The training process (Figure 3 in the paper):
  LongCat Mid-train Base Model
  -> Cold-Start Phase (domain-mixed SFT)
  -> Cold-Start Model
  -> Iteration Phase (synthesize -> SFT -> TIR RL) x N
  -> LongCat-Flash-Prover
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from longcat_flash_prover.config import LongCatConfig
from longcat_flash_prover.data.synthesis import SynthesizedTrajectory
from longcat_flash_prover.training.cold_start import ColdStartTrainer
from longcat_flash_prover.training.iteration import IterationTrainer

logger = logging.getLogger(__name__)


class LongCatTrainer:
    """
    Top-level trainer for the LongCat-Flash-Prover training pipeline.

    Implements the complete training process from Figure 3:
    1. Cold-Start Phase
    2. Iteration Phase (repeated N times)

    Each phase combines domain-mixed SFT with agentic TIR RL.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        config: LongCatConfig,
        output_dir: str | Path = "./outputs",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_cold_start(
        self,
        formal_trajectories: list[SynthesizedTrajectory],
        general_data: list[dict[str, Any]] | None = None,
    ) -> nn.Module:
        """
        Run the cold-start phase.

        Uses ATF-32B synthesized data + LongCat-Flash-Thinking-2601
        trajectories to create the initial cold-start model.
        """
        logger.info("=" * 60)
        logger.info("COLD-START PHASE")
        logger.info("=" * 60)

        cold_start_trainer = ColdStartTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            config=self.config,
        )

        self.model = cold_start_trainer.train(
            formal_trajectories=formal_trajectories,
            general_data=general_data,
            output_dir=self.output_dir / "cold_start",
        )

        return self.model

    def run_iterations(
        self,
        trajectory_sets: list[list[SynthesizedTrajectory]],
        general_data: list[dict[str, Any]] | None = None,
    ) -> nn.Module:
        """
        Run the iteration phase.

        Each iteration:
        1. Uses current model as the new expert
        2. Synthesizes trajectories
        3. Trains with domain-mixed SFT + agentic TIR RL (HisPO)
        """
        logger.info("=" * 60)
        logger.info("ITERATION PHASE")
        logger.info("=" * 60)

        iteration_trainer = IterationTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            config=self.config,
        )

        self.model = iteration_trainer.train(
            all_trajectories=trajectory_sets,
            general_data=general_data,
            output_dir=self.output_dir / "iterations",
        )

        return self.model

    def train(
        self,
        cold_start_trajectories: list[SynthesizedTrajectory],
        iteration_trajectories: list[list[SynthesizedTrajectory]],
        general_data: list[dict[str, Any]] | None = None,
    ) -> nn.Module:
        """
        Run the complete training pipeline.

        Args:
            cold_start_trajectories: Trajectories for cold-start SFT
            iteration_trajectories: List of trajectory sets for each iteration
            general_data: General-purpose training data (conversation, STEM, etc.)

        Returns:
            The trained LongCat-Flash-Prover model
        """
        start_time = time.time()

        logger.info("=" * 60)
        logger.info("LongCat-Flash-Prover Training Pipeline")
        logger.info("=" * 60)
        logger.info("Config: %s", self.config.model.name)
        logger.info("Cold-start trajectories: %d", len(cold_start_trajectories))
        logger.info(
            "Iteration trajectory sets: %d", len(iteration_trajectories)
        )
        logger.info("General data: %d", len(general_data) if general_data else 0)
        logger.info("Num iterations: %d", self.config.training.iteration.num_iterations)

        # Phase 1: Cold-Start
        self.model = self.run_cold_start(
            formal_trajectories=cold_start_trajectories,
            general_data=general_data,
        )

        # Phase 2: Iterations
        self.model = self.run_iterations(
            trajectory_sets=iteration_trajectories,
            general_data=general_data,
        )

        # Save final model
        final_path = self.output_dir / "final_model.pt"
        torch.save(self.model.state_dict(), final_path)

        elapsed = time.time() - start_time
        logger.info("=" * 60)
        logger.info("Training complete in %.1f seconds", elapsed)
        logger.info("Final model saved to %s", final_path)
        logger.info("=" * 60)

        return self.model

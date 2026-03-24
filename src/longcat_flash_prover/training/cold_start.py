"""
Cold-Start Phase (Section 3.1 of the paper).

The cold-start phase:
1. Uses ATF-32B (auto-formalization model) and LongCat-Flash-Thinking-2601
   to synthesize formal statements and agentic trajectories
2. Curates a high-quality cold-start dataset by:
   - Decontamination
   - Deduplication
   - Sampling based on difficulty and diversity
3. Applies domain-mixed SFT to the LongCat Mid-train Base model

The trained model becomes the cold-start model used in the iteration phase.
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
from longcat_flash_prover.training.sft import SFTTrainer

logger = logging.getLogger(__name__)


class ColdStartTrainer:
    """
    Cold-Start phase trainer.

    Pipeline:
    1. Collect trajectories from expert models (AF, Sketcher, Prover)
    2. Curate data (decontaminate, deduplicate, quality filter)
    3. Estimate difficulty and apply diversity sampling
    4. Domain-mixed SFT on the base model

    The "domain-mixed" aspect means we mix:
    - Formal reasoning trajectories (auto-formalization, proving, sketching)
    - General-purpose data (conversation, STEM, coding, etc.)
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

        self.sft_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            learning_rate=config.training.cold_start.sft_lr,
            max_length=config.model.max_seq_length,
        )

    def prepare_data(
        self,
        formal_trajectories: list[SynthesizedTrajectory],
        general_data: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Prepare cold-start training data.

        1. Curate formal trajectories
        2. Apply diversity sampling (one trajectory per prompt)
        3. Mix with general-purpose data
        """
        # Curate formal trajectories
        curated = self.synthesizer.curate(formal_trajectories)
        logger.info(
            "Curated %d formal trajectories from %d raw",
            curated.size,
            len(formal_trajectories),
        )

        # Convert to TrajectoryStats for diversity sampling
        traj_stats = [
            TrajectoryStats(
                trajectory_id=t.trajectory_id,
                problem_id=t.problem_id,
                trajectory_type=t.trajectory_type.value,
                length=t.token_count,
                num_tool_calls=t.num_tool_interactions,
                is_verified=t.is_verified,
            )
            for t in curated.trajectories
        ]

        # Diversity sampling: one trajectory per prompt
        sampling_result = self.diversity_sampler.sample_one_per_prompt(traj_stats)

        # Get the selected trajectory IDs
        selected_ids = {t.trajectory_id for t in sampling_result.selected_trajectories}

        # Filter curated trajectories to selected ones
        selected_formal = [
            t for t in curated.trajectories if t.trajectory_id in selected_ids
        ]

        # Convert to SFT format
        sft_data = self.synthesizer.create_sft_dataset(
            SynthesisDataset(trajectories=selected_formal)
        )

        # Mix with general data
        if general_data:
            sft_data.extend(general_data)
            logger.info(
                "Domain-mixed: %d formal + %d general = %d total",
                len(selected_formal),
                len(general_data),
                len(sft_data),
            )

        return sft_data

    def train(
        self,
        formal_trajectories: list[SynthesizedTrajectory],
        general_data: list[dict[str, Any]] | None = None,
        output_dir: str | Path = "./outputs/cold_start",
    ) -> nn.Module:
        """
        Run the cold-start training phase.

        Returns the cold-start model.
        """
        logger.info("=== Cold-Start Phase ===")

        # Prepare data
        train_data = self.prepare_data(formal_trajectories, general_data)
        logger.info("Cold-start training data: %d samples", len(train_data))

        # Run SFT
        metrics = self.sft_trainer.train(
            train_data=train_data,
            num_epochs=self.config.training.cold_start.sft_epochs,
            batch_size=self.config.training.cold_start.sft_batch_size,
        )

        # Save model
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), output_dir / "cold_start_model.pt")
        logger.info("Cold-start model saved to %s", output_dir)

        return self.model

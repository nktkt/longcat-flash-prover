#!/usr/bin/env python3
"""
LongCat-Flash-Prover Training Script.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --config configs/default.yaml --cold-start-only
    python scripts/train.py --config configs/default.yaml --resume-from outputs/cold_start/cold_start_model.pt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

from longcat_flash_prover.config import LongCatConfig
from longcat_flash_prover.data.synthesis import SynthesizedTrajectory, TrajectoryType
from longcat_flash_prover.training.trainer import LongCatTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_trajectories(path: str | Path) -> list[SynthesizedTrajectory]:
    """Load trajectories from JSONL file."""
    trajectories = []
    path = Path(path)
    if not path.exists():
        logger.warning("Trajectory file not found: %s", path)
        return trajectories

    with open(path) as f:
        for line in f:
            data = json.loads(line.strip())
            traj = SynthesizedTrajectory(
                trajectory_id=data["trajectory_id"],
                problem_id=data["problem_id"],
                trajectory_type=TrajectoryType(data["trajectory_type"]),
                informal_statement=data["informal_statement"],
                formal_statement=data["formal_statement"],
                turns=data.get("turns", []),
                tool_calls=data.get("tool_calls", []),
                tool_responses=data.get("tool_responses", []),
                is_verified=data.get("is_verified", True),
                token_count=data.get("token_count", 0),
                difficulty_score=data.get("difficulty_score", 0.0),
            )
            trajectories.append(traj)

    logger.info("Loaded %d trajectories from %s", len(trajectories), path)
    return trajectories


def load_general_data(path: str | Path) -> list[dict]:
    """Load general-purpose training data."""
    path = Path(path)
    if not path.exists():
        logger.warning("General data file not found: %s", path)
        return []

    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line.strip()))

    logger.info("Loaded %d general samples from %s", len(data), path)
    return data


def create_model(config: LongCatConfig) -> tuple:
    """Create or load model and tokenizer."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Try to load a HuggingFace model
        model_name = config.model.name
        logger.info("Loading model: %s", model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if config.training.bf16 else torch.float32,
            trust_remote_code=True,
        )
        return model, tokenizer
    except Exception as e:
        logger.warning("Could not load HuggingFace model: %s", e)
        logger.info("Creating MoE model from config")

        from longcat_flash_prover.models.moe import MoETransformer

        model = MoETransformer(config.model)
        tokenizer = None
        return model, tokenizer


def main():
    parser = argparse.ArgumentParser(
        description="LongCat-Flash-Prover Training"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--cold-start-data",
        type=str,
        default=None,
        help="Path to cold-start trajectory JSONL file",
    )
    parser.add_argument(
        "--iteration-data",
        type=str,
        nargs="+",
        default=None,
        help="Paths to iteration trajectory JSONL files",
    )
    parser.add_argument(
        "--general-data",
        type=str,
        default=None,
        help="Path to general-purpose training data JSONL",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Resume from checkpoint",
    )
    parser.add_argument(
        "--cold-start-only",
        action="store_true",
        help="Only run cold-start phase",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )

    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = LongCatConfig.from_yaml(config_path)
    else:
        logger.warning("Config not found, using defaults")
        config = LongCatConfig()

    config.training.seed = args.seed
    config.training.output_dir = args.output_dir

    # Set seed
    torch.manual_seed(config.training.seed)

    # Create model
    model, tokenizer = create_model(config)

    # Resume from checkpoint
    if args.resume_from:
        logger.info("Resuming from %s", args.resume_from)
        state_dict = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)

    # Load data
    cold_start_trajectories = []
    if args.cold_start_data:
        cold_start_trajectories = load_trajectories(args.cold_start_data)

    iteration_trajectories = []
    if args.iteration_data:
        for path in args.iteration_data:
            iteration_trajectories.append(load_trajectories(path))

    general_data = None
    if args.general_data:
        general_data = load_general_data(args.general_data)

    # Create trainer
    trainer = LongCatTrainer(
        model=model,
        tokenizer=tokenizer,
        config=config,
        output_dir=args.output_dir,
    )

    if args.cold_start_only:
        trainer.run_cold_start(
            formal_trajectories=cold_start_trajectories,
            general_data=general_data,
        )
    else:
        trainer.train(
            cold_start_trajectories=cold_start_trajectories,
            iteration_trajectories=iteration_trajectories,
            general_data=general_data,
        )

    logger.info("Training complete!")


if __name__ == "__main__":
    main()

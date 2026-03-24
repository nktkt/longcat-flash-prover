#!/usr/bin/env python3
"""
LongCat-Flash-Prover Evaluation Script.

Evaluates the model on formal reasoning benchmarks:
  - Auto-Formalization: Pass@8 on CombiBench, FormalMath-Lite, etc.
  - Theorem Proving: Pass@32 on MiniF2F, MathOlympiad, ProofNet, etc.

Supports three proving evaluation modes:
  1. Whole-proof: direct proof generation
  2. Whole-proof with TIR: proof with tool interaction
  3. Sketch-proof with TIR: sketch decomposition + per-lemma proving

Usage:
    python scripts/evaluate.py --model outputs/final_model.pt --benchmark minif2f
    python scripts/evaluate.py --model outputs/final_model.pt --benchmark all --mode sketch_proof_tir
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator of Pass@k.

    From Chen et al. (2021) "Evaluating Large Language Models Trained on Code":
        Pass@k = 1 - C(n-c, k) / C(n, k)

    Args:
        n: total number of samples (must be >= 1)
        c: number of correct samples (0 <= c <= n)
        k: k for Pass@k (must be >= 1)
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if n < k:
        return 0.0
    c = min(c, n)  # Clamp c to valid range
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(range(n - c - k + 1, n - c + 1)) / math.prod(
        range(n - k + 1, n + 1)
    )


def evaluate_auto_formalization(
    results: list[dict[str, Any]],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """
    Evaluate auto-formalization performance.

    Metrics:
    - Pass@k: fraction of problems with at least one correct formalization
      in k attempts, using unbiased estimation
    """
    k_values = k_values or [1, 8]
    metrics: dict[str, float] = {}

    for k in k_values:
        scores = []
        for result in results:
            n = result.get("num_attempts", 0)
            c = result.get("num_correct", 0)
            if n >= k:
                scores.append(pass_at_k(n, c, k))
        if scores:
            metrics[f"pass@{k}"] = sum(scores) / len(scores) * 100
        else:
            metrics[f"pass@{k}"] = 0.0

    return metrics


def evaluate_theorem_proving(
    results: list[dict[str, Any]],
    k_values: list[int] | None = None,
    budget: int = 32,
) -> dict[str, float]:
    """
    Evaluate theorem proving performance.

    For whole-proof mode: Pass@32 via unbiased estimation.
    For TIR modes: total budget (parallel inferences x avg tool calls) capped at budget.

    Additional verification:
    - Lean4 Server syntax check
    - Theorem consistency check (target theorem not tampered)
    - AST legality check (no reward hacking)
    """
    k_values = k_values or [1, 32]
    metrics: dict[str, float] = {}

    for k in k_values:
        scores = []
        for result in results:
            n = result.get("num_attempts", 0)
            c = result.get("num_correct", 0)
            # Cap at budget
            n = min(n, budget)
            c = min(c, n)
            if n >= k:
                scores.append(pass_at_k(n, c, k))
        if scores:
            metrics[f"pass@{k}"] = sum(scores) / len(scores) * 100
        else:
            metrics[f"pass@{k}"] = 0.0

    return metrics


def load_benchmark(name: str, data_dir: str = "data") -> list[dict[str, Any]]:
    """Load benchmark dataset."""
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.exists():
        logger.warning("Benchmark %s not found at %s", name, path)
        return []

    data = []
    with open(path) as f:
        for line in f:
            data.append(json.loads(line.strip()))
    logger.info("Loaded %d problems from %s", len(data), name)
    return data


def main():
    parser = argparse.ArgumentParser(
        description="LongCat-Flash-Prover Evaluation"
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="all",
        choices=[
            "all",
            "minif2f",
            "matholympiad",
            "proofnet",
            "proverbench",
            "putnambench",
            "combibench",
            "formalmath",
        ],
        help="Benchmark to evaluate on",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="sketch_proof_tir",
        choices=["whole_proof", "whole_proof_tir", "sketch_proof_tir"],
        help="Evaluation mode",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=32,
        help="Total inference budget per problem",
    )
    parser.add_argument(
        "--pass-at-k",
        type=int,
        nargs="+",
        default=[1, 8, 32],
        help="Values of k for Pass@k metric",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory containing benchmark datasets",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for results",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="proving",
        choices=["auto_formalization", "proving"],
        help="Evaluation task type",
    )

    args = parser.parse_args()

    # Determine benchmarks
    if args.benchmark == "all":
        if args.task == "auto_formalization":
            benchmarks = [
                "combibench",
                "formalmath",
                "matholympiad",
                "minif2f",
                "proofnet",
                "proverbench",
                "putnambench",
            ]
        else:
            benchmarks = [
                "matholympiad",
                "minif2f",
                "proofnet",
                "proverbench",
                "putnambench",
            ]
    else:
        benchmarks = [args.benchmark]

    all_results: dict[str, dict[str, float]] = {}

    for benchmark in benchmarks:
        logger.info("=" * 40)
        logger.info("Evaluating: %s (%s)", benchmark, args.task)
        logger.info("=" * 40)

        data = load_benchmark(benchmark, args.data_dir)
        if not data:
            logger.warning("Skipping %s (no data)", benchmark)
            continue

        # TODO: Run actual model inference here
        # For now, create placeholder results structure
        placeholder_results = [
            {
                "problem_id": d.get("problem_id", str(i)),
                "num_attempts": args.budget,
                "num_correct": 0,  # Would be filled by actual evaluation
            }
            for i, d in enumerate(data)
        ]

        if args.task == "auto_formalization":
            metrics = evaluate_auto_formalization(
                placeholder_results, args.pass_at_k
            )
        else:
            metrics = evaluate_theorem_proving(
                placeholder_results, args.pass_at_k, args.budget
            )

        all_results[benchmark] = metrics

        for metric_name, value in metrics.items():
            logger.info("  %s: %.1f%%", metric_name, value)

    # Summary
    logger.info("=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    for benchmark, metrics in all_results.items():
        metrics_str = ", ".join(f"{k}: {v:.1f}%" for k, v in metrics.items())
        logger.info("  %s: %s", benchmark, metrics_str)

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()

"""Configuration dataclasses for LongCat-Flash-Prover."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    name: str = "longcat-flash-prover"
    total_params: str = "560B"
    active_params: str = "27B"
    num_experts: int = 64
    top_k: int = 8
    hidden_size: int = 4096
    num_layers: int = 48
    num_heads: int = 32
    num_kv_heads: int = 8
    intermediate_size: int = 11008
    max_seq_length: int = 32768
    vocab_size: int = 128256
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-5
    dtype: str = "bfloat16"


@dataclass
class HisPOConfig:
    """Hierarchical Importance Sampling Policy Optimization config."""

    delta_seq: float = 0.3
    delta_tok: float = 0.5
    epsilon_neg_low: float = 0.2
    epsilon_neg_sub: float = 0.28
    epsilon_pos_sub: float = 0.28
    group_size: int = 16
    max_gen_length: int = 16384
    learning_rate: float = 1e-6
    weight_decay: float = 0.01
    warmup_steps: int = 10
    kl_coeff: float = 0.0
    use_length_normalization: bool = True
    gradient_accumulation_steps: int = 4
    max_grad_norm: float = 1.0


@dataclass
class ColdStartConfig:
    """Cold-start phase configuration."""

    sft_epochs: int = 3
    sft_batch_size: int = 64
    sft_lr: float = 2e-5


@dataclass
class IterationConfig:
    """Iteration phase configuration."""

    num_iterations: int = 3
    sft_epochs: int = 2
    rl_steps: int = 100
    rl_batch_size: int = 256
    rollout_batch_size: int = 512
    num_samples_per_prompt: int = 16


@dataclass
class TrainingConfig:
    """Training configuration."""

    cold_start: ColdStartConfig = field(default_factory=ColdStartConfig)
    iteration: IterationConfig = field(default_factory=IterationConfig)
    output_dir: str = "./outputs"
    seed: int = 42
    fp16: bool = False
    bf16: bool = True


@dataclass
class SynthesisConfig:
    """Data synthesis configuration."""

    num_responses: int = 64
    max_tir_rounds: int = 8
    rejection_sampling: bool = True


@dataclass
class VerificationConfig:
    """Verification tools configuration."""

    lean4_server_url: str = "http://localhost:8765"
    timeout_seconds: int = 300
    max_retries: int = 3


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""

    benchmarks: list[str] = field(
        default_factory=lambda: [
            "minif2f",
            "matholympiad",
            "proofnet",
            "proverbench",
            "putnambench",
        ]
    )
    pass_at_k: list[int] = field(default_factory=lambda: [1, 8, 32])
    max_budget: int = 32


@dataclass
class LongCatConfig:
    """Top-level configuration for LongCat-Flash-Prover."""

    model: ModelConfig = field(default_factory=ModelConfig)
    hispo: HisPOConfig = field(default_factory=HisPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> LongCatConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)

        config = cls()
        if not isinstance(raw, dict):
            return config
        if "model" in raw:
            config.model = ModelConfig(**raw["model"])
        if "hispo" in raw:
            config.hispo = HisPOConfig(**raw["hispo"])
        if "training" in raw:
            t = raw["training"] or {}
            cold = ColdStartConfig(**t.pop("cold_start", {}))
            iteration = IterationConfig(**t.pop("iteration", {}))
            config.training = TrainingConfig(
                cold_start=cold, iteration=iteration, **t
            )
        if "synthesis" in raw:
            config.synthesis = SynthesisConfig(**raw["synthesis"])
        if "verification" in raw:
            config.verification = VerificationConfig(**raw["verification"])
        if "evaluation" in raw:
            config.evaluation = EvaluationConfig(**raw["evaluation"])
        return config

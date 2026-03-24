"""Native Formal Expert wrappers for LongCat-Flash-Prover.

The paper decomposes native formal reasoning into three expert capabilities:

    Auto-Formalization (AF):  x  -> s_x       (NL to Lean4 statement)
    Sketcher (SK):            s_x -> d_x       (lemma-style sketch)
    Prover (PF):              s_x (or d_x) -> proof

Each expert can operate in single-turn mode (one-shot generation) or
Tool-Integrated Reasoning (TIR) mode where the model interacts with
verification tools across multiple rounds.

Tool sets per expert (from the paper):
    T_af = {V_syn, V_con}   -- syntax detection, semantic consistency
    T_sk = {V_syn, V_theo}  -- syntax detection, theorem consistency
    T_pf = {V_syn, V_leg}   -- syntax verification, legality detection
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, Sequence

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from longcat_flash_prover.config import ModelConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Expert taxonomy
# ---------------------------------------------------------------------------

class ExpertType(Enum):
    """The three native formal expert roles."""

    AUTO_FORMALIZATION = "auto_formalization"
    SKETCHER = "sketcher"
    PROVER = "prover"


# ---------------------------------------------------------------------------
# Verification tool protocol & dataclasses
# ---------------------------------------------------------------------------

class VerificationTool(Protocol):
    """Minimal interface that every verification tool must satisfy.

    Implementations live in ``longcat_flash_prover.verification``; we only
    depend on the structural protocol here so that the expert module has no
    circular imports.
    """

    @property
    def name(self) -> str: ...  # noqa: E704

    def verify(self, code: str) -> ToolFeedback: ...  # noqa: E704


@dataclass(frozen=True)
class ToolFeedback:
    """Structured feedback returned by a verification tool.

    Attributes:
        tool_name: Identifier of the tool that produced this feedback.
        passed: Whether the check passed.
        message: Human-readable description (error trace, warning, etc.).
        metadata: Optional dictionary carrying tool-specific details
            (e.g. line numbers, Lean4 error codes).
    """

    tool_name: str
    passed: bool
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSet:
    """Immutable set of verification tools assigned to an expert.

    Factory class-methods construct the canonical tool sets described in the
    paper.  Callers may also build custom sets for experimentation.

    Attributes:
        expert_type: Which expert this tool set is designed for.
        tools: Ordered sequence of verification tools.
    """

    expert_type: ExpertType
    tools: tuple[VerificationTool, ...] = ()

    # -- factory helpers ----------------------------------------------------

    @classmethod
    def for_auto_formalization(
        cls,
        v_syn: VerificationTool,
        v_con: VerificationTool,
    ) -> ToolSet:
        """T_af = {V_syn, V_con}."""
        return cls(
            expert_type=ExpertType.AUTO_FORMALIZATION,
            tools=(v_syn, v_con),
        )

    @classmethod
    def for_sketcher(
        cls,
        v_syn: VerificationTool,
        v_theo: VerificationTool,
    ) -> ToolSet:
        """T_sk = {V_syn, V_theo}."""
        return cls(
            expert_type=ExpertType.SKETCHER,
            tools=(v_syn, v_theo),
        )

    @classmethod
    def for_prover(
        cls,
        v_syn: VerificationTool,
        v_leg: VerificationTool,
    ) -> ToolSet:
        """T_pf = {V_syn, V_leg}."""
        return cls(
            expert_type=ExpertType.PROVER,
            tools=(v_syn, v_leg),
        )

    # -- convenience --------------------------------------------------------

    def run_all(self, code: str) -> list[ToolFeedback]:
        """Execute every tool in order and collect feedback."""
        return [tool.verify(code) for tool in self.tools]

    def all_passed(self, code: str) -> bool:
        """Return ``True`` only if every tool passes."""
        return all(fb.passed for fb in self.run_all(code))


# ---------------------------------------------------------------------------
# Trajectory (multi-turn record)
# ---------------------------------------------------------------------------

@dataclass
class Trajectory:
    """Complete record of a TIR interaction.

    Attributes:
        prompt: The initial prompt supplied to the expert.
        responses: Model outputs at each round (length == number of rounds).
        tool_feedbacks: Aggregated tool feedback per round.  Each entry is
            the list of :class:`ToolFeedback` objects returned by the tool set
            for that round's response.
        final_output: The accepted output (last response that passed
            verification, or the last response if verification never passed).
        is_verified: Whether *final_output* passed all verification tools.
    """

    prompt: str
    responses: list[str] = field(default_factory=list)
    tool_feedbacks: list[list[ToolFeedback]] = field(default_factory=list)
    final_output: str = ""
    is_verified: bool = False

    @property
    def num_rounds(self) -> int:
        return len(self.responses)


# ---------------------------------------------------------------------------
# Generation helpers
# ---------------------------------------------------------------------------

@dataclass
class GenerationParams:
    """Parameters forwarded to the HuggingFace generation call.

    Sensible defaults are chosen for formal-language generation (lower
    temperature, nucleus sampling).
    """

    max_new_tokens: int = 2048
    temperature: float = 0.6
    top_p: float = 0.95
    do_sample: bool = True
    num_return_sequences: int = 1


# ---------------------------------------------------------------------------
# NativeFormalExpert
# ---------------------------------------------------------------------------

class NativeFormalExpert:
    """Wraps a HuggingFace-compatible causal LM as a native formal expert.

    The same class serves all three expert roles; the *expert_type* attribute
    determines which system prompt prefix is used and which tool set is
    expected during TIR generation.

    Parameters:
        expert_type: Role this expert instance plays.
        model: A ``PreTrainedModel`` (or compatible) causal language model.
        tokenizer: The matching tokenizer.
        generation_params: Optional overrides for generation hyper-parameters.
        device: Torch device.  Defaults to ``"cuda"`` when available.
    """

    # System-prompt prefixes per role (kept short; real deployments may
    # load these from config or prompt templates).
    _SYSTEM_PREFIXES: dict[ExpertType, str] = {
        ExpertType.AUTO_FORMALIZATION: (
            "You are an auto-formalization expert. Given a natural-language "
            "mathematical statement, produce a corresponding formal statement "
            "in Lean4."
        ),
        ExpertType.SKETCHER: (
            "You are a proof-sketching expert. Given a formal Lean4 statement, "
            "produce a lemma-style sketch consisting of auxiliary lemmas and a "
            "proof skeleton."
        ),
        ExpertType.PROVER: (
            "You are a formal theorem prover. Given a Lean4 statement (and "
            "optionally a proof sketch), produce a complete formal proof."
        ),
    }

    def __init__(
        self,
        expert_type: ExpertType,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        generation_params: GenerationParams | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.expert_type = expert_type
        self.model = model
        self.tokenizer = tokenizer
        self.generation_params = generation_params or GenerationParams()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

        # Ensure the tokenizer has a pad token (many causal LMs don't).
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    # -- class-level factory ------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        expert_type: ExpertType,
        model_name_or_path: str,
        *,
        model_config: ModelConfig | None = None,
        generation_params: GenerationParams | None = None,
        device: str | torch.device | None = None,
        torch_dtype: torch.dtype | str = "auto",
        trust_remote_code: bool = False,
        **model_kwargs: Any,
    ) -> NativeFormalExpert:
        """Instantiate an expert by loading a pretrained checkpoint.

        Parameters:
            expert_type: Expert role.
            model_name_or_path: HuggingFace Hub ID or local path.
            model_config: Optional :class:`ModelConfig` (used for logging /
                validation only -- the HF checkpoint carries its own arch
                config).
            generation_params: Generation overrides.
            device: Target device.
            torch_dtype: Data type forwarded to ``from_pretrained``.
            trust_remote_code: Forwarded to HuggingFace loaders.
            **model_kwargs: Extra keyword arguments forwarded to
                ``AutoModelForCausalLM.from_pretrained``.

        Returns:
            A fully initialised :class:`NativeFormalExpert`.
        """
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
            **model_kwargs,
        )

        if model_config is not None:
            logger.info(
                "Expert %s loaded from %s (paper config: %s / %s params)",
                expert_type.value,
                model_name_or_path,
                model_config.active_params,
                model_config.total_params,
            )

        return cls(
            expert_type=expert_type,
            model=model,
            tokenizer=tokenizer,
            generation_params=generation_params,
            device=device,
        )

    # -- prompt construction ------------------------------------------------

    def _build_prompt(self, user_prompt: str, tool_feedback: str = "") -> str:
        """Build the full prompt with system prefix and optional feedback."""
        parts = [self._SYSTEM_PREFIXES[self.expert_type], "", user_prompt]
        if tool_feedback:
            parts.extend(["", "# Verification Feedback", tool_feedback])
        return "\n".join(parts)

    # -- core generation ----------------------------------------------------

    @torch.inference_mode()
    def _generate(self, text: str) -> str:
        """Tokenize, generate, and decode a single completion."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
        ).to(self.device)

        gen_cfg = GenerationConfig(
            max_new_tokens=self.generation_params.max_new_tokens,
            temperature=self.generation_params.temperature,
            top_p=self.generation_params.top_p,
            do_sample=self.generation_params.do_sample,
            num_return_sequences=self.generation_params.num_return_sequences,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        output_ids = self.model.generate(**inputs, generation_config=gen_cfg)

        # Strip the input tokens so we only return newly generated text.
        new_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_ids[0], skip_special_tokens=True)

    # -- public API ---------------------------------------------------------

    def generate_single_turn(self, prompt: str) -> str:
        """Generate a response in a single forward pass (no tool use).

        Parameters:
            prompt: The natural-language or formal-language input.

        Returns:
            The model's decoded output string.
        """
        full_prompt = self._build_prompt(prompt)
        return self._generate(full_prompt)

    def generate_tir(
        self,
        prompt: str,
        tool_set: ToolSet,
        max_rounds: int = 8,
    ) -> Trajectory:
        """Multi-turn Tool-Integrated Reasoning loop.

        At each round the model generates a candidate, the *tool_set* runs
        all verification checks, and -- if any check fails -- the aggregated
        feedback is appended to the prompt for the next round.  The loop
        terminates early when every tool passes or *max_rounds* is exhausted.

        Parameters:
            prompt: Initial user prompt.
            tool_set: Verification tools to apply after each generation.
            max_rounds: Upper bound on interaction rounds.

        Returns:
            A :class:`Trajectory` capturing the full interaction history.
        """
        trajectory = Trajectory(prompt=prompt)
        accumulated_feedback = ""

        for round_idx in range(max_rounds):
            logger.debug(
                "TIR round %d/%d for expert %s",
                round_idx + 1,
                max_rounds,
                self.expert_type.value,
            )

            full_prompt = self._build_prompt(prompt, accumulated_feedback)
            response = self._generate(full_prompt)
            trajectory.responses.append(response)

            # Run verification tools.
            feedbacks = tool_set.run_all(response)
            trajectory.tool_feedbacks.append(feedbacks)

            if all(fb.passed for fb in feedbacks):
                trajectory.final_output = response
                trajectory.is_verified = True
                logger.info(
                    "Expert %s verified at round %d",
                    self.expert_type.value,
                    round_idx + 1,
                )
                return trajectory

            # Build feedback string for the next round.
            feedback_lines: list[str] = []
            for fb in feedbacks:
                status = "PASS" if fb.passed else "FAIL"
                feedback_lines.append(f"[{fb.tool_name} | {status}] {fb.message}")
            accumulated_feedback = "\n".join(feedback_lines)

        # Exhausted all rounds without full verification.
        trajectory.final_output = trajectory.responses[-1]
        trajectory.is_verified = False
        logger.warning(
            "Expert %s did not verify within %d rounds",
            self.expert_type.value,
            max_rounds,
        )
        return trajectory

    # -- batch convenience --------------------------------------------------

    def generate_single_turn_batch(
        self,
        prompts: Sequence[str],
    ) -> list[str]:
        """Generate responses for multiple prompts (sequential).

        For large-scale sampling (e.g. 64 rollouts) callers should use
        vLLM or TGI; this helper is provided for prototyping.
        """
        return [self.generate_single_turn(p) for p in prompts]

    def generate_tir_batch(
        self,
        prompts: Sequence[str],
        tool_set: ToolSet,
        max_rounds: int = 8,
    ) -> list[Trajectory]:
        """Run TIR for multiple prompts (sequential)."""
        return [self.generate_tir(p, tool_set, max_rounds) for p in prompts]

    # -- dunder -------------------------------------------------------------

    def __repr__(self) -> str:
        model_name = getattr(
            getattr(self.model, "config", None), "_name_or_path", "unknown"
        )
        return (
            f"NativeFormalExpert("
            f"type={self.expert_type.value}, "
            f"model={model_name!r}, "
            f"device={self.device})"
        )

"""HisPO -- Hierarchical Importance Sampling Policy Optimization.

This module implements the core RL objective described in the LongCat-Flash-
Prover paper (Section 4 / Equations 8-9).  Every non-trivial computation maps
to a specific equation or design decision from the paper; see inline comments.

Key ideas
---------
1. The importance-sampling ratio r_{i,t}(theta) is *decomposed* into a
   train-inference *discrepancy* factor r^{dis} and a policy *staleness*
   factor r^{stale} (Eq 8).
2. A hierarchical mask H_{i,t} zeros out gradients at two granularities:
   - **Sequence level**: if the geometric-mean discrepancy over the whole
     response exceeds delta_seq, the entire sequence is masked.
   - **Token level**: individual tokens whose discrepancy exceeds delta_tok
     are additionally masked.
3. The clipped surrogate uses a *triplet* clipping scheme with separate
   bounds for positive and negative advantages.
4. The KL-divergence penalty is removed (kl_coeff = 0) because its gradient
   is biased under the decomposed ratio.
5. A *global* maximum generation length (not per-sequence length) is used as
   the denominator for length normalisation to mitigate length bias.

Notation
--------
Throughout the code the following variable names are used consistently:

    log_pi      -- log pi_theta(y_{i,t} | x, y_{i,<t})        (current policy, train engine)
    log_pi_old  -- log pi_{theta_old}(y_{i,t} | x, y_{i,<t})  (old policy, train engine)
    log_mu      -- log mu_{theta_old}(y_{i,t} | x, y_{i,<t})  (old policy, inference engine)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from longcat_flash_prover.config import HisPOConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class RolloutBatch:
    """A batch of rollout data produced by the inference engine.

    All tensors have shape ``(B, T)`` where *B* is the batch dimension
    (num_prompts * group_size) and *T* is the padded sequence length.
    """

    prompt_ids: torch.Tensor          # (B, T_prompt)
    response_ids: torch.Tensor        # (B, T)
    log_mu: torch.Tensor              # (B, T) -- inference-engine log probs
    log_pi_old: torch.Tensor          # (B, T) -- old-policy train-engine log probs
    rewards: torch.Tensor             # (B,)
    seq_mask: torch.Tensor            # (B, T) -- 1 for real tokens, 0 for padding
    seq_lengths: torch.Tensor         # (B,)   -- actual response lengths


@dataclass
class TrainStats:
    """Lightweight container for training statistics."""

    loss: float
    policy_loss: float
    clip_fraction: float
    seq_mask_fraction: float
    tok_mask_fraction: float
    mean_ratio: float
    mean_advantage: float
    approx_kl: float


# ---------------------------------------------------------------------------
# HisPOLoss
# ---------------------------------------------------------------------------


class HisPOLoss(nn.Module):
    """Computes the HisPO surrogate loss (Eq 9 of the paper).

    Parameters
    ----------
    config : HisPOConfig
        Algorithm hyper-parameters.
    """

    def __init__(self, config: HisPOConfig) -> None:
        super().__init__()
        self.config = config

    # -- Eq 8: discrepancy ratio ------------------------------------------

    @staticmethod
    def _log_discrepancy_ratio(
        log_pi_old: torch.Tensor,
        log_mu: torch.Tensor,
    ) -> torch.Tensor:
        """Per-token log discrepancy ratio: log r^{dis}_{i,t}.

        From Eq (8):
            r^{dis}_{i,t} = pi_{theta_old}(y_{i,t}|...) / mu_{theta_old}(y_{i,t}|...)

        We work in log-space for numerical stability:
            log r^{dis}_{i,t} = log_pi_old - log_mu

        Parameters
        ----------
        log_pi_old : Tensor (B, T)
            Log-probs under the *old* policy evaluated on the *train* engine.
        log_mu : Tensor (B, T)
            Log-probs under the *old* policy evaluated on the *inference* engine.

        Returns
        -------
        Tensor (B, T)
            Per-token log discrepancy ratios.
        """
        return log_pi_old - log_mu

    # -- Hierarchical masking (H_{i,t}) -----------------------------------

    def compute_discrepancy_mask(
        self,
        log_pi_old: torch.Tensor,
        log_mu: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the hierarchical discrepancy mask H_{i,t}(theta).

        From Eq (9):
            H_{i,t} = I(|exp(1/|y_i| * sum_j log r^{dis}_{i,j}) - 1| < delta_seq)
                     * I(|r^{dis}_{i,t} - 1| < delta_tok)

        The first indicator operates at the *sequence* level (geometric-mean
        discrepancy), the second at the *token* level.

        Parameters
        ----------
        log_pi_old : Tensor (B, T)
        log_mu : Tensor (B, T)
        seq_mask : Tensor (B, T)
            Binary mask; 1 for real tokens, 0 for padding.

        Returns
        -------
        mask : Tensor (B, T)
            Binary mask where 1 means the token is *kept*.
        stats : dict
            ``seq_mask_fraction`` and ``tok_mask_fraction`` for logging.
        """
        # --- per-token log discrepancy ratio ---
        log_r_dis = self._log_discrepancy_ratio(log_pi_old, log_mu)  # (B, T)

        # --- sequence-level mask (geometric-mean discrepancy) ---
        # Geometric mean of r^{dis} over a sequence of length L_i:
        #   geomean = exp( (1/L_i) * sum_{t} log r^{dis}_{i,t} )
        # Only sum over real (non-padding) tokens.
        seq_lengths = seq_mask.sum(dim=1).clamp(min=1)  # (B,)
        sum_log_r_dis = (log_r_dis * seq_mask).sum(dim=1)  # (B,)
        geomean = torch.exp(sum_log_r_dis / seq_lengths)  # (B,)

        # I(|geomean - 1| < delta_seq)
        seq_keep = (geomean - 1.0).abs().lt(self.config.delta_seq)  # (B,) bool
        seq_mask_indicator = seq_keep.float().unsqueeze(1)  # (B, 1) broadcast over T

        # --- token-level mask ---
        # r^{dis}_{i,t}
        r_dis = torch.exp(log_r_dis)  # (B, T)
        tok_keep = (r_dis - 1.0).abs().lt(self.config.delta_tok)  # (B, T) bool
        tok_mask_indicator = tok_keep.float()  # (B, T)

        # --- combined hierarchical mask ---
        # H_{i,t} = seq_indicator * tok_indicator * seq_mask (padding)
        mask = seq_mask_indicator * tok_mask_indicator * seq_mask  # (B, T)

        # --- statistics ---
        total_tokens = seq_mask.sum().clamp(min=1).item()
        seq_masked = (1.0 - seq_keep.float()).sum().item()
        tok_masked = ((seq_mask - mask) * seq_mask_indicator).sum().item()

        stats = {
            "seq_mask_fraction": seq_masked / max(seq_mask.size(0), 1),
            "tok_mask_fraction": tok_masked / total_tokens,
        }
        return mask, stats

    # -- GRPO-style advantage normalisation --------------------------------

    @staticmethod
    def compute_advantages(
        rewards: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        """Group-Relative Policy Optimisation advantage estimator.

        Within each group of ``group_size`` responses to the same prompt the
        reward is z-score normalised:
            A_i = (r_i - mean(group)) / (std(group) + eps)

        Parameters
        ----------
        rewards : Tensor (B,)
            Scalar reward per response.  B must be divisible by group_size.
        group_size : int
            Number of responses per prompt.

        Returns
        -------
        Tensor (B,)
            Normalised advantages.
        """
        assert rewards.size(0) % group_size == 0, (
            f"Batch size {rewards.size(0)} is not divisible by group_size {group_size}"
        )
        num_groups = rewards.size(0) // group_size
        # (num_groups, group_size)
        grouped = rewards.view(num_groups, group_size)
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, keepdim=True).clamp(min=1e-8)
        advantages = ((grouped - mean) / std).view(-1)
        return advantages

    # -- Triplet clipping --------------------------------------------------

    def _clip_ratio(
        self,
        ratio: torch.Tensor,
        advantages: torch.Tensor,
    ) -> torch.Tensor:
        """Triplet clipping scheme from the paper.

        For *negative* advantages (A < 0) the ratio is clamped to:
            [1 - eps_neg_low,  1 + eps_neg_sub]
        For *positive* advantages (A >= 0) the ratio is clamped to:
            [1 - eps_pos_sub,  1 + eps_pos_sub]

        Note: eps_neg_low != eps_neg_sub -- the paper deliberately allows an
        asymmetric clip range for negative advantages, tightening the lower
        bound to prevent the policy from moving too far away from sequences
        it already assigns low probability.

        Parameters
        ----------
        ratio : Tensor (B, T)
        advantages : Tensor (B, T) or broadcastable

        Returns
        -------
        Tensor (B, T)
            Clipped ratios.
        """
        cfg = self.config
        neg_mask = advantages < 0.0  # (B, T)

        low = torch.where(
            neg_mask,
            torch.tensor(1.0 - cfg.epsilon_neg_low, device=ratio.device, dtype=ratio.dtype),
            torch.tensor(1.0 - cfg.epsilon_pos_sub, device=ratio.device, dtype=ratio.dtype),
        )
        high = torch.where(
            neg_mask,
            torch.tensor(1.0 + cfg.epsilon_neg_sub, device=ratio.device, dtype=ratio.dtype),
            torch.tensor(1.0 + cfg.epsilon_pos_sub, device=ratio.device, dtype=ratio.dtype),
        )
        return torch.clamp(ratio, min=low, max=high)

    # -- Forward (Eq 9) ----------------------------------------------------

    def forward(
        self,
        log_pi: torch.Tensor,
        log_pi_old: torch.Tensor,
        log_mu: torch.Tensor,
        advantages: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, TrainStats]:
        """Compute the HisPO surrogate loss.

        Implements Eq (9):
            J(theta) = E[ 1/(G * max_len) * sum_i sum_t
                            H_{i,t} * min(r_{i,t} * A_{i,t},
                                          clip(r_{i,t}) * A_{i,t}) ]

        We *negate* the objective for gradient **descent**.

        Parameters
        ----------
        log_pi : Tensor (B, T)
            Log-probs under the *current* policy on the train engine.
        log_pi_old : Tensor (B, T)
            Log-probs under the *old* policy on the train engine.
        log_mu : Tensor (B, T)
            Log-probs under the *old* policy on the inference engine.
        advantages : Tensor (B,)
            Per-sequence advantages (will be broadcast to every token).
        seq_mask : Tensor (B, T)
            Padding mask.

        Returns
        -------
        loss : Tensor (scalar)
            Scalar loss to call ``.backward()`` on.
        stats : TrainStats
            Logging statistics.
        """
        B, T = log_pi.shape

        # --- Eq (8): full importance-sampling ratio (in log space) ---
        # log r_{i,t}(theta) = log pi_theta - log mu_{theta_old}
        #                     = (log pi_theta - log pi_{theta_old})   [staleness]
        #                     + (log pi_{theta_old} - log mu)          [discrepancy]
        log_ratio = log_pi - log_mu  # (B, T)
        ratio = torch.exp(log_ratio)  # r_{i,t}(theta)  (B, T)

        # --- Hierarchical mask H_{i,t} ---
        h_mask, mask_stats = self.compute_discrepancy_mask(
            log_pi_old, log_mu, seq_mask
        )  # (B, T)

        # --- Broadcast advantages to token level ---
        # advantages is (B,); expand to (B, T) so every token in a response
        # shares the same advantage signal.
        adv = advantages.unsqueeze(1).expand_as(log_pi)  # (B, T)

        # --- Clipped surrogate (triplet clipping) ---
        clipped_ratio = self._clip_ratio(ratio, adv)  # (B, T)
        surr_unclipped = ratio * adv          # r * A
        surr_clipped = clipped_ratio * adv    # clip(r) * A
        # PPO-style: take the pessimistic (min) objective.
        surrogate = torch.min(surr_unclipped, surr_clipped)  # (B, T)

        # --- Apply hierarchical mask ---
        masked_surrogate = surrogate * h_mask  # (B, T)

        # --- Length normalisation (Eq 9 denominator) ---
        # The paper uses ``G * max(|y_i|)`` as the normalising constant.
        # ``G`` is the group size (number of responses per prompt).
        # ``max(|y_i|)`` is the *global* maximum generation length (a config
        # constant), NOT the per-batch max -- this is critical for avoiding
        # length bias.
        if self.config.use_length_normalization:
            denominator = float(self.config.group_size * self.config.max_gen_length)
        else:
            denominator = h_mask.sum().clamp(min=1.0).item()

        # Positive J is the objective we *maximise*; negate for loss.
        policy_loss = -masked_surrogate.sum() / denominator

        # --- Optional KL penalty (disabled by default, see paper Sec 4) ---
        # The paper argues the KL gradient is biased under ratio decomposition
        # and sets kl_coeff = 0.  We keep the code path for experimentation.
        kl_loss = torch.tensor(0.0, device=log_pi.device)
        if self.config.kl_coeff > 0.0:
            # Approximate KL: E_{pi_old}[log(pi_old / pi)] ~ (r - 1) - log(r)
            # using the staleness ratio only (current vs old policy).
            log_r_stale = log_pi - log_pi_old  # (B, T)
            approx_kl_per_token = (torch.exp(log_r_stale) - 1.0) - log_r_stale
            kl_loss = (
                self.config.kl_coeff
                * (approx_kl_per_token * seq_mask).sum()
                / seq_mask.sum().clamp(min=1.0)
            )

        loss = policy_loss + kl_loss

        # --- Statistics for logging ---
        with torch.no_grad():
            log_r_stale = log_pi - log_pi_old
            approx_kl = (
                ((torch.exp(log_r_stale) - 1.0) - log_r_stale) * seq_mask
            ).sum() / seq_mask.sum().clamp(min=1.0)

            # Fraction of tokens where clipping was active
            clip_active = (
                torch.abs(ratio - clipped_ratio) > 1e-6
            ).float() * h_mask
            clip_fraction = clip_active.sum() / h_mask.sum().clamp(min=1.0)

        stats = TrainStats(
            loss=loss.item(),
            policy_loss=policy_loss.item(),
            clip_fraction=clip_fraction.item(),
            seq_mask_fraction=mask_stats["seq_mask_fraction"],
            tok_mask_fraction=mask_stats["tok_mask_fraction"],
            mean_ratio=((ratio * seq_mask).sum() / seq_mask.sum().clamp(min=1.0)).item(),
            mean_advantage=advantages.mean().item(),
            approx_kl=approx_kl.item(),
        )
        return loss, stats


# ---------------------------------------------------------------------------
# HisPOTrainer
# ---------------------------------------------------------------------------


class HisPOTrainer:
    """Orchestrates the HisPO training loop.

    This trainer implements the outer loop described in Section 4 of the
    paper: for each batch of prompts, generate ``group_size`` rollouts per
    prompt using the inference engine, score them, compute GRPO advantages,
    and run several gradient steps with the HisPO surrogate objective.

    Parameters
    ----------
    policy_model : nn.Module
        The policy network (must expose a ``forward`` that returns per-token
        log-probs).
    ref_model : nn.Module or None
        A frozen copy of the policy used to compute ``log_pi_old`` on the
        train engine.  When *None* the trainer will snapshot the policy
        before each rollout batch.
    inference_engine : object or None
        Wrapper around the inference engine (e.g. vLLM) used for rollout
        generation.  Expected to implement
        ``generate(prompt_ids, ...) -> (response_ids, log_mu)``.
    reward_fn : callable or None
        ``reward_fn(prompt_ids, response_ids) -> rewards``  (Tensor (B,)).
    config : HisPOConfig
        Algorithm hyper-parameters.
    optimizer : torch.optim.Optimizer or None
        If *None*, an AdamW optimiser is created from the config.
    device : str or torch.device
        Target device.
    """

    def __init__(
        self,
        policy_model: nn.Module,
        config: HisPOConfig,
        ref_model: Optional[nn.Module] = None,
        inference_engine: Any = None,
        reward_fn: Any = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.policy = policy_model
        self.ref_model = ref_model
        self.inference_engine = inference_engine
        self.reward_fn = reward_fn
        self.config = config
        self.device = torch.device(device)

        # Loss module
        self.loss_fn = HisPOLoss(config)

        # Optimiser
        if optimizer is not None:
            self.optimizer = optimizer
        else:
            self.optimizer = torch.optim.AdamW(
                self.policy.parameters(),
                lr=config.learning_rate,
                weight_decay=getattr(config, "weight_decay", 0.01),
            )

        # Step counter (for gradient accumulation bookkeeping)
        self._micro_step = 0

    # -- Utility: get log-probs from a model --------------------------------

    @staticmethod
    @torch.no_grad()
    def _get_log_probs(
        model: nn.Module,
        input_ids: torch.Tensor,
        response_ids: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run *model* and extract per-token log-probs for the response.

        Parameters
        ----------
        model : nn.Module
            Language model that returns logits of shape ``(B, T, V)``.
        input_ids : Tensor (B, T_full)
            Full input (prompt + response) token ids.
        response_ids : Tensor (B, T)
            Response-only token ids (used to gather the correct logits).
        seq_mask : Tensor (B, T)
            Padding mask for the response portion.

        Returns
        -------
        Tensor (B, T)
            Per-token log-probs, masked positions set to 0.
        """
        outputs = model(input_ids)
        # outputs may be a dict, tuple, or raw tensor
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, torch.Tensor):
            logits = outputs
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs[0]

        # Slice logits corresponding to the response tokens.  We assume the
        # response occupies the *last* T positions of the sequence.
        T = response_ids.size(1)
        # Shift: logit at position t predicts token at position t+1, so the
        # logit for the first response token is at position -(T+1) ... -2.
        # However, the common convention in causal LMs is that logits[t]
        # predicts the token at position t+1.  We align accordingly.
        response_logits = logits[:, -(T + 1):-1, :]  # (B, T, V)
        log_probs_all = F.log_softmax(response_logits, dim=-1)  # (B, T, V)
        log_probs = log_probs_all.gather(
            dim=-1, index=response_ids.unsqueeze(-1)
        ).squeeze(-1)  # (B, T)
        return log_probs * seq_mask

    def _get_log_probs_with_grad(
        self,
        input_ids: torch.Tensor,
        response_ids: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Like ``_get_log_probs`` but through the *current* policy with
        gradients enabled (needed for the optimisation step)."""
        outputs = self.policy(input_ids)
        if isinstance(outputs, dict):
            logits = outputs["logits"]
        elif isinstance(outputs, torch.Tensor):
            logits = outputs
        elif hasattr(outputs, "logits"):
            logits = outputs.logits
        else:
            logits = outputs[0]
        T = response_ids.size(1)
        response_logits = logits[:, -(T + 1):-1, :]
        log_probs_all = F.log_softmax(response_logits, dim=-1)
        log_probs = log_probs_all.gather(
            dim=-1, index=response_ids.unsqueeze(-1)
        ).squeeze(-1)
        return log_probs * seq_mask

    # -- Rollout generation -------------------------------------------------

    @torch.no_grad()
    def compute_rollouts(
        self,
        prompt_ids: torch.Tensor,
    ) -> RolloutBatch:
        """Generate rollouts and build a ``RolloutBatch``.

        For each prompt, ``group_size`` responses are sampled from the
        *inference engine*.  The old policy's train-engine log-probs are
        computed separately so that we can later decompose the IS ratio.

        Parameters
        ----------
        prompt_ids : Tensor (N, T_prompt)
            Tokenised prompts.

        Returns
        -------
        RolloutBatch
        """
        G = self.config.group_size
        N = prompt_ids.size(0)

        # Repeat each prompt G times -> (N*G, T_prompt)
        expanded_prompts = prompt_ids.repeat_interleave(G, dim=0)

        # --- Inference engine rollouts ---
        assert self.inference_engine is not None, (
            "An inference engine must be provided for rollout generation."
        )
        response_ids, log_mu = self.inference_engine.generate(
            expanded_prompts,
            max_new_tokens=self.config.max_gen_length,
        )
        # response_ids: (N*G, T_resp),  log_mu: (N*G, T_resp)

        T_resp = response_ids.size(1)
        seq_mask = (response_ids != 0).float()  # simple padding mask
        seq_lengths = seq_mask.sum(dim=1)

        # --- Old-policy log-probs on the train engine ---
        ref = self.ref_model if self.ref_model is not None else self.policy
        full_ids = torch.cat([expanded_prompts, response_ids], dim=1)
        log_pi_old = self._get_log_probs(ref, full_ids, response_ids, seq_mask)

        # --- Rewards ---
        assert self.reward_fn is not None, (
            "A reward function must be provided for rollout scoring."
        )
        rewards = self.reward_fn(expanded_prompts, response_ids)  # (N*G,)

        return RolloutBatch(
            prompt_ids=expanded_prompts,
            response_ids=response_ids,
            log_mu=log_mu,
            log_pi_old=log_pi_old,
            rewards=rewards,
            seq_mask=seq_mask,
            seq_lengths=seq_lengths,
        )

    # -- Single training step -----------------------------------------------

    def train_step(
        self,
        batch: RolloutBatch,
    ) -> Tuple[torch.Tensor, TrainStats]:
        """Execute one gradient-update micro-step on *batch*.

        Parameters
        ----------
        batch : RolloutBatch
            Pre-computed rollout data (from ``compute_rollouts``).

        Returns
        -------
        loss : Tensor (scalar)
        stats : TrainStats
        """
        self.policy.train()

        # --- GRPO advantages ---
        advantages = self.loss_fn.compute_advantages(
            batch.rewards, self.config.group_size
        )  # (B,)

        # --- Current policy log-probs (with gradient) ---
        full_ids = torch.cat([batch.prompt_ids, batch.response_ids], dim=1)
        log_pi = self._get_log_probs_with_grad(
            full_ids, batch.response_ids, batch.seq_mask
        )

        # --- HisPO loss (Eq 9) ---
        loss, stats = self.loss_fn(
            log_pi=log_pi,
            log_pi_old=batch.log_pi_old,
            log_mu=batch.log_mu,
            advantages=advantages,
            seq_mask=batch.seq_mask,
        )

        # --- Gradient accumulation ---
        scaled_loss = loss / self.config.gradient_accumulation_steps
        scaled_loss.backward()

        self._micro_step += 1
        if self._micro_step % self.config.gradient_accumulation_steps == 0:
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.policy.parameters(), self.config.max_grad_norm
                )
            self.optimizer.step()
            self.optimizer.zero_grad()

        return loss, stats

    # -- Full training loop -------------------------------------------------

    def train(
        self,
        dataset: Any,
        num_steps: int,
    ) -> Dict[str, List[float]]:
        """Run the full HisPO training loop.

        Parameters
        ----------
        dataset : iterable
            An iterable (or ``torch.utils.data.DataLoader``) that yields
            batches of prompt token-id tensors with shape ``(N, T_prompt)``.
        num_steps : int
            Total number of *outer* steps (each outer step = one rollout
            batch followed by ``gradient_accumulation_steps`` micro-steps).

        Returns
        -------
        dict
            Mapping of metric name -> list of per-step values.
        """
        metrics: Dict[str, List[float]] = {
            "loss": [],
            "policy_loss": [],
            "clip_fraction": [],
            "seq_mask_fraction": [],
            "tok_mask_fraction": [],
            "mean_ratio": [],
            "mean_advantage": [],
            "approx_kl": [],
        }

        self.optimizer.zero_grad()
        self._micro_step = 0

        # Validate dataset is non-empty
        try:
            data_iter = iter(dataset)
            first_batch = next(data_iter)
        except (StopIteration, TypeError):
            logger.error("Empty or invalid dataset provided to HisPOTrainer.train()")
            return metrics
        # Reconstruct iterator with first batch re-included
        import itertools
        data_iter = itertools.chain([first_batch], data_iter)

        for step in range(num_steps):
            # --- 1. Sample prompts ---
            try:
                prompt_ids = next(data_iter)
            except StopIteration:
                data_iter = iter(dataset)
                prompt_ids = next(data_iter)

            if not isinstance(prompt_ids, torch.Tensor):
                prompt_ids = prompt_ids[0]  # DataLoader may yield tuples
            prompt_ids = prompt_ids.to(self.device)

            # --- 2. Generate rollouts & score ---
            batch = self.compute_rollouts(prompt_ids)

            # --- 3. Snapshot the current policy as the new reference ---
            # In on-policy mode the reference model is updated every outer step.
            if self.ref_model is not None:
                self.ref_model.load_state_dict(self.policy.state_dict())

            # --- 4. Multiple gradient micro-steps on the same batch ---
            for _ in range(self.config.gradient_accumulation_steps):
                loss, stats = self.train_step(batch)

            # --- 5. Record metrics ---
            metrics["loss"].append(stats.loss)
            metrics["policy_loss"].append(stats.policy_loss)
            metrics["clip_fraction"].append(stats.clip_fraction)
            metrics["seq_mask_fraction"].append(stats.seq_mask_fraction)
            metrics["tok_mask_fraction"].append(stats.tok_mask_fraction)
            metrics["mean_ratio"].append(stats.mean_ratio)
            metrics["mean_advantage"].append(stats.mean_advantage)
            metrics["approx_kl"].append(stats.approx_kl)

            if step % 10 == 0:
                logger.info(
                    "step %d/%d | loss %.4f | kl %.4f | clip %.2f%% | "
                    "seq_mask %.1f%% | tok_mask %.1f%%",
                    step,
                    num_steps,
                    stats.loss,
                    stats.approx_kl,
                    stats.clip_fraction * 100,
                    stats.seq_mask_fraction * 100,
                    stats.tok_mask_fraction * 100,
                )

        return metrics

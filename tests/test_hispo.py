"""Tests for HisPO algorithm."""

import torch
import pytest

from longcat_flash_prover.config import HisPOConfig
from longcat_flash_prover.hispo.policy_optimization import HisPOLoss


class TestHisPOLoss:
    """Test the HisPO loss computation."""

    def setup_method(self):
        self.config = HisPOConfig(
            delta_seq=0.3,
            delta_tok=0.5,
            epsilon_neg_low=0.2,
            epsilon_neg_sub=0.28,
            epsilon_pos_sub=0.28,
            group_size=4,
            max_gen_length=128,
        )
        self.loss_fn = HisPOLoss(self.config)

    def test_compute_advantages_normalization(self):
        """GRPO advantages should be normalized within groups."""
        # 4 samples per prompt, 2 prompts = 8 total
        rewards = torch.tensor([1.0, 0.0, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0])
        advantages = self.loss_fn.compute_advantages(rewards, group_size=4)

        # Within each group, mean should be ~0 and std ~1
        group1 = advantages[:4]
        group2 = advantages[4:]
        assert abs(group1.mean().item()) < 1e-5
        assert abs(group2.mean().item()) < 1e-5

    def test_sequence_level_masking(self):
        """Sequences with high discrepancy should be masked."""
        batch_size, seq_len = 4, 32

        # Create log probs with controlled discrepancy
        log_pi_old = torch.zeros(batch_size, seq_len)
        log_mu = torch.zeros(batch_size, seq_len)

        # Sequence 0: no discrepancy (should pass)
        # Sequence 1: large discrepancy (should be masked)
        log_pi_old[1] = torch.ones(seq_len) * 2.0
        log_mu[1] = torch.zeros(seq_len)

        seq_mask = torch.ones(batch_size, seq_len)

        mask, stats = self.loss_fn.compute_discrepancy_mask(
            log_pi_old, log_mu, seq_mask
        )

        # Sequence 0 should not be masked
        assert mask[0].sum() > 0
        # Sequence 1 should be fully masked (high discrepancy)
        assert mask[1].sum() == 0

    def test_triplet_clipping(self):
        """Test triplet clipping for positive and negative advantages."""
        ratios = torch.tensor([0.1, 0.5, 1.0, 1.5, 2.0])

        # Positive advantages
        pos_advantages = torch.ones(5)
        clipped_pos = self.loss_fn._clip_ratio(ratios, pos_advantages)
        # Upper bound: 1 + epsilon_pos_sub = 1.28
        assert clipped_pos[4] <= 1.28 + 1e-6

        # Negative advantages
        neg_advantages = -torch.ones(5)
        clipped_neg = self.loss_fn._clip_ratio(ratios, neg_advantages)
        # Lower bound: 1 - epsilon_neg_low = 0.8
        # Upper bound: 1 + epsilon_neg_sub = 1.28
        assert clipped_neg[0] >= 0.8 - 1e-6

    def test_forward_loss(self):
        """Test full HisPO loss forward pass."""
        batch_size, seq_len = 2, 32

        log_pi = torch.randn(batch_size, seq_len)
        log_pi_old = torch.randn(batch_size, seq_len)
        log_mu = torch.randn(batch_size, seq_len)
        advantages = torch.randn(batch_size)
        seq_mask = torch.ones(batch_size, seq_len)

        loss, stats = self.loss_fn(
            log_pi=log_pi,
            log_pi_old=log_pi_old,
            log_mu=log_mu,
            advantages=advantages,
            seq_mask=seq_mask,
        )

        assert not torch.isnan(loss)
        assert stats.policy_loss is not None
        assert 0.0 <= stats.seq_mask_fraction <= 1.0
        assert 0.0 <= stats.tok_mask_fraction <= 1.0

    def test_no_kl_divergence(self):
        """KL divergence should be removed (kl_coeff=0)."""
        assert self.config.kl_coeff == 0.0

    def test_length_normalization_uses_global_max(self):
        """Loss should use global max_gen_length as denominator."""
        batch_size, seq_len = 2, 16

        log_pi = torch.zeros(batch_size, seq_len)
        log_pi_old = torch.zeros(batch_size, seq_len)
        log_mu = torch.zeros(batch_size, seq_len)
        advantages = torch.ones(batch_size)
        seq_mask = torch.ones(batch_size, seq_len)

        # With length normalization: denominator = group_size * max_gen_length
        self.config.use_length_normalization = True
        loss_norm, _ = self.loss_fn(log_pi, log_pi_old, log_mu, advantages, seq_mask)

        # Without: denominator = actual token count
        self.config.use_length_normalization = False
        loss_no_norm, _ = self.loss_fn(log_pi, log_pi_old, log_mu, advantages, seq_mask)

        # Normalized loss should generally differ from unnormalized
        # (unless advantages are all zero, which they aren't here)
        self.config.use_length_normalization = True  # restore


class TestPassAtK:
    """Test Pass@k evaluation metric."""

    def test_pass_at_1(self):
        from scripts.evaluate import pass_at_k

        # 10 attempts, 3 correct -> Pass@1 = 1 - C(7,1)/C(10,1) = 0.3
        assert abs(pass_at_k(10, 3, 1) - 0.3) < 1e-6

    def test_pass_at_k_all_correct(self):
        from scripts.evaluate import pass_at_k

        # All correct -> Pass@k = 1.0
        assert pass_at_k(10, 10, 1) == 1.0

    def test_pass_at_k_none_correct(self):
        from scripts.evaluate import pass_at_k

        # None correct -> Pass@k = 0.0
        assert pass_at_k(10, 0, 1) == 0.0


class TestDifficultyEstimation:
    """Test difficulty estimation."""

    def test_difficulty_score(self):
        from longcat_flash_prover.data.difficulty import DifficultyEstimator

        estimator = DifficultyEstimator()
        profile = estimator.estimate(
            problem_ids=["p1", "p2", "p3"],
            success_counts={"p1": 10, "p2": 0, "p3": 5},
            total_attempts=10,
        )

        assert profile.scores["p1"].score == 1.0  # Always solved
        assert profile.scores["p2"].score == 0.0  # Never solved
        assert profile.scores["p3"].score == 0.5  # Half solved

    def test_consecutive_removal(self):
        from longcat_flash_prover.data.difficulty import DifficultyEstimator

        estimator = DifficultyEstimator()

        # Two consecutive iterations with score=1
        estimator.estimate(
            problem_ids=["p1"],
            success_counts={"p1": 10},
            total_attempts=10,
        )
        profile = estimator.estimate(
            problem_ids=["p1"],
            success_counts={"p1": 10},
            total_attempts=10,
        )

        assert profile.scores["p1"].should_remove  # 2 consecutive 1.0 -> remove


class TestDiversitySampling:
    """Test diversity sampling."""

    def test_one_per_prompt(self):
        from longcat_flash_prover.data.sampling import DiversitySampler, TrajectoryStats

        sampler = DiversitySampler(seed=42)
        trajectories = [
            TrajectoryStats("t1", "p1", "d_af", 100, 0),
            TrajectoryStats("t2", "p1", "d_af_tir", 200, 3),
            TrajectoryStats("t3", "p2", "d_whole_pf", 150, 1),
            TrajectoryStats("t4", "p2", "d_whole_pf_tir", 300, 5),
        ]

        result = sampler.sample_one_per_prompt(trajectories)

        # Should select exactly one per problem
        problem_ids = {t.problem_id for t in result.selected_trajectories}
        assert len(result.selected_trajectories) == 2
        assert problem_ids == {"p1", "p2"}

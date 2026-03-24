"""Tests for verification layer (legality detection, syntax check)."""

import pytest


class TestLegalityDetection:
    """Test AST-based legality detection for reward hacking prevention."""

    def test_detect_illegal_imports(self):
        from longcat_flash_prover.verification.legality import LegalityChecker

        checker = LegalityChecker()

        # Code with illegal imports
        code_with_imports = """
import Mathlib.Tactic
open Classical

theorem my_theorem : 1 + 1 = 2 := by
  norm_num
"""
        violations = checker.detect_illegal_imports(code_with_imports)
        assert len(violations) > 0
        assert any("import" in v.lower() or "open" in v.lower() for v in violations)

    def test_detect_illegal_declarations(self):
        from longcat_flash_prover.verification.legality import LegalityChecker

        checker = LegalityChecker()

        # Code with injected axiom (reward hacking)
        code_with_axiom = """
axiom my_axiom : ∀ (P : Prop), P

theorem my_theorem : 1 + 1 = 2 := by
  exact my_axiom _
"""
        violations = checker.detect_illegal_declarations(code_with_axiom)
        assert len(violations) > 0
        assert any("axiom" in v.lower() for v in violations)

    def test_clean_code_passes(self):
        from longcat_flash_prover.verification.legality import LegalityChecker

        checker = LegalityChecker()

        clean_code = """
theorem my_theorem : 1 + 1 = 2 := by
  norm_num
"""
        result = checker.check_theorem_consistency(
            original_statement="theorem my_theorem : 1 + 1 = 2",
            proof_code=clean_code,
        )
        assert result.is_legal

    def test_tampered_theorem_detected(self):
        from longcat_flash_prover.verification.legality import LegalityChecker

        checker = LegalityChecker()

        # Theorem statement was changed (reward hacking)
        tampered_code = """
theorem my_theorem : True := by
  trivial
"""
        result = checker.check_theorem_consistency(
            original_statement="theorem my_theorem : 1 + 1 = 2",
            proof_code=tampered_code,
        )
        assert not result.is_legal
        assert len(result.violations) > 0


class TestLean4Lexer:
    """Test the Lean4 lexer."""

    def test_tokenize_basic(self):
        from longcat_flash_prover.verification.legality import Lean4Lexer

        lexer = Lean4Lexer()
        code = "theorem foo : Nat := by sorry"
        tokens = lexer.tokenize(code)

        assert len(tokens) > 0
        # Should contain keyword tokens
        token_values = [t.value for t in tokens]
        assert "theorem" in token_values
        assert "sorry" in token_values

    def test_tokenize_with_comments(self):
        from longcat_flash_prover.verification.legality import Lean4Lexer

        lexer = Lean4Lexer()
        code = """
-- This is a comment
theorem foo : Nat := by
  sorry
"""
        tokens = lexer.tokenize(code)
        # Comments should be excluded or handled
        token_values = [t.value for t in tokens]
        assert "theorem" in token_values


class TestSynthesisDataset:
    """Test trajectory synthesis and curation."""

    def test_decontamination(self):
        from longcat_flash_prover.data.synthesis import (
            SynthesizedTrajectory,
            TrajectorySynthesizer,
            TrajectoryType,
        )

        # Create synthesizer with test set
        test_statements = ["theorem test1 : 1 + 1 = 2"]
        synthesizer = TrajectorySynthesizer(test_statements=test_statements)

        trajectories = [
            SynthesizedTrajectory(
                trajectory_id="t1",
                problem_id="p1",
                trajectory_type=TrajectoryType.AF_SINGLE,
                informal_statement="prove 1+1=2",
                formal_statement="theorem test1 : 1 + 1 = 2",
                is_verified=True,
            ),
            SynthesizedTrajectory(
                trajectory_id="t2",
                problem_id="p2",
                trajectory_type=TrajectoryType.AF_SINGLE,
                informal_statement="prove 2+2=4",
                formal_statement="theorem test2 : 2 + 2 = 4",
                is_verified=True,
            ),
        ]

        curated = synthesizer.curate(trajectories)
        # t1 should be contaminated (matches test set), only t2 remains
        assert curated.size == 1
        assert curated.trajectories[0].trajectory_id == "t2"

    def test_deduplication(self):
        from longcat_flash_prover.data.synthesis import (
            SynthesizedTrajectory,
            TrajectorySynthesizer,
            TrajectoryType,
        )

        synthesizer = TrajectorySynthesizer()

        trajectories = [
            SynthesizedTrajectory(
                trajectory_id="t1",
                problem_id="p1",
                trajectory_type=TrajectoryType.AF_SINGLE,
                informal_statement="prove 1+1=2",
                formal_statement="theorem foo : 1 + 1 = 2",
                is_verified=True,
            ),
            SynthesizedTrajectory(
                trajectory_id="t2",
                problem_id="p1",
                trajectory_type=TrajectoryType.AF_TIR,
                informal_statement="prove 1+1=2",
                formal_statement="theorem foo : 1 + 1 = 2",  # Same statement
                is_verified=True,
            ),
        ]

        curated = synthesizer.curate(trajectories)
        assert curated.size == 1  # Duplicate removed

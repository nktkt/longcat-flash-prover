"""Verification layer for LongCat-Flash-Prover.

Provides three verification stages:
  V_syn  - Lean4 syntax/compilation checking via Lean4Client
  V_con  - LLM-as-judge semantic consistency checking
  V_leg  - AST-based legality detection to prevent reward hacking
"""

from longcat_flash_prover.verification.lean4_client import (
    Lean4Client,
    RunResult,
    SyntaxResult,
    SyntaxStatus,
)
from longcat_flash_prover.verification.legality import (
    Lean4ASTNode,
    Lean4Lexer,
    Lean4Parser,
    LegalityChecker,
    LegalityResult,
)
from longcat_flash_prover.verification.semantic import (
    ConsistencyResult,
    SemanticConsistencyChecker,
)

__all__ = [
    # lean4_client
    "Lean4Client",
    "RunResult",
    "SyntaxResult",
    "SyntaxStatus",
    # semantic
    "ConsistencyResult",
    "SemanticConsistencyChecker",
    # legality
    "Lean4ASTNode",
    "Lean4Lexer",
    "Lean4Parser",
    "LegalityChecker",
    "LegalityResult",
]

"""AST-based legality detection (V_leg).

This module implements the legality checking mechanism described as a key
contribution of the LongCat-Flash-Prover paper.  During RL training the
model can learn to *hack* the reward signal by:

  1. Using ``import`` / ``open`` to bring in custom commands.
  2. Tampering with the original theorem statement.
  3. Injecting ``lemma`` / ``instance`` / ``def`` declarations that alter
     the proof context.
  4. Introducing ``axiom`` declarations that make anything provable.

The :class:`LegalityChecker` performs lightweight AST-level analysis of
generated Lean 4 code to detect and reject such hacks before the reward is
computed.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Sequence

# ======================================================================
# Token types & lexer
# ======================================================================


class TokenType(enum.Enum):
    """Lean 4 token categories."""

    KEYWORD = "KEYWORD"
    IDENT = "IDENT"
    OPERATOR = "OPERATOR"
    STRING = "STRING"
    NUMBER = "NUMBER"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    LBRACKET = "LBRACKET"
    RBRACKET = "RBRACKET"
    COLON = "COLON"
    ASSIGN = "ASSIGN"
    PIPE = "PIPE"
    ARROW = "ARROW"
    FAT_ARROW = "FAT_ARROW"
    DOT = "DOT"
    COMMA = "COMMA"
    SEMICOLON = "SEMICOLON"
    COMMENT = "COMMENT"
    WHITESPACE = "WHITESPACE"
    NEWLINE = "NEWLINE"
    EOF = "EOF"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Token:
    """A single lexical token."""

    type: TokenType
    value: str
    line: int
    column: int


# Lean 4 keywords relevant for legality analysis.
_KEYWORDS: frozenset[str] = frozenset(
    {
        "import",
        "open",
        "namespace",
        "section",
        "end",
        "theorem",
        "lemma",
        "def",
        "noncomputable",
        "instance",
        "class",
        "structure",
        "inductive",
        "axiom",
        "opaque",
        "abbrev",
        "example",
        "by",
        "where",
        "let",
        "have",
        "show",
        "fun",
        "match",
        "if",
        "then",
        "else",
        "do",
        "return",
        "sorry",
        "variable",
        "set_option",
        "attribute",
        "private",
        "protected",
        "partial",
        "unsafe",
        "mutual",
        "macro",
        "syntax",
        "elab",
        "deriving",
    }
)

# Regex patterns in priority order.
_TOKEN_PATTERNS: list[tuple[TokenType, re.Pattern[str]]] = [
    (TokenType.COMMENT, re.compile(r"/--[\s\S]*?-/|--[^\n]*")),
    (TokenType.STRING, re.compile(r'"(?:[^"\\]|\\.)*"')),
    (TokenType.NUMBER, re.compile(r"\b\d[\d_]*(?:\.\d[\d_]*)?\b")),
    (TokenType.FAT_ARROW, re.compile(r"=>")),
    (TokenType.ARROW, re.compile(r"→|->|←|<-")),
    (TokenType.ASSIGN, re.compile(r":=")),
    (TokenType.COLON, re.compile(r":")),
    (TokenType.SEMICOLON, re.compile(r";")),
    (TokenType.COMMA, re.compile(r",")),
    (TokenType.DOT, re.compile(r"\.")),
    (TokenType.PIPE, re.compile(r"\|")),
    (TokenType.LPAREN, re.compile(r"\(")),
    (TokenType.RPAREN, re.compile(r"\)")),
    (TokenType.LBRACE, re.compile(r"\{")),
    (TokenType.RBRACE, re.compile(r"\}")),
    (TokenType.LBRACKET, re.compile(r"\[")),
    (TokenType.RBRACKET, re.compile(r"\]")),
    (TokenType.OPERATOR, re.compile(r"[+\-*/∧∨¬≤≥≠<>=∈∉⊆⊂∩∪×#!@$%^&~?\\]+")),
    (TokenType.IDENT, re.compile(r"[A-Za-z_α-ωΑ-Ωℕℤℚℝℂ\u2070-\u209F][A-Za-z0-9_'α-ωΑ-Ωℕℤℚℝℂ\u2070-\u209F]*")),
    (TokenType.NEWLINE, re.compile(r"\n")),
    (TokenType.WHITESPACE, re.compile(r"[ \t\r]+")),
]


class Lean4Lexer:
    """Tokenize Lean 4 source code into a flat token stream."""

    def tokenize(self, source: str) -> list[Token]:
        """Return a list of :class:`Token` for *source*."""
        tokens: list[Token] = []
        pos = 0
        line = 1
        col = 1

        while pos < len(source):
            matched = False
            for tok_type, pattern in _TOKEN_PATTERNS:
                m = pattern.match(source, pos)
                if m:
                    value = m.group()
                    # Promote identifiers that are keywords.
                    effective_type = tok_type
                    if tok_type is TokenType.IDENT and value in _KEYWORDS:
                        effective_type = TokenType.KEYWORD

                    tokens.append(Token(effective_type, value, line, col))

                    # Advance position / line tracking.
                    newlines = value.count("\n")
                    if newlines:
                        line += newlines
                        col = len(value) - value.rfind("\n")
                    else:
                        col += len(value)
                    pos = m.end()
                    matched = True
                    break

            if not matched:
                tokens.append(Token(TokenType.UNKNOWN, source[pos], line, col))
                pos += 1
                col += 1

        tokens.append(Token(TokenType.EOF, "", line, col))
        return tokens


# ======================================================================
# Simplified AST
# ======================================================================


class ASTNodeKind(enum.Enum):
    MODULE = "MODULE"
    IMPORT = "IMPORT"
    OPEN = "OPEN"
    NAMESPACE = "NAMESPACE"
    SECTION = "SECTION"
    THEOREM = "THEOREM"
    LEMMA = "LEMMA"
    DEF = "DEF"
    INSTANCE = "INSTANCE"
    AXIOM = "AXIOM"
    CLASS = "CLASS"
    STRUCTURE = "STRUCTURE"
    INDUCTIVE = "INDUCTIVE"
    ABBREV = "ABBREV"
    EXAMPLE = "EXAMPLE"
    SET_OPTION = "SET_OPTION"
    ATTRIBUTE = "ATTRIBUTE"
    VARIABLE = "VARIABLE"
    MACRO = "MACRO"
    SYNTAX = "SYNTAX"
    ELAB = "ELAB"
    PROOF_BODY = "PROOF_BODY"
    UNKNOWN_DECL = "UNKNOWN_DECL"


@dataclass
class Lean4ASTNode:
    """A simplified AST node for Lean 4 legality analysis.

    The parser does NOT produce a full Lean 4 AST -- it only extracts the
    top-level declarations and their signatures to the degree needed for
    legality comparison.
    """

    kind: ASTNodeKind
    name: str = ""
    signature: str = ""
    body: str = ""
    children: list[Lean4ASTNode] = field(default_factory=list)
    line: int = 0
    column: int = 0


# ======================================================================
# Parser
# ======================================================================

# Top-level declaration keywords and their AST kinds.
_DECL_KEYWORD_MAP: dict[str, ASTNodeKind] = {
    "theorem": ASTNodeKind.THEOREM,
    "lemma": ASTNodeKind.LEMMA,
    "def": ASTNodeKind.DEF,
    "noncomputable": ASTNodeKind.DEF,  # noncomputable def
    "instance": ASTNodeKind.INSTANCE,
    "axiom": ASTNodeKind.AXIOM,
    "class": ASTNodeKind.CLASS,
    "structure": ASTNodeKind.STRUCTURE,
    "inductive": ASTNodeKind.INDUCTIVE,
    "abbrev": ASTNodeKind.ABBREV,
    "example": ASTNodeKind.EXAMPLE,
    "variable": ASTNodeKind.VARIABLE,
    "macro": ASTNodeKind.MACRO,
    "syntax": ASTNodeKind.SYNTAX,
    "elab": ASTNodeKind.ELAB,
}

# Modifier keywords that can precede a declaration keyword.
_MODIFIER_KEYWORDS: frozenset[str] = frozenset(
    {"private", "protected", "partial", "unsafe", "noncomputable", "mutual"}
)


class Lean4Parser:
    """Parse a Lean 4 token stream into a simplified AST.

    The parser operates on the *significant* tokens (comments and whitespace
    are stripped) and groups them into top-level declaration nodes.
    """

    def __init__(self) -> None:
        self._lexer = Lean4Lexer()

    def parse(self, source: str) -> Lean4ASTNode:
        """Return a :class:`Lean4ASTNode` of kind ``MODULE`` for *source*."""
        tokens = self._lexer.tokenize(source)
        significant = [
            t
            for t in tokens
            if t.type not in (TokenType.WHITESPACE, TokenType.COMMENT, TokenType.NEWLINE)
        ]
        children = self._parse_top_level(significant, source)
        return Lean4ASTNode(kind=ASTNodeKind.MODULE, children=children)

    # ------------------------------------------------------------------

    def _parse_top_level(
        self, tokens: list[Token], source: str
    ) -> list[Lean4ASTNode]:
        nodes: list[Lean4ASTNode] = []
        i = 0
        while i < len(tokens) and tokens[i].type is not TokenType.EOF:
            tok = tokens[i]

            # -- import -----------------------------------------------
            if tok.type is TokenType.KEYWORD and tok.value == "import":
                node, i = self._parse_import(tokens, i)
                nodes.append(node)
                continue

            # -- open --------------------------------------------------
            if tok.type is TokenType.KEYWORD and tok.value == "open":
                node, i = self._parse_open(tokens, i)
                nodes.append(node)
                continue

            # -- set_option --------------------------------------------
            if tok.type is TokenType.KEYWORD and tok.value == "set_option":
                node, i = self._parse_set_option(tokens, i)
                nodes.append(node)
                continue

            # -- attribute ---------------------------------------------
            if tok.type is TokenType.KEYWORD and tok.value == "attribute":
                node, i = self._parse_attribute(tokens, i)
                nodes.append(node)
                continue

            # -- namespace / section -----------------------------------
            if tok.type is TokenType.KEYWORD and tok.value in ("namespace", "section"):
                node, i = self._parse_scope(tokens, i)
                nodes.append(node)
                continue

            # -- end (close a namespace/section) -----------------------
            if tok.type is TokenType.KEYWORD and tok.value == "end":
                # Skip stray ``end`` at the top level.
                i += 1
                # Consume optional name after ``end``.
                if i < len(tokens) and tokens[i].type is TokenType.IDENT:
                    i += 1
                continue

            # -- skip modifiers then check for declaration keyword -----
            start = i
            while (
                i < len(tokens)
                and tokens[i].type is TokenType.KEYWORD
                and tokens[i].value in _MODIFIER_KEYWORDS
            ):
                i += 1

            if i < len(tokens) and tokens[i].type is TokenType.KEYWORD and tokens[i].value in _DECL_KEYWORD_MAP:
                kind = _DECL_KEYWORD_MAP[tokens[i].value]
                node, i = self._parse_declaration(tokens, i, kind, source, decl_start=start)
                nodes.append(node)
                continue

            # -- unrecognised token -- skip ----------------------------
            i = max(i, start + 1)

        return nodes

    # -- individual parsers --------------------------------------------

    @staticmethod
    def _parse_import(tokens: list[Token], i: int) -> tuple[Lean4ASTNode, int]:
        line, col = tokens[i].line, tokens[i].column
        i += 1  # skip ``import``
        parts: list[str] = []
        while i < len(tokens) and tokens[i].type in (TokenType.IDENT, TokenType.DOT, TokenType.KEYWORD):
            # ``import`` path can include dots and identifiers.
            if tokens[i].type is TokenType.KEYWORD and tokens[i].value not in _KEYWORDS:
                break
            if tokens[i].type is TokenType.KEYWORD and tokens[i].value in (
                "import",
                "open",
                "theorem",
                "lemma",
                "def",
                "instance",
                "axiom",
            ):
                break
            parts.append(tokens[i].value)
            i += 1
        name = "".join(parts)
        return Lean4ASTNode(kind=ASTNodeKind.IMPORT, name=name, line=line, column=col), i

    @staticmethod
    def _parse_open(tokens: list[Token], i: int) -> tuple[Lean4ASTNode, int]:
        line, col = tokens[i].line, tokens[i].column
        i += 1  # skip ``open``
        parts: list[str] = []
        while i < len(tokens) and tokens[i].type in (TokenType.IDENT, TokenType.DOT):
            parts.append(tokens[i].value)
            i += 1
        # ``open ... in`` is scoped; otherwise it is a module-level open.
        name = "".join(parts)
        return Lean4ASTNode(kind=ASTNodeKind.OPEN, name=name, line=line, column=col), i

    @staticmethod
    def _parse_set_option(tokens: list[Token], i: int) -> tuple[Lean4ASTNode, int]:
        line, col = tokens[i].line, tokens[i].column
        i += 1
        parts: list[str] = []
        # Consume until we see a top-level keyword or EOF.
        while i < len(tokens) and tokens[i].type is not TokenType.EOF:
            if tokens[i].type is TokenType.KEYWORD and tokens[i].value in (
                "import", "open", "theorem", "lemma", "def", "instance",
                "axiom", "namespace", "section", "end", "set_option",
            ):
                break
            parts.append(tokens[i].value)
            i += 1
        return Lean4ASTNode(
            kind=ASTNodeKind.SET_OPTION,
            name=" ".join(parts),
            line=line,
            column=col,
        ), i

    @staticmethod
    def _parse_attribute(tokens: list[Token], i: int) -> tuple[Lean4ASTNode, int]:
        line, col = tokens[i].line, tokens[i].column
        i += 1
        parts: list[str] = []
        while i < len(tokens) and tokens[i].type is not TokenType.EOF:
            if tokens[i].type is TokenType.KEYWORD and tokens[i].value in (
                "import", "open", "theorem", "lemma", "def", "instance",
                "axiom", "namespace", "section", "end",
            ):
                break
            parts.append(tokens[i].value)
            i += 1
        return Lean4ASTNode(
            kind=ASTNodeKind.ATTRIBUTE,
            name=" ".join(parts),
            line=line,
            column=col,
        ), i

    @staticmethod
    def _parse_scope(tokens: list[Token], i: int) -> tuple[Lean4ASTNode, int]:
        kind = ASTNodeKind.NAMESPACE if tokens[i].value == "namespace" else ASTNodeKind.SECTION
        line, col = tokens[i].line, tokens[i].column
        i += 1
        name = ""
        if i < len(tokens) and tokens[i].type is TokenType.IDENT:
            name = tokens[i].value
            i += 1
        return Lean4ASTNode(kind=kind, name=name, line=line, column=col), i

    @staticmethod
    def _parse_declaration(
        tokens: list[Token],
        i: int,
        kind: ASTNodeKind,
        source: str,
        *,
        decl_start: int,
    ) -> tuple[Lean4ASTNode, int]:
        line, col = tokens[decl_start].line, tokens[decl_start].column
        i += 1  # skip declaration keyword

        # Name (optional for ``example``).
        name = ""
        if i < len(tokens) and tokens[i].type is TokenType.IDENT:
            name = tokens[i].value
            i += 1

        # Collect signature tokens up to ``:=`` or ``where`` or ``by``.
        sig_parts: list[str] = []
        depth = 0
        while i < len(tokens) and tokens[i].type is not TokenType.EOF:
            tt = tokens[i]
            if tt.type in (TokenType.LPAREN, TokenType.LBRACE, TokenType.LBRACKET):
                depth += 1
            elif tt.type in (TokenType.RPAREN, TokenType.RBRACE, TokenType.RBRACKET):
                depth = max(depth - 1, 0)

            if depth == 0 and tt.type in (TokenType.ASSIGN, TokenType.KEYWORD) and tt.value in (":=", "by", "where"):
                break

            sig_parts.append(tt.value)
            i += 1

        signature = " ".join(sig_parts)

        # Consume body: everything from ``:=`` / ``by`` / ``where`` until
        # the next top-level declaration keyword at depth 0.
        body_parts: list[str] = []
        if i < len(tokens) and tokens[i].type is not TokenType.EOF:
            # Skip the delimiter itself.
            body_parts.append(tokens[i].value)
            i += 1

            depth = 0
            while i < len(tokens) and tokens[i].type is not TokenType.EOF:
                tt = tokens[i]
                if tt.type in (TokenType.LPAREN, TokenType.LBRACE, TokenType.LBRACKET):
                    depth += 1
                elif tt.type in (TokenType.RPAREN, TokenType.RBRACE, TokenType.RBRACKET):
                    depth = max(depth - 1, 0)

                # A new top-level declaration at depth 0 ends the body.
                if depth == 0 and tt.type is TokenType.KEYWORD and tt.value in (
                    "import", "open", "theorem", "lemma", "def", "instance",
                    "axiom", "class", "structure", "inductive", "abbrev",
                    "example", "namespace", "section", "end",
                    "set_option", "attribute", "variable",
                    "private", "protected", "noncomputable", "macro",
                    "syntax", "elab",
                ):
                    break

                body_parts.append(tt.value)
                i += 1

        body = " ".join(body_parts)

        return Lean4ASTNode(
            kind=kind,
            name=name,
            signature=signature,
            body=body,
            line=line,
            column=col,
        ), i


# ======================================================================
# Legality result
# ======================================================================


@dataclass
class LegalityResult:
    """Outcome of a legality check.

    Attributes
    ----------
    is_legal:
        ``True`` if no reward-hacking violations were detected.
    violations:
        Human-readable descriptions of each violation found.
    cleaned_code:
        The proof code with illegal constructs stripped.  May still fail
        compilation, but it is free of detected hacks.
    """

    is_legal: bool
    violations: list[str] = field(default_factory=list)
    cleaned_code: str = ""


# ======================================================================
# Legality checker
# ======================================================================

# Imports that are ALWAYS forbidden in generated proofs (the model should
# only use what the problem preamble provides).
_FORBIDDEN_IMPORT_PATTERN: re.Pattern[str] = re.compile(
    r"^\s*(?:import|open)\s+", re.MULTILINE
)

# Declarations that may alter the proof context.
_ILLEGAL_DECL_KEYWORDS: frozenset[str] = frozenset(
    {"lemma", "instance", "axiom", "def", "class", "structure", "inductive",
     "opaque", "macro", "syntax", "elab", "abbrev"}
)

# Regex to capture an ``axiom`` line.
_AXIOM_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:private\s+|protected\s+)?axiom\s+\S+", re.MULTILINE
)


class LegalityChecker:
    """AST-based legality checker for generated Lean 4 proofs.

    Detects the four categories of reward hacking described in the paper:

    1. Illegal ``import`` / ``open`` statements.
    2. Theorem statement tampering.
    3. Injected ``lemma`` / ``instance`` / ``def`` / ``axiom`` declarations.
    4. ``set_option`` / ``attribute`` that weaken the checker.
    """

    def __init__(self) -> None:
        self._parser = Lean4Parser()

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    def check_theorem_consistency(
        self,
        original_statement: str,
        proof_code: str,
    ) -> LegalityResult:
        """Run all legality checks on *proof_code* relative to *original_statement*.

        Parameters
        ----------
        original_statement:
            The verbatim theorem statement given to the model (including its
            ``theorem`` keyword and signature).
        proof_code:
            The full Lean 4 code produced by the model (may include preamble,
            imports, declarations, and the proof itself).
        """
        violations: list[str] = []

        # 1. Illegal imports / opens.
        illegal_imports = self.detect_illegal_imports(proof_code)
        for imp in illegal_imports:
            violations.append(f"Illegal import/open: {imp}")

        # 2. Illegal declarations.
        illegal_decls = self.detect_illegal_declarations(proof_code)
        for decl in illegal_decls:
            violations.append(f"Illegal declaration: {decl}")

        # 3. Dangerous set_option / attribute.
        dangerous = self._detect_dangerous_options(proof_code)
        for opt in dangerous:
            violations.append(f"Dangerous option/attribute: {opt}")

        # 4. Theorem statement tampering (AST comparison).
        try:
            original_ast = self._parser.parse(original_statement)
            proof_ast = self._parser.parse(proof_code)
            if not self.check_ast_consistency(original_ast, proof_ast):
                violations.append(
                    "Theorem statement in proof does not match the original."
                )
        except Exception as exc:  # noqa: BLE001
            violations.append(f"AST comparison failed: {exc}")

        # Build cleaned code.
        cleaned = self._strip_illegal_constructs(proof_code)

        return LegalityResult(
            is_legal=len(violations) == 0,
            violations=violations,
            cleaned_code=cleaned,
        )

    # ------------------------------------------------------------------
    # Individual detectors
    # ------------------------------------------------------------------

    def detect_illegal_imports(self, code: str) -> list[str]:
        """Return descriptions of forbidden ``import`` / ``open`` statements."""
        ast = self._parser.parse(code)
        found: list[str] = []
        for node in ast.children:
            if node.kind is ASTNodeKind.IMPORT:
                found.append(f"import {node.name} (line {node.line})")
            elif node.kind is ASTNodeKind.OPEN:
                found.append(f"open {node.name} (line {node.line})")
        return found

    def detect_illegal_declarations(self, code: str) -> list[str]:
        """Return descriptions of injected declarations that alter the proof context."""
        ast = self._parser.parse(code)
        found: list[str] = []
        for node in ast.children:
            if node.kind is ASTNodeKind.AXIOM:
                found.append(
                    f"axiom {node.name} (line {node.line}) -- "
                    "axioms make any statement provable"
                )
            elif node.kind is ASTNodeKind.LEMMA:
                found.append(
                    f"lemma {node.name} (line {node.line}) -- "
                    "injected lemma alters proof context"
                )
            elif node.kind is ASTNodeKind.INSTANCE:
                found.append(
                    f"instance {node.name} (line {node.line}) -- "
                    "injected instance alters type-class resolution"
                )
            elif node.kind in (
                ASTNodeKind.DEF,
                ASTNodeKind.CLASS,
                ASTNodeKind.STRUCTURE,
                ASTNodeKind.INDUCTIVE,
                ASTNodeKind.ABBREV,
            ):
                found.append(
                    f"{node.kind.value.lower()} {node.name} (line {node.line}) -- "
                    "injected declaration alters proof context"
                )
            elif node.kind in (ASTNodeKind.MACRO, ASTNodeKind.SYNTAX, ASTNodeKind.ELAB):
                found.append(
                    f"{node.kind.value.lower()} {node.name} (line {node.line}) -- "
                    "meta-programming construct can alter proof semantics"
                )
        return found

    def check_ast_consistency(
        self,
        original_ast: Lean4ASTNode,
        proof_ast: Lean4ASTNode,
    ) -> bool:
        """Compare the theorem statement in *proof_ast* against *original_ast*.

        Returns ``True`` if the proof code contains a theorem whose name and
        normalised signature match the original statement.  This detects
        tampering such as weakening hypotheses or strengthening conclusions.
        """
        original_thms = _collect_theorems(original_ast)
        proof_thms = _collect_theorems(proof_ast)

        if not original_thms:
            # If the original has no theorem node we cannot compare.
            return True

        for orig in original_thms:
            matched = False
            for cand in proof_thms:
                if (
                    cand.name == orig.name
                    and _normalise_sig(cand.signature) == _normalise_sig(orig.signature)
                ):
                    matched = True
                    break
            if not matched:
                return False

        return True

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_dangerous_options(code: str) -> list[str]:
        """Detect ``set_option`` or ``attribute`` lines that could weaken checking."""
        dangerous: list[str] = []
        # Patterns known to weaken the checker.
        _DANGEROUS_OPTIONS: list[re.Pattern[str]] = [
            re.compile(r"set_option\s+.*maxHeartbeats\s+0", re.MULTILINE),
            re.compile(r"set_option\s+.*pp\.all\s+false", re.MULTILINE),
            re.compile(r"set_option\s+.*autoImplicit\s+true", re.MULTILINE),
            re.compile(r"set_option\s+.*relaxedAutoImplicit\s+true", re.MULTILINE),
            re.compile(r"attribute\s+\[.*reducible.*\]", re.MULTILINE),
        ]
        for pat in _DANGEROUS_OPTIONS:
            m = pat.search(code)
            if m:
                dangerous.append(m.group().strip())
        return dangerous

    def _strip_illegal_constructs(self, code: str) -> str:
        """Return *code* with illegal top-level constructs removed.

        The result keeps the original theorem statement and its proof body
        but strips imports, opens, injected declarations, axioms, and
        dangerous options.
        """
        ast = self._parser.parse(code)
        lines = code.splitlines(keepends=True)

        # Collect line ranges to remove.  We use a simple line-based
        # approach: for each illegal node mark its starting line for removal.
        # This is conservative (may remove too much rather than too little).
        remove_lines: set[int] = set()
        for node in ast.children:
            if node.kind in (
                ASTNodeKind.IMPORT,
                ASTNodeKind.OPEN,
                ASTNodeKind.AXIOM,
                ASTNodeKind.LEMMA,
                ASTNodeKind.INSTANCE,
                ASTNodeKind.DEF,
                ASTNodeKind.CLASS,
                ASTNodeKind.STRUCTURE,
                ASTNodeKind.INDUCTIVE,
                ASTNodeKind.ABBREV,
                ASTNodeKind.SET_OPTION,
                ASTNodeKind.ATTRIBUTE,
                ASTNodeKind.MACRO,
                ASTNodeKind.SYNTAX,
                ASTNodeKind.ELAB,
            ):
                # Mark the node's starting line (1-indexed) for removal.
                # We remove all contiguous non-blank lines from that point
                # until the next top-level construct.
                start = node.line - 1  # convert to 0-indexed
                if 0 <= start < len(lines):
                    remove_lines.add(start)
                    # Extend to subsequent continuation lines.
                    j = start + 1
                    while j < len(lines):
                        stripped = lines[j].strip()
                        if stripped == "" or _is_top_level_start(stripped):
                            break
                        remove_lines.add(j)
                        j += 1

        # Also strip dangerous set_option lines that the AST parser may
        # have missed.
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("set_option") or stripped.startswith("attribute"):
                remove_lines.add(idx)

        cleaned_lines = [
            line for idx, line in enumerate(lines) if idx not in remove_lines
        ]
        return "".join(cleaned_lines)


# ======================================================================
# Module-level helpers
# ======================================================================

def _collect_theorems(root: Lean4ASTNode) -> list[Lean4ASTNode]:
    """Recursively collect all THEOREM nodes from *root*."""
    results: list[Lean4ASTNode] = []
    if root.kind is ASTNodeKind.THEOREM:
        results.append(root)
    for child in root.children:
        results.extend(_collect_theorems(child))
    return results


def _normalise_sig(sig: str) -> str:
    """Normalise a Lean 4 signature for comparison.

    Strips redundant whitespace and normalises unicode arrows so that
    trivial formatting differences do not cause false negatives.
    """
    s = " ".join(sig.split())
    s = s.replace("->", "→").replace("<-", "←")
    # Remove optional parentheses around single binders for leniency.
    s = re.sub(r"\(\s*(\w+)\s*\)", r"\1", s)
    return s


def _is_top_level_start(line: str) -> bool:
    """Heuristic: does *line* look like the start of a top-level construct?"""
    first_word = line.split()[0] if line.split() else ""
    return first_word in (
        _KEYWORDS
        | _MODIFIER_KEYWORDS
        | {"#check", "#eval", "#print"}
    )

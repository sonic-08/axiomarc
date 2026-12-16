"""Restricted allowlisted mathematical parser for intermediate algebra.

Parses student math lines into SymPy expressions/equations using a custom
tokenizer and recursive-descent parser. Never calls eval(), exec(), or
unrestricted SymPy sympify()/parse_expr().

Supports:
- Linear, quadratic, and higher-degree polynomial / rational algebra
- Square roots (`√`, `sqrt`) and rational/negative exponents
- Imaginary unit (`i` -> `sp.I`)
- Plus-minus notation (`±`, `+_`, `+/-`)
- Multi-equation systems (`;` or `,` separated) and multi-variable terms
"""

from dataclasses import dataclass
from itertools import product
import re

import sympy as sp

_MAX_LINE_LENGTH = 240
_MAX_EXPONENT = 6
_MAX_NUMERIC_EXPONENT = 20
_MAX_PM_TOKENS = 3
_MAX_SYSTEM_EQUATIONS = 6
_ALLOWED_VARIABLES = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_IMAGINARY_NAME = "i"
_BRACKET_PAIRS = {"(": ")", "[": "]"}


class UnsupportedMathError(Exception):
    """Raised when a line contains unsupported symbols, functions, or ambiguous syntax."""


@dataclass(frozen=True)
class ParsedEquation:
    """Represents `lhs = rhs` as SymPy expressions."""

    lhs: sp.Expr
    rhs: sp.Expr
    variables: frozenset[sp.Symbol]


@dataclass(frozen=True)
class ParsedExpression:
    """Represents a standalone SymPy expression (no `=`)."""

    expr: sp.Expr
    variables: frozenset[sp.Symbol]


@dataclass(frozen=True)
class ParsedBranchedEquations:
    """Represents a disjunction (OR) of equations (from `±` or root lists)."""

    branches: tuple[ParsedEquation, ...]
    variables: frozenset[sp.Symbol]


@dataclass(frozen=True)
class ParsedBranchedExpressions:
    """Represents branched expressions expanded from `±`."""

    branches: tuple[ParsedExpression, ...]
    variables: frozenset[sp.Symbol]


@dataclass(frozen=True)
class ParsedEquationSystem:
    """Represents a simultaneous system (AND) of equations on one line."""

    equations: tuple[ParsedEquation, ...]
    variables: frozenset[sp.Symbol]


ParsedLine = (
    ParsedEquation
    | ParsedExpression
    | ParsedBranchedEquations
    | ParsedBranchedExpressions
    | ParsedEquationSystem
)

_TOKEN_SPEC = [
    ("NUMBER", r"\d+(?:\.\d+)?"),
    ("IDENT", r"[A-Za-z]+"),
    ("POW", r"\*\*|\^"),
    ("PM", r"±|\+_|\+/-"),
    ("SQRT", r"√"),
    ("SEP", r"[;,]"),
    ("OP", r"[+\-*/=]"),
    ("LPAREN", r"[\(\[]"),
    ("RPAREN", r"[\)\]]"),
    ("WS", r"\s+"),
]
_TOKEN_REGEX = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in _TOKEN_SPEC))


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str


_UNICODE_REPLACEMENTS = str.maketrans(
    {
        "²": "^2",
        "³": "^3",
        "−": "-",
        "×": "*",
        "÷": "/",
        "·": "*",
    }
)


def _strip_outer_braces(text: str) -> str:
    """Allow optional outer `{ ... }` grouping commonly used around systems."""
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if "{" not in inner and "}" not in inner:
            return inner
    return text


def _tokenize(text: str) -> list[_Token]:
    text = _strip_outer_braces(text.translate(_UNICODE_REPLACEMENTS))
    if len(text) > _MAX_LINE_LENGTH:
        raise UnsupportedMathError("Line exceeds maximum supported length.")

    tokens: list[_Token] = []
    pos = 0
    while pos < len(text):
        match = _TOKEN_REGEX.match(text, pos)
        if not match:
            raise UnsupportedMathError(f"Unsupported symbol at position {pos + 1}.")
        kind = match.lastgroup
        value = match.group()
        pos = match.end()
        if kind == "WS":
            continue
        if kind == "IDENT":
            if value == "sqrt":
                tokens.append(_Token(kind="SQRT", value=value))
                continue
            # Reject multi-letter identifiers (e.g. sin, cos, eval, import) safely.
            if len(value) != 1 or value not in _ALLOWED_VARIABLES:
                raise UnsupportedMathError(f"Unsupported identifier '{value}'.")
        tokens.append(_Token(kind=kind or "", value=value))
    return tokens


class _Parser:
    """Recursive-descent parser for allowlisted intermediate algebra."""

    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._idx = 0
        self.variables: set[sp.Symbol] = set()

    def _peek(self) -> _Token | None:
        return self._tokens[self._idx] if self._idx < len(self._tokens) else None

    def _consume(self) -> _Token:
        tok = self._tokens[self._idx]
        self._idx += 1
        return tok

    def parse_expression(self) -> sp.Expr:
        expr = self._parse_add_sub()
        if self._peek() is not None:
            raise UnsupportedMathError("Unexpected trailing tokens.")
        return expr

    def _parse_add_sub(self) -> sp.Expr:
        left = self._parse_mul_div()
        while (tok := self._peek()) is not None and tok.kind == "OP" and tok.value in ("+", "-"):
            self._consume()
            right = self._parse_mul_div()
            left = left + right if tok.value == "+" else left - right
        return left

    def _starts_implicit_factor(self, tok: _Token | None) -> bool:
        return tok is not None and tok.kind in ("NUMBER", "IDENT", "LPAREN", "SQRT")

    def _parse_mul_div(self) -> sp.Expr:
        left = self._parse_unary()
        while True:
            tok = self._peek()
            if tok is not None and tok.kind == "OP" and tok.value in ("*", "/"):
                self._consume()
                right = self._parse_unary()
                if tok.value == "*":
                    left = left * right
                else:
                    if right == 0:
                        raise UnsupportedMathError("Division by zero is undefined.")
                    left = left / right
            elif self._starts_implicit_factor(tok):
                # Support implicit multiplication like 2x, 2√2i, 2(x+3), (x-2)(x-3)
                right = self._parse_unary()
                left = left * right
            else:
                break
        return left

    def _parse_unary(self) -> sp.Expr:
        tok = self._peek()
        if tok is not None and tok.kind == "OP" and tok.value in ("+", "-"):
            self._consume()
            operand = self._parse_unary()
            return operand if tok.value == "+" else -operand
        return self._parse_power()

    def _parse_power(self) -> sp.Expr:
        base = self._parse_atom()
        tok = self._peek()
        if tok is not None and tok.kind == "POW":
            self._consume()
            exp_expr = self._parse_unary()
            if exp_expr.free_symbols or not getattr(exp_expr, "is_real", False):
                raise UnsupportedMathError("Symbolic or complex exponents are not supported.")
            if exp_expr.is_Integer:
                exp_val = int(exp_expr)
                limit = _MAX_NUMERIC_EXPONENT if not base.free_symbols else _MAX_EXPONENT
                if abs(exp_val) > limit:
                    raise UnsupportedMathError("Exponent out of supported range.")
                if base == 0 and exp_val < 0:
                    raise UnsupportedMathError("Division by zero is undefined.")
                return sp.Pow(base, exp_val)
            if exp_expr.is_Rational:
                if abs(int(exp_expr.p)) > 12 or int(exp_expr.q) > 12:
                    raise UnsupportedMathError("Fractional exponent out of supported range.")
                return sp.Pow(base, exp_expr)
            raise UnsupportedMathError("Only integer or rational exponents are supported.")
        return base

    def _parse_atom(self) -> sp.Expr:
        tok = self._peek()
        if tok is None:
            raise UnsupportedMathError("Unexpected end of expression.")

        if tok.kind == "SQRT":
            self._consume()
            next_tok = self._peek()
            if next_tok is None:
                raise UnsupportedMathError("Expected operand after square root.")
            if next_tok.kind == "LPAREN":
                operand = self._parse_primary()
            elif next_tok.kind == "OP" and next_tok.value in ("+", "-"):
                sign_tok = self._consume()
                inner = self._parse_power()
                operand = inner if sign_tok.value == "+" else -inner
            else:
                operand = self._parse_power()
            return sp.sqrt(operand)

        return self._parse_primary()

    def _parse_primary(self) -> sp.Expr:
        tok = self._peek()
        if tok is None:
            raise UnsupportedMathError("Unexpected end of expression.")

        if tok.kind == "NUMBER":
            self._consume()
            return sp.Rational(tok.value) if "." in tok.value else sp.Integer(int(tok.value))

        if tok.kind == "IDENT":
            self._consume()
            if tok.value == _IMAGINARY_NAME:
                return sp.I
            sym = sp.Symbol(tok.value)
            self.variables.add(sym)
            return sym

        if tok.kind == "LPAREN":
            open_tok = self._consume()
            expected_close = _BRACKET_PAIRS[open_tok.value]
            expr = self._parse_add_sub()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN" or closing.value != expected_close:
                raise UnsupportedMathError(f"Unmatched '{open_tok.value}' in expression.")
            self._consume()
            return expr

        raise UnsupportedMathError(f"Unexpected token '{tok.value}'.")


def _parse_clause_tokens(
    tokens: list[_Token],
) -> ParsedEquation | ParsedExpression | ParsedBranchedEquations | ParsedBranchedExpressions:
    """Parse a single comma/semicolon-free clause, expanding any `±` tokens."""
    if not tokens:
        raise UnsupportedMathError("Empty clause.")

    eq_indices = [i for i, tok in enumerate(tokens) if tok.kind == "OP" and tok.value == "="]
    if len(eq_indices) > 1:
        raise UnsupportedMathError("Multiple '=' signs in a single clause are ambiguous.")

    pm_indices = [i for i, tok in enumerate(tokens) if tok.kind == "PM"]
    if len(pm_indices) > _MAX_PM_TOKENS:
        raise UnsupportedMathError("Too many '±' operators in a single line.")

    sign_combos = list(product(("+", "-"), repeat=len(pm_indices)))

    if len(eq_indices) == 1:
        eq_idx = eq_indices[0]
        if eq_idx == 0 or eq_idx == len(tokens) - 1:
            raise UnsupportedMathError("Incomplete equation around '='.")
        branches: list[ParsedEquation] = []
        all_vars: set[sp.Symbol] = set()
        for signs in sign_combos:
            concrete = list(tokens)
            for pm_idx, sign in zip(pm_indices, signs):
                concrete[pm_idx] = _Token(kind="OP", value=sign)
            lhs_parser = _Parser(concrete[:eq_idx])
            rhs_parser = _Parser(concrete[eq_idx + 1 :])
            lhs = lhs_parser.parse_expression()
            rhs = rhs_parser.parse_expression()
            eq_vars = frozenset(lhs_parser.variables | rhs_parser.variables)
            all_vars.update(eq_vars)
            branches.append(ParsedEquation(lhs=lhs, rhs=rhs, variables=eq_vars))
        if len(branches) == 1:
            return branches[0]
        return ParsedBranchedEquations(branches=tuple(branches), variables=frozenset(all_vars))

    expr_branches: list[ParsedExpression] = []
    all_vars = set()
    for signs in sign_combos:
        concrete = list(tokens)
        for pm_idx, sign in zip(pm_indices, signs):
            concrete[pm_idx] = _Token(kind="OP", value=sign)
        parser = _Parser(concrete)
        expr = parser.parse_expression()
        expr_vars = frozenset(parser.variables)
        all_vars.update(expr_vars)
        expr_branches.append(ParsedExpression(expr=expr, variables=expr_vars))
    if len(expr_branches) == 1:
        return expr_branches[0]
    return ParsedBranchedExpressions(branches=tuple(expr_branches), variables=frozenset(all_vars))


def _split_top_level_separators(tokens: list[_Token]) -> list[list[_Token]]:
    """Split tokens on `;` or `,` outside parentheses/brackets."""
    segments: list[list[_Token]] = []
    current: list[_Token] = []
    depth = 0
    for tok in tokens:
        if tok.kind == "LPAREN":
            depth += 1
            current.append(tok)
        elif tok.kind == "RPAREN":
            depth = max(0, depth - 1)
            current.append(tok)
        elif tok.kind == "SEP" and depth == 0:
            if not current:
                raise UnsupportedMathError("Empty clause before separator.")
            segments.append(current)
            current = []
        else:
            current.append(tok)
    if not current:
        raise UnsupportedMathError("Trailing separator without a following equation.")
    segments.append(current)
    return segments


def parse_math_line(raw_line: str) -> ParsedLine:
    """Parse a single confirmed math line into a structured SymPy representation."""
    text = raw_line.strip()
    if not text:
        raise UnsupportedMathError("Empty line.")

    tokens = _tokenize(text)
    segments = _split_top_level_separators(tokens)

    if len(segments) == 1:
        return _parse_clause_tokens(segments[0])

    if len(segments) > _MAX_SYSTEM_EQUATIONS:
        raise UnsupportedMathError("Too many equations on a single line.")

    parsed_segments = [_parse_clause_tokens(seg) for seg in segments]
    first = parsed_segments[0]

    # Support shorthand root lists like `x = 2, 3` or `x = -2 + i, -2 - i`
    if (
        isinstance(first, ParsedEquation)
        and len(first.variables) == 1
        and first.lhs in first.variables
        and all(isinstance(item, (ParsedExpression, ParsedBranchedExpressions)) for item in parsed_segments[1:])
    ):
        var = next(iter(first.variables))
        branches: list[ParsedEquation] = [first]
        all_vars: set[sp.Symbol] = set(first.variables)
        for item in parsed_segments[1:]:
            sub_exprs = item.branches if isinstance(item, ParsedBranchedExpressions) else (item,)
            for expr_item in sub_exprs:
                eq_vars = frozenset({var} | expr_item.variables)
                if len(eq_vars) != 1:
                    raise UnsupportedMathError("Mixed variables inside shorthand root list.")
                branches.append(ParsedEquation(lhs=var, rhs=expr_item.expr, variables=eq_vars))
                all_vars.update(eq_vars)
        return ParsedBranchedEquations(branches=tuple(branches), variables=frozenset(all_vars))

    # Every segment in a compound line must be an equation (no bare unattached expressions)
    eq_clauses: list[ParsedEquation | ParsedBranchedEquations] = []
    all_vars = set()
    for seg in parsed_segments:
        if not isinstance(seg, (ParsedEquation, ParsedBranchedEquations)):
            raise UnsupportedMathError("Compound line contains non-equation clauses.")
        eq_clauses.append(seg)
        all_vars.update(seg.variables)

    # Single-variable multi-equation lines like `x = 2, x = 3` represent multiple roots (OR).
    if len(all_vars) <= 1:
        root_branches: list[ParsedEquation] = []
        for eq in eq_clauses:
            if isinstance(eq, ParsedBranchedEquations):
                root_branches.extend(eq.branches)
            else:
                root_branches.append(eq)
        return ParsedBranchedEquations(branches=tuple(root_branches), variables=frozenset(all_vars))

    # Multi-variable comma/semicolon-separated equations represent a simultaneous system (AND).
    flat_equations: list[ParsedEquation] = []
    for eq in eq_clauses:
        if isinstance(eq, ParsedBranchedEquations):
            raise UnsupportedMathError("Combined '±' inside inline systems is not supported.")
        flat_equations.append(eq)
    return ParsedEquationSystem(equations=tuple(flat_equations), variables=frozenset(all_vars))

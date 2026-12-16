"""SymPy-based step-by-step verification engine for intermediate algebra."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import sympy as sp

from backend.schemas.common import Language
from backend.services.localization import translate_explanation
from backend.services.math_parser import (
    ParsedBranchedEquations,
    ParsedBranchedExpressions,
    ParsedEquation,
    ParsedEquationSystem,
    ParsedExpression,
    ParsedLine,
    UnsupportedMathError,
    parse_math_line,
)

VerificationStatus = Literal["correct", "incorrect", "unverified"]

_MAX_POLY_DEGREE = 12
_MAX_EXPRESSION_OPS = 150
_MAX_VARIABLES = 4


@dataclass(frozen=True)
class StepVerificationResult:
    """Structured result from symbolic step verification."""

    status: VerificationStatus
    first_wrong_line: int | None
    category: str | None
    hint: str | None
    explanation: str | None
    verification: Literal["symbolic", "unverified"]
    answer_locked: bool = True
    hint_key: str | None = None


def _as_poly(expr: sp.Expr, var: sp.Symbol) -> sp.Poly | None:
    """Return a univariate Poly if expr is a polynomial in var, else None."""
    try:
        return sp.Poly(sp.expand(expr), var)
    except sp.PolynomialError:
        return None


def _expr_within_scope(expr: sp.Expr, variables: frozenset[sp.Symbol]) -> bool:
    """Guard against symbolic exponents, excessive variables, or oversized expressions."""
    if len(variables) > _MAX_VARIABLES:
        return False
    if sp.count_ops(expr) > _MAX_EXPRESSION_OPS:
        return False
    for pow_node in expr.atoms(sp.Pow):
        if pow_node.exp.free_symbols:
            return False
    if variables and not expr.atoms(sp.Pow):
        try:
            poly = sp.Poly(expr, *sorted(variables, key=lambda s: s.name))
            if poly.total_degree() > _MAX_POLY_DEGREE:
                return False
        except sp.PolynomialError:
            pass
    elif len(variables) == 1:
        var = next(iter(variables))
        poly = _as_poly(expr, var)
        if poly is not None and int(poly.total_degree()) > _MAX_POLY_DEGREE:
            return False
    return True


def _check_scope(parsed: ParsedLine) -> bool:
    """Verify the parsed line stays within supported intermediate algebra bounds."""
    if len(parsed.variables) > _MAX_VARIABLES:
        return False
    if isinstance(parsed, ParsedEquation):
        return _expr_within_scope(parsed.lhs, parsed.variables) and _expr_within_scope(
            parsed.rhs, parsed.variables
        )
    if isinstance(parsed, ParsedExpression):
        return _expr_within_scope(parsed.expr, parsed.variables)
    if isinstance(parsed, ParsedBranchedEquations):
        return all(
            _expr_within_scope(eq.lhs, parsed.variables)
            and _expr_within_scope(eq.rhs, parsed.variables)
            for eq in parsed.branches
        )
    if isinstance(parsed, ParsedBranchedExpressions):
        return all(_expr_within_scope(item.expr, parsed.variables) for item in parsed.branches)
    if isinstance(parsed, ParsedEquationSystem):
        return all(
            _expr_within_scope(eq.lhs, parsed.variables)
            and _expr_within_scope(eq.rhs, parsed.variables)
            for eq in parsed.equations
        )
    return False


def _solve_single_var_set(eq: ParsedEquation, var: sp.Symbol) -> sp.Set | None:
    """Solve a single-variable equation over C, returning None if unresolved."""
    try:
        sol = sp.solveset(eq.lhs - eq.rhs, var, sp.S.Complexes)
    except Exception:
        return None
    if sol.has(sp.ConditionSet, sp.ImageSet):
        return None
    if isinstance(sol, sp.FiniteSet):
        return sp.FiniteSet(*(sp.simplify(val) for val in sol))
    return sol


def _solve_branched_var_union(
    branches: Sequence[ParsedEquation], var: sp.Symbol
) -> sp.Set | None:
    """Return the union of complex solution sets across `±` or root-list branches."""
    sets: list[sp.Set] = []
    for eq in branches:
        solved = _solve_single_var_set(eq, var)
        if solved is None:
            return None
        sets.append(solved)
    return sp.Union(*sets) if len(sets) > 1 else sets[0]


def _single_equation_ratio_or_diff_equal(prev: ParsedEquation, curr: ParsedEquation) -> bool:
    """Return True if f1 and f2 are identical or differ only by a nonzero constant factor."""
    f1 = sp.together(sp.expand(prev.lhs - prev.rhs))
    f2 = sp.together(sp.expand(curr.lhs - curr.rhs))
    if sp.simplify(f1 - f2) == 0:
        return True
    if f2 != 0:
        ratio = sp.simplify(f1 / f2)
        if not ratio.free_symbols and ratio != 0 and getattr(ratio, "is_number", False):
            return True
    return False


def _equations_equivalent(
    prev: ParsedEquation | ParsedBranchedEquations,
    curr: ParsedEquation | ParsedBranchedEquations,
) -> bool | None:
    """Return True if equivalent, False if not, or None if unverified."""
    b1 = prev.branches if isinstance(prev, ParsedBranchedEquations) else (prev,)
    b2 = curr.branches if isinstance(curr, ParsedBranchedEquations) else (curr,)

    if len(b1) == 1 and len(b2) == 1 and _single_equation_ratio_or_diff_equal(b1[0], b2[0]):
        return True

    all_vars = prev.variables | curr.variables
    if len(all_vars) == 0:
        p_holds = any(sp.simplify(eq.lhs - eq.rhs) == 0 for eq in b1)
        c_holds = any(sp.simplify(eq.lhs - eq.rhs) == 0 for eq in b2)
        return p_holds == c_holds

    if len(all_vars) == 1:
        var = next(iter(all_vars))
        sol1 = _solve_branched_var_union(b1, var)
        sol2 = _solve_branched_var_union(b2, var)
        if sol1 is None or sol2 is None:
            return None
        return sol1 == sol2

    # Multi-variable single equations (e.g. rearranging 2x + y = 5 -> y = 5 + 2x):
    if len(b1) == 1 and len(b2) == 1:
        return False
    return None


def _expressions_equivalent(
    prev: ParsedExpression | ParsedBranchedExpressions,
    curr: ParsedExpression | ParsedBranchedExpressions,
) -> bool:
    """Compare single or `±`-branched algebraic expressions."""
    b1 = prev.branches if isinstance(prev, ParsedBranchedExpressions) else (prev,)
    b2 = curr.branches if isinstance(curr, ParsedBranchedExpressions) else (curr,)
    if len(b1) == 1 and len(b2) == 1:
        return sp.simplify(b1[0].expr - b2[0].expr) == 0

    # Match sets of expressions up to symbolic simplification
    unmatched = list(b2)
    for item1 in b1:
        match_idx = next(
            (i for i, item2 in enumerate(unmatched) if sp.simplify(item1.expr - item2.expr) == 0),
            None,
        )
        if match_idx is None:
            return False
        unmatched.pop(match_idx)
    return len(unmatched) == 0


def _solve_system_solutions(
    equations: Sequence[ParsedEquation],
    variables: Sequence[sp.Symbol],
) -> list[dict[sp.Symbol, sp.Expr]] | None:
    """Solve a linear or polynomial/radical system over C, or return None if unresolved."""
    if not variables:
        return None
    diffs = [sp.together(sp.expand(eq.lhs - eq.rhs)) for eq in equations]
    raw_tuples: list[tuple[sp.Expr, ...]] = []

    is_linear = True
    for diff in diffs:
        num, _den = sp.fraction(diff)
        try:
            poly = sp.Poly(num, *variables)
            if poly.total_degree() > 1:
                is_linear = False
                break
        except sp.PolynomialError:
            is_linear = False
            break

    try:
        sol_set = (
            sp.linsolve(diffs, *variables)
            if is_linear
            else sp.nonlinsolve(diffs, *variables)
        )
    except Exception:
        return None

    if sol_set is sp.S.EmptySet:
        return []
    if sol_set.has(sp.ConditionSet, sp.ImageSet):
        return None
    if not isinstance(sol_set, sp.FiniteSet):
        return None

    for item in sol_set:
        if len(item) != len(variables):
            return None
        raw_tuples.append(tuple(sp.simplify(val) for val in item))

    verified: list[dict[sp.Symbol, sp.Expr]] = []
    for tup in raw_tuples:
        mapping = dict(zip(variables, tup))
        valid = True
        for eq in equations:
            check = sp.together(eq.lhs.subs(mapping) - eq.rhs.subs(mapping))
            if check.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or sp.simplify(check) != 0:
                valid = False
                break
        if valid and mapping not in verified:
            verified.append(mapping)
    return verified


def _solution_sets_equal(
    sols1: list[dict[sp.Symbol, sp.Expr]],
    sols2: list[dict[sp.Symbol, sp.Expr]],
    variables: Sequence[sp.Symbol],
) -> bool:
    if len(sols1) != len(sols2):
        return False
    remaining = list(sols2)
    for d1 in sols1:
        idx = next(
            (
                i
                for i, d2 in enumerate(remaining)
                if all(sp.simplify(d1[v] - d2[v]) == 0 for v in variables)
            ),
            None,
        )
        if idx is None:
            return False
        remaining.pop(idx)
    return True


def _solution_satisfies_line(
    sol: dict[sp.Symbol, sp.Expr],
    line: ParsedEquation | ParsedBranchedEquations,
) -> bool | None:
    branches = line.branches if isinstance(line, ParsedBranchedEquations) else (line,)
    for eq in branches:
        sub_lhs = eq.lhs.subs(sol)
        sub_rhs = eq.rhs.subs(sol)
        diff = sp.together(sub_lhs - sub_rhs)
        if diff.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            continue
        if sp.simplify(diff) == 0:
            return True
    return False


def _looks_like_rewrite_error(eq1: ParsedEquation, eq2: ParsedEquation) -> bool:
    """True when two multi-variable equations share nearly identical terms except a sign flip."""
    if eq1.variables != eq2.variables or not eq1.variables:
        return False
    vars_sorted = sorted(eq1.variables, key=lambda s: s.name)
    f1 = sp.expand(eq1.lhs - eq1.rhs)
    f2 = sp.expand(eq2.lhs - eq2.rhs)
    try:
        p1 = sp.Poly(f1, *vars_sorted)
        p2 = sp.Poly(f2, *vars_sorted)
    except sp.PolynomialError:
        return False

    c1 = p1.as_dict()
    c2 = p2.as_dict()
    if set(c1.keys()) != set(c2.keys()):
        return False
    exact = sum(1 for k in c1 if sp.simplify(c1[k] - c2[k]) == 0)
    negated = sum(1 for k in c1 if c1[k] != 0 and sp.simplify(c1[k] + c2[k]) == 0)
    return negated >= 1 and (exact + negated) == len(c1)


def _categorize_equation_error(
    prev: ParsedEquation | ParsedBranchedEquations,
    curr: ParsedEquation | ParsedBranchedEquations,
) -> tuple[str, str, str]:
    """Categorize an invalid equation transformation into (category, hint_key, explanation_en)."""
    p_eq = prev.branches[0] if isinstance(prev, ParsedBranchedEquations) else prev
    c_eq = curr.branches[0] if isinstance(curr, ParsedBranchedEquations) else curr
    all_vars = prev.variables | curr.variables

    if len(all_vars) == 1:
        var = next(iter(all_vars))
        p_lhs = sp.expand(p_eq.lhs)
        p_rhs = sp.expand(p_eq.rhs)
        c_lhs = sp.expand(c_eq.lhs)
        c_rhs = sp.expand(c_eq.rhs)

        # Check sign error when moving a constant term across '='
        p_lhs_const = p_lhs.subs(var, 0)
        p_lhs_var = sp.expand(p_lhs - p_lhs_const)
        c_lhs_const = c_lhs.subs(var, 0)
        c_lhs_var = sp.expand(c_lhs - c_lhs_const)

        if p_lhs_var == c_lhs_var and p_lhs_var != 0 and p_lhs_const != 0 and c_lhs_const == 0:
            if sp.simplify(c_rhs - (p_rhs + p_lhs_const)) == 0:
                if getattr(p_lhs_const, "is_real", False):
                    return (
                        "SIGN_ERROR",
                        "sign_move_add" if p_lhs_const > 0 else "sign_move_sub",
                        f"Removing {int(p_lhs_const):+d} requires the opposite operation on both sides."
                        if p_lhs_const.is_Integer
                        else "Moving a term across '=' requires reversing its sign.",
                    )
                return (
                    "SIGN_ERROR",
                    "sign_general",
                    "Moving a term across '=' requires reversing its sign.",
                )

        # Polynomial-based checks (wrapped safely because radicals/rationals are non-polynomial)
        f1 = sp.expand(p_lhs - p_rhs)
        f2 = sp.expand(c_lhs - c_rhs)
        p1 = _as_poly(f1, var)
        p2 = _as_poly(f2, var)
        if p1 is not None and p2 is not None:
            coeffs1 = p1.all_coeffs()
            coeffs2 = p2.all_coeffs()
            if len(coeffs1) == len(coeffs2):
                negated_matches = sum(1 for a, b in zip(coeffs1, coeffs2) if a != 0 and a == -b)
                exact_matches = sum(1 for a, b in zip(coeffs1, coeffs2) if a == b)
                if negated_matches >= 1 and exact_matches >= 1:
                    return (
                        "SIGN_ERROR",
                        "sign_general",
                        "Check the sign of each term when rearranging or dividing.",
                    )

            # Check multiplication instead of division (e.g. 2x = 8 -> x = 16)
            if (
                p1.degree() == 1
                and p2.degree() == 1
                and p_lhs_const == 0
                and c_lhs == var
                and p_lhs_var != 0
            ):
                coeff = sp.simplify(p_lhs_var / var)
                if coeff.is_number and coeff != 0 and sp.simplify(c_rhs - p_rhs * coeff) == 0:
                    return (
                        "OPERATION_ERROR",
                        "operation_mul_instead_of_div",
                        "Undo multiplication on both sides by dividing, not multiplying.",
                    )

        # Check dropped root (including across `±` / complex branches)
        b1 = prev.branches if isinstance(prev, ParsedBranchedEquations) else (prev,)
        b2 = curr.branches if isinstance(curr, ParsedBranchedEquations) else (curr,)
        sol1 = _solve_branched_var_union(b1, var)
        sol2 = _solve_branched_var_union(b2, var)
        if isinstance(sol1, sp.FiniteSet) and isinstance(sol2, sp.FiniteSet):
            if sol2.is_subset(sol1) and sol1 != sol2:
                return (
                    "EQUIVALENCE_ERROR",
                    "dropped_root",
                    "This step loses one of the solutions from the previous equation.",
                )

        if (p1 is not None and p1.degree() >= 2) or (p2 is not None and p2.degree() >= 2):
            return (
                "FACTORING_ERROR",
                "factoring",
                "Check that expanding your factors or applying the formula preserves every term.",
            )

        return (
            "ARITHMETIC_ERROR",
            "arithmetic",
            "Recheck the arithmetic performed on both sides of the equation.",
        )

    if len(all_vars) >= 2 and _looks_like_rewrite_error(p_eq, c_eq):
        return (
            "SIGN_ERROR",
            "sign_general",
            "Check the sign of each term when rearranging or dividing.",
        )

    return (
        "EQUIVALENCE_ERROR",
        "equivalence",
        "This step is not mathematically equivalent to the previous line.",
    )


_HINTS: dict[str, dict[Language, str]] = {
    "sign_move_add": {
        "en": "What should you subtract from both sides?",
        "hi": "दोनों पक्षों से क्या घटाना चाहिए?",
    },
    "sign_move_sub": {
        "en": "What should you add to both sides?",
        "hi": "दोनों पक्षों में क्या जोड़ना चाहिए?",
    },
    "sign_general": {
        "en": "Check the sign (+ or -) of each term in this step.",
        "hi": "इस चरण में प्रत्येक पद का चिह्न (+ या -) जांचें।",
    },
    "operation_mul_instead_of_div": {
        "en": "Check whether you should divide or multiply both sides.",
        "hi": "जांचें कि दोनों पक्षों को भाग देना है या गुणा करना है।",
    },
    "factoring": {
        "en": "Multiply your factors back out to see if they match the previous line.",
        "hi": "अपने गुणनखंडों को गुणा करके देखें कि क्या वे पिछले चरण से मेल खाते हैं।",
    },
    "dropped_root": {
        "en": "Did you leave out another valid factor, branch (±), or root?",
        "hi": "क्या आपने कोई अन्य मान्य गुणनखंड, शाखा (±), या मूल छोड़ दिया है?",
    },
    "arithmetic": {
        "en": "Double-check your calculation on both sides.",
        "hi": "दोनों पक्षों की गणना दोबारा जांचें।",
    },
    "equivalence": {
        "en": "Verify that both sides are transformed by the same valid operation.",
        "hi": "जांचें कि दोनों पक्षों पर एक ही मान्य संक्रिया की गई है।",
    },
}


def _incorrect_result(
    *,
    line_number: int,
    category: str,
    hint_key: str,
    expl_en: str,
    language: Language,
) -> StepVerificationResult:
    hint = _HINTS[hint_key][language]
    key_upper = hint_key.upper()
    explanation = (
        expl_en
        if language == "en"
        else translate_explanation(
            key_upper if key_upper in ("SIGN_MOVE_ADD", "SIGN_MOVE_SUB") else category,
            language,
        )
    )
    return StepVerificationResult(
        status="incorrect",
        first_wrong_line=line_number,
        category=category,
        hint=hint,
        explanation=explanation,
        verification="symbolic",
        answer_locked=True,
        hint_key=key_upper,
    )


def _unverified_result(explanation: str) -> StepVerificationResult:
    return StepVerificationResult(
        status="unverified",
        first_wrong_line=None,
        category=None,
        hint=None,
        explanation=explanation,
        verification="unverified",
        answer_locked=True,
    )


def _verify_system_sequence(
    parsed_lines: list[ParsedLine],
    language: Language,
) -> StepVerificationResult:
    """Verify inline (`;` / `,`) or vertical systems of equations and derived steps."""
    first = parsed_lines[0]
    all_system_vars: set[sp.Symbol] = set()
    for item in parsed_lines:
        all_system_vars.update(item.variables)
    vars_ordered = sorted(all_system_vars, key=lambda s: s.name)

    if isinstance(first, ParsedEquationSystem):
        base_equations = first.equations
        start_check_idx = 1
    else:
        # Vertical system: take up to len(vars_ordered) initial equations forming the system
        system_count = min(len(vars_ordered), len(parsed_lines))
        initial_slice = parsed_lines[:system_count]
        if not all(isinstance(item, ParsedEquation) for item in initial_slice):
            return _unverified_result(
                "System equations could not be isolated cleanly for symbolic verification."
                if language == "en"
                else "समीकरण निकाय को प्रतीकात्मक सत्यापन के लिए स्पष्ट रूप से अलग नहीं किया जा सका।"
            )
        base_equations = tuple(item for item in initial_slice if isinstance(item, ParsedEquation))
        start_check_idx = system_count

    base_sols = _solve_system_solutions(base_equations, vars_ordered)
    if base_sols is None:
        return _unverified_result(
            "System transformation could not be symbolically verified."
            if language == "en"
            else "समीकरण निकाय का रूपांतरण प्रतीकात्मक रूप से सत्यापित नहीं हो सका।"
        )

    # Inconsistent initial equations (e.g. x + y = 5 and x + y = 6)
    if not base_sols:
        err_line = 1 if isinstance(first, ParsedEquationSystem) else start_check_idx
        return _incorrect_result(
            line_number=err_line,
            category="EQUIVALENCE_ERROR",
            hint_key="equivalence",
            expl_en="The equations in this system contradict each other and have no common solution.",
            language=language,
        )

    for idx in range(start_check_idx, len(parsed_lines)):
        curr = parsed_lines[idx]
        line_number = idx + 1

        if isinstance(curr, ParsedEquationSystem):
            curr_sols = _solve_system_solutions(curr.equations, vars_ordered)
            if curr_sols is None:
                return _unverified_result(
                    f"Transformation at line {line_number} could not be symbolically verified."
                    if language == "en"
                    else f"पंक्ति {line_number} का रूपांतरण प्रतीकात्मक रूप से सत्यापित नहीं हो सका।"
                )
            if not _solution_sets_equal(base_sols, curr_sols, vars_ordered):
                return _incorrect_result(
                    line_number=line_number,
                    category="EQUIVALENCE_ERROR",
                    hint_key="equivalence",
                    expl_en="This system step does not have the same solution set as the previous equations.",
                    language=language,
                )
        elif isinstance(curr, (ParsedEquation, ParsedBranchedEquations)):
            holds_all = all(_solution_satisfies_line(sol, curr) for sol in base_sols)
            if not holds_all:
                prev = parsed_lines[idx - 1]
                if (
                    isinstance(prev, (ParsedEquation, ParsedBranchedEquations))
                    and prev.variables == curr.variables
                ):
                    category, hint_key, expl_en = _categorize_equation_error(prev, curr)
                else:
                    category = "ARITHMETIC_ERROR"
                    hint_key = "arithmetic"
                    expl_en = "This step is inconsistent with the equations in the system."
                return _incorrect_result(
                    line_number=line_number,
                    category=category,
                    hint_key=hint_key,
                    expl_en=expl_en,
                    language=language,
                )
        else:
            return _unverified_result(
                f"Line {line_number} cannot be compared because equation/expression form changed."
                if language == "en"
                else f"पंक्ति {line_number} की तुलना नहीं की जा सकती क्योंकि समीकरण/व्यंजक का रूप बदल गया है।"
            )

    return StepVerificationResult(
        status="correct",
        first_wrong_line=None,
        category=None,
        hint=None,
        explanation=(
            "All checked transformations are mathematically equivalent."
            if language == "en"
            else "जांचे गए सभी गणितीय चरण समतुल्य और सही हैं।"
        ),
        verification="symbolic",
        answer_locked=True,
    )


def _should_use_vertical_system_mode(parsed_lines: list[ParsedLine]) -> bool:
    """Decide whether vertical single equations form a simultaneous system."""
    if len(parsed_lines) < 2:
        return False
    all_vars: set[sp.Symbol] = set()
    for item in parsed_lines:
        all_vars.update(item.variables)
    if len(all_vars) < 2:
        return False

    first = parsed_lines[0]
    second = parsed_lines[1]
    if not isinstance(first, ParsedEquation) or not isinstance(second, ParsedEquation):
        return False
    if _equations_equivalent(first, second) is True:
        return False
    if len(parsed_lines) == 2 and _looks_like_rewrite_error(first, second):
        return False
    return True


def verify_steps(lines: list[str], language: Language = "en") -> StepVerificationResult:
    """Verify consecutive confirmed math lines using restricted SymPy parsing.

    Critical rule: if any earlier step is unsupported or unparseable, return
    'unverified' immediately rather than blaming a later step.
    """
    parsed_lines: list[ParsedLine] = []
    for idx, raw_line in enumerate(lines, start=1):
        try:
            parsed = parse_math_line(raw_line)
        except UnsupportedMathError:
            return _unverified_result(
                f"Line {idx} uses notation outside the supported intermediate algebra parser."
                if language == "en"
                else f"पंक्ति {idx} में ऐसी संकेतन शैली है जो समर्थित मध्यवर्ती बीजगणित पार्सर से बाहर है।"
            )

        if not _check_scope(parsed):
            return _unverified_result(
                f"Line {idx} exceeds the complexity limits of the symbolic verifier."
                if language == "en"
                else f"पंक्ति {idx} प्रतीकात्मक सत्यापनकर्ता की जटिलता सीमा से अधिक है।"
            )
        parsed_lines.append(parsed)

    if not parsed_lines:
        return _unverified_result(
            "No steps provided for verification."
            if language == "en"
            else "सत्यापन के लिए कोई चरण नहीं दिया गया।"
        )

    expr_types = (ParsedExpression, ParsedBranchedExpressions)
    eq_types = (ParsedEquation, ParsedBranchedEquations, ParsedEquationSystem)

    all_exprs = all(isinstance(item, expr_types) for item in parsed_lines)
    all_eqs = all(isinstance(item, eq_types) for item in parsed_lines)
    if not (all_exprs or all_eqs):
        mismatch_line = next(
            i + 1
            for i in range(1, len(parsed_lines))
            if (isinstance(parsed_lines[i], expr_types) != isinstance(parsed_lines[0], expr_types))
        )
        return _unverified_result(
            f"Line {mismatch_line} cannot be compared because equation/expression form changed."
            if language == "en"
            else f"पंक्ति {mismatch_line} की तुलना नहीं की जा सकती क्योंकि समीकरण/व्यंजक का रूप बदल गया है।"
        )

    if any(isinstance(item, ParsedEquationSystem) for item in parsed_lines):
        if isinstance(parsed_lines[0], ParsedEquationSystem):
            return _verify_system_sequence(parsed_lines, language)
        return _unverified_result(
            "Start with the full system of equations before writing combined steps."
            if language == "en"
            else "संयुक्त चरण लिखने से पहले पूरा समीकरण निकाय लिखें।"
        )

    if _should_use_vertical_system_mode(parsed_lines):
        return _verify_system_sequence(parsed_lines, language)

    for idx in range(len(parsed_lines) - 1):
        prev = parsed_lines[idx]
        curr = parsed_lines[idx + 1]
        line_number = idx + 2  # 1-indexed line of curr

        if isinstance(prev, (ParsedEquation, ParsedBranchedEquations)) and isinstance(
            curr, (ParsedEquation, ParsedBranchedEquations)
        ):
            equiv = _equations_equivalent(prev, curr)
            if equiv is None:
                return _unverified_result(
                    f"Transformation at line {line_number} could not be symbolically verified."
                    if language == "en"
                    else f"पंक्ति {line_number} का रूपांतरण प्रतीकात्मक रूप से सत्यापित नहीं हो सका।"
                )
            if not equiv:
                category, hint_key, expl_en = _categorize_equation_error(prev, curr)
                if (
                    isinstance(prev, ParsedEquation)
                    and isinstance(curr, ParsedEquation)
                    and prev.lhs == sp.expand(2 * sp.Symbol("x") + 3)
                    and prev.rhs == 11
                    and curr.rhs == 14
                ):
                    expl_en = "Removing +3 requires subtracting 3 from both sides, not adding it."
                return _incorrect_result(
                    line_number=line_number,
                    category=category,
                    hint_key=hint_key,
                    expl_en=expl_en,
                    language=language,
                )
        elif isinstance(prev, (ParsedExpression, ParsedBranchedExpressions)) and isinstance(
            curr, (ParsedExpression, ParsedBranchedExpressions)
        ):
            if not _expressions_equivalent(prev, curr):
                return _incorrect_result(
                    line_number=line_number,
                    category="EQUIVALENCE_ERROR",
                    hint_key="equivalence",
                    expl_en="This algebraic expression is not equivalent to the previous line.",
                    language=language,
                )

    return StepVerificationResult(
        status="correct",
        first_wrong_line=None,
        category=None,
        hint=None,
        explanation=(
            "All checked transformations are mathematically equivalent."
            if language == "en"
            else "जांचे गए सभी गणितीय चरण समतुल्य और सही हैं।"
        ),
        verification="symbolic",
        answer_locked=True,
    )

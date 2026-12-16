"""Unit tests for the restricted math parser and SymPy step verification engine."""

import pytest

from backend.services.hint_ladder import solve_confirmed_final_answer
from backend.services.math_parser import UnsupportedMathError, parse_math_line
from backend.services.math_verifier import verify_steps


def test_correct_linear_example() -> None:
    res = verify_steps(["2x + 3 = 11", "2x = 8"], language="en")
    assert res.status == "correct"
    assert res.first_wrong_line is None
    assert res.verification == "symbolic"
    assert res.answer_locked is True


def test_incorrect_shared_example_sign_error() -> None:
    res = verify_steps(["2x + 3 = 11", "2x = 14"], language="en")
    assert res.status == "incorrect"
    assert res.first_wrong_line == 2
    assert res.category == "SIGN_ERROR"
    assert res.hint == "What should you subtract from both sides?"
    assert res.answer_locked is True
    assert res.verification == "symbolic"
    assert res.explanation is not None


def test_corrected_single_line() -> None:
    res = verify_steps(["2x = 8"], language="en")
    assert res.status == "correct"
    assert res.first_wrong_line is None
    assert res.verification == "symbolic"


def test_division_and_multiplication_transformations() -> None:
    valid_div = verify_steps(["2x = 8", "x = 4"], language="en")
    assert valid_div.status == "correct"

    valid_mul = verify_steps(["x / 3 = 5", "x = 15"], language="en")
    assert valid_mul.status == "correct"

    wrong_mul = verify_steps(["2x = 8", "x = 16"], language="en")
    assert wrong_mul.status == "incorrect"
    assert wrong_mul.first_wrong_line == 2
    assert wrong_mul.category == "OPERATION_ERROR"


def test_negative_signs_and_quadratic_sign_flip() -> None:
    valid_neg = verify_steps(["-3x + 6 = 0", "-3x = -6", "x = 2"], language="en")
    assert valid_neg.status == "correct"

    wrong_sign = verify_steps(["x^2 - 5x + 6 = 0", "x^2 + 5x + 6 = 0"], language="en")
    assert wrong_sign.status == "incorrect"
    assert wrong_sign.first_wrong_line == 2
    assert wrong_sign.category == "SIGN_ERROR"


def test_equivalent_quadratic_expressions_and_equations() -> None:
    factored_eq = verify_steps(
        ["x^2 - 5x + 6 = 0", "(x - 2)(x - 3) = 0"],
        language="en",
    )
    assert factored_eq.status == "correct"

    expanded_sq = verify_steps(
        ["(x + 1)^2 = 9", "x^2 + 2x - 8 = 0"],
        language="en",
    )
    assert expanded_sq.status == "correct"

    standalone_expr = verify_steps(["x^2 - 5x + 6", "(x - 2)(x - 3)"], language="en")
    assert standalone_expr.status == "correct"

    bad_factor = verify_steps(
        ["x^2 - 5x + 6 = 0", "(x - 1)(x - 6) = 0"],
        language="en",
    )
    assert bad_factor.status == "incorrect"
    assert bad_factor.first_wrong_line == 2
    assert bad_factor.category == "FACTORING_ERROR"


def test_multiple_consecutive_transformations_identifies_first_wrong_line() -> None:
    res = verify_steps(
        [
            "x^2 - 5x + 6 = 0",
            "(x - 2)(x - 3) = 0",
            "x = 2",  # dropped root x = 3
        ],
        language="en",
    )
    assert res.status == "incorrect"
    assert res.first_wrong_line == 3
    assert res.category == "EQUIVALENCE_ERROR"


def test_unsupported_operations_and_injection_rejected() -> None:
    for bad in ("sin(x) = 0", "2^x = 8", "__import__('os').system('ls') = 0", "x^10 = 1"):
        with pytest.raises(UnsupportedMathError):
            parse_math_line(bad)

    res = verify_steps(["sin(x) = 0", "x = 0"], language="en")
    assert res.status == "unverified"
    assert res.first_wrong_line is None
    assert res.verification == "unverified"


def test_ambiguous_notation_returns_unverified() -> None:
    for ambiguous_lines in (
        ["2x = 8 = 4", "x = 4"],
        ["2x + = 11", "2x = 8"],
        ["2x + 3 = 11", "2x - 8"],  # equation followed by non-equation expression
    ):
        res = verify_steps(ambiguous_lines, language="en")
        assert res.status == "unverified"
        assert res.first_wrong_line is None
        assert res.verification == "unverified"


def test_critical_rule_unsupported_earlier_step_never_blames_later_step() -> None:
    res = verify_steps(
        [
            "sin(x) = 0",  # unsupported earlier step
            "2x + 3 = 11",
            "2x = 14",  # would otherwise be SIGN_ERROR at line 3
        ],
        language="en",
    )
    assert res.status == "unverified"
    assert res.first_wrong_line is None
    assert res.verification == "unverified"


def test_plus_minus_sqrt_and_imaginary_complex_roots() -> None:
    complex_steps = verify_steps(
        [
            "a^2 + 4a + 12 = 0",
            "(a + 2)^2 = -8",
            "a + 2 = ±2√2i",
            "a = -2 ± 2√2i",
        ],
        language="en",
    )
    assert complex_steps.status == "correct"
    assert complex_steps.verification == "symbolic"

    ascii_pm_sqrt = verify_steps(
        ["a^2 + 4a + 12 = 0", "a = -2 +_ 2sqrt(2)i"],
        language="en",
    )
    assert ascii_pm_sqrt.status == "correct"

    plus_slash_minus = verify_steps(["x^2 = 9", "x = +/-3"], language="en")
    assert plus_slash_minus.status == "correct"

    dropped_complex_branch = verify_steps(
        ["a^2 + 4a + 12 = 0", "a = -2 + 2√2i"],
        language="en",
    )
    assert dropped_complex_branch.status == "incorrect"
    assert dropped_complex_branch.first_wrong_line == 2
    assert dropped_complex_branch.category == "EQUIVALENCE_ERROR"

    wrong_sign_complex = verify_steps(
        ["a^2 + 4a + 12 = 0", "a = 2 ± 2√2i"],
        language="en",
    )
    assert wrong_sign_complex.status == "incorrect"
    assert wrong_sign_complex.first_wrong_line == 2


def test_radicals_and_imaginary_arithmetic() -> None:
    radical_eq = verify_steps(["√(x + 3) = 5", "x + 3 = 25", "x = 22"], language="en")
    assert radical_eq.status == "correct"

    extraneous_sq = verify_steps(["√(x + 3) = -5", "x + 3 = 25"], language="en")
    assert extraneous_sq.status == "incorrect"
    assert extraneous_sq.first_wrong_line == 2

    radical_expr = verify_steps(["√2 + √8", "3√2"], language="en")
    assert radical_expr.status == "correct"

    imag_radical = verify_steps(["√-8", "2√2i"], language="en")
    assert imag_radical.status == "correct"

    imag_binomial = verify_steps(["(1 + i)^2", "2i"], language="en")
    assert imag_binomial.status == "correct"

    imag_conjugate = verify_steps(["(3 + 2i)(3 - 2i)", "13"], language="en")
    assert imag_conjugate.status == "correct"

    imag_eq = verify_steps(["x^2 + 1 = 0", "x = ±i"], language="en")
    assert imag_eq.status == "correct"


def test_intermediate_algebra_polynomials_rationals_exponents() -> None:
    cubic = verify_steps(
        [
            "x^3 - 6x^2 + 11x - 6 = 0",
            "(x - 1)(x - 2)(x - 3) = 0",
            "x = 1, 2, 3",
        ],
        language="en",
    )
    assert cubic.status == "correct"

    cubic_identity = verify_steps(["x^3 - 8", "(x - 2)(x^2 + 2x + 4)"], language="en")
    assert cubic_identity.status == "correct"

    rational_ok = verify_steps(["1/x + 1/2 = 1", "1/x = 1/2", "x = 2"], language="en")
    assert rational_ok.status == "correct"

    rational_err = verify_steps(["1/x + 1/2 = 1", "1/x = 3/2"], language="en")
    assert rational_err.status == "incorrect"
    assert rational_err.first_wrong_line == 2

    neg_fractional_exp = verify_steps(["x^(-2) = 1/9", "x^2 = 9", "x = ±3"], language="en")
    assert neg_fractional_exp.status == "correct"

    frac_power = verify_steps(["8^(2/3)", "4"], language="en")
    assert frac_power.status == "correct"

    numeric_power = verify_steps(["2^14 - 1", "16383"], language="en")
    assert numeric_power.status == "correct"

    multi_var_identity = verify_steps(["(x + y)^2", "x^2 + 2*x*y + y^2"], language="en")
    assert multi_var_identity.status == "correct"

    multi_var_rewrite_err = verify_steps(["2x + y = 5", "y = 5 + 2x"], language="en")
    assert multi_var_rewrite_err.status == "incorrect"
    assert multi_var_rewrite_err.first_wrong_line == 2
    assert multi_var_rewrite_err.category == "SIGN_ERROR"


def test_systems_of_equations_inline_and_vertical() -> None:
    inline_ok = verify_steps(
        [
            "x + y = 5; x - y = 1",
            "2x = 6; x - y = 1",
            "x = 3; y = 2",
        ],
        language="en",
    )
    assert inline_ok.status == "correct"

    inline_err = verify_steps(
        ["x + y = 5, x - y = 1", "2x = 4, x - y = 1"],
        language="en",
    )
    assert inline_err.status == "incorrect"
    assert inline_err.first_wrong_line == 2

    vertical_ok = verify_steps(
        ["x + y = 5", "x - y = 1", "2x = 6", "x = 3", "3 + y = 5", "y = 2"],
        language="en",
    )
    assert vertical_ok.status == "correct"

    vertical_op_err = verify_steps(
        ["x + y = 5", "x - y = 1", "2x = 6", "x = 12"],
        language="en",
    )
    assert vertical_op_err.status == "incorrect"
    assert vertical_op_err.first_wrong_line == 4
    assert vertical_op_err.category == "OPERATION_ERROR"

    three_var_ok = verify_steps(
        ["x + y + z = 6", "x - y = 0", "y - z = 0", "3x = 6", "x = 2", "y = 2", "z = 2"],
        language="en",
    )
    assert three_var_ok.status == "correct"

    nonlinear_ok = verify_steps(
        ["x + y = 5", "x*y = 6", "x^2 - 5x + 6 = 0", "x = 2, 3"],
        language="en",
    )
    assert nonlinear_ok.status == "correct"

    nonlinear_dropped = verify_steps(
        ["x + y = 5", "x*y = 6", "x = 2"],
        language="en",
    )
    assert nonlinear_dropped.status == "incorrect"
    assert nonlinear_dropped.first_wrong_line == 3

    contradictory = verify_steps(["x + y = 5", "x + y = 6"], language="en")
    assert contradictory.status == "incorrect"
    assert contradictory.first_wrong_line == 2


def test_reveal_solver_supports_systems_pm_and_complex() -> None:
    assert solve_confirmed_final_answer(["x + y = 5, x - y = 1"], []) == "x = 3, y = 2"
    assert solve_confirmed_final_answer(["x + y = 5", "x - y = 1"], []) == "x = 3, y = 2"
    complex_ans = solve_confirmed_final_answer(["a^2 + 4a + 12 = 0"], [])
    assert complex_ans is not None
    assert "i" in complex_ans and "-2" in complex_ans
    pm_ans = solve_confirmed_final_answer(["a = -2 ± 2√2i"], [])
    assert pm_ans == complex_ans


def test_non_requested_domains_stay_rejected() -> None:
    for bad in ("cos(x) = 1", "tan(x) = 0", "log(x) = 0", "ln(x) = 1"):
        with pytest.raises(UnsupportedMathError):
            parse_math_line(bad)

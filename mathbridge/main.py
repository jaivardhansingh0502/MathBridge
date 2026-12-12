"""Application entry point for MathBridge AI (Terminal Platform v0.1)."""

import os
import subprocess
import sys

from sympy import MatrixBase, Mul, Pow, simplify

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.formatter import format_approx, format_math, format_matrix_block
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


def _format_root_line(prefix: str, var, root) -> list[str]:
    """Format one root with clean √/∛ symbols and an optional decimal approximation."""
    exact = format_math(root)
    approx = format_approx(root)
    out = [f"{prefix} {var} = {exact}"]
    if approx and len(exact) > 25:
        out.append(f"           ({approx})")
    elif approx:
        out[0] = f"{prefix} {var} = {exact}  ({approx})"
    return out


def solve_text(user_input: str) -> str:
    """Run the parse -> classify -> solve -> steps -> verify pipeline and format output."""
    problem = parse_math_input(user_input)
    classification = classify_problem(problem)
    result = solve_basic_problem(problem, classification)
    explanation = generate_steps(problem, classification, result)
    verified = verify_solution(problem, result)

    lines = [
        f"Detected : {classification.label}",
        f"Method   : {explanation.method}",
        "Steps    :",
    ]
    for index, step in enumerate(explanation.steps, start=1):
        lines.append(f"  {index}. {step}")

    if result.category == "ode":
        sol = result.answer
        lines.append(f"Answer   : {format_math(sol.lhs)} = {format_math(sol.rhs)}")
    elif result.category == "limit":
        var = result.extra["variable"]
        point = result.extra["point"]
        dir_badge = result.extra["direction"] if result.extra["direction"] in {"+", "-"} else ""
        if not result.extra["exists"]:
            lines.append(
                f"Answer   : lim[{var} → {format_math(point)}{dir_badge}] Does Not Exist"
            )
        else:
            approx = format_approx(result.answer)
            approx_str = f"  ({approx})" if approx else ""
            lines.append(
                f"Answer   : lim[{var} → {format_math(point)}{dir_badge}] ({format_math(problem.lhs)}) = {format_math(result.answer)}{approx_str}"
            )
    elif result.category == "taylor":
        var = result.extra["variable"]
        x0 = result.extra["center"]
        order_n = result.extra["order"]
        center_part = str(var) if x0 == 0 else f"({var} - {format_math(x0)})"
        lines.append(
            f"Answer   : {format_math(result.answer)} + O({center_part}^{order_n})"
        )
    elif result.category == "graph3d":
        x_min, x_max = result.extra["x_range"]
        y_min, y_max = result.extra["y_range"]
        lines.append(f"Range    : x ∈ [{x_min:g}, {x_max:g}],  y ∈ [{y_min:g}, {y_max:g}]")
        lines.append(f"Saved    : {result.answer}")
    elif result.category == "graph":
        x_min, x_max = result.extra["x_range"]
        lines.append(f"Range    : [{x_min:g}, {x_max:g}]")
        lines.append(f"Saved    : {result.answer}")
    elif result.category == "matrix":
        op = result.extra["op"]
        if op == "eigenvalues":
            eigs = ",  ".join(
                f"λ = {format_math(val)} (mult {mult})"
                for val, mult in result.answer.items()
            )
            lines.append(f"Answer   : {eigs}")
        elif op == "eigenvectors":
            lines.append("Answers  :")
            for idx, (val, mult, vecs) in enumerate(result.answer, start=1):
                vec_str = ", ".join(format_math(v) for v in vecs)
                lines.append(f"  {idx}. λ = {format_math(val)} (mult {mult}) → {vec_str}")
        elif op == "solve_linear":
            if result.answer is None:
                lines.append("Answer   : No solution (inconsistent system)")
            else:
                unknowns = result.extra["unknowns"]
                pairs = ",  ".join(
                    f"{u} = {format_math(result.answer[i, 0])}"
                    for i, u in enumerate(unknowns)
                )
                lines.append(f"Answer   : {pairs}")
                lines.extend(format_matrix_block(result.answer))
        elif op == "inspect":
            summary = result.extra["summary"]
            lines.append(
                f"Answer   : {summary['shape'][0]}×{summary['shape'][1]} matrix, rank = {summary['rank']}"
            )
            if "det" in summary:
                lines.append(
                    f"           det = {format_math(summary['det'])}, trace = {format_math(summary['trace'])}"
                )
            lines.extend(format_matrix_block(result.answer))
        elif isinstance(result.answer, MatrixBase):
            lines.append("Answer   :")
            lines.extend(format_matrix_block(result.answer))
        else:
            lines.append(f"Answer   : {format_math(result.answer)}")
    elif result.category in {"double_integral", "multi_integral"}:
        axes = result.extra["axes"]
        limits_list = result.extra["limits_list"]
        diffs_str = " ".join(f"d{v}" for v in axes)
        if limits_list is None:
            if not result.extra["has_closed_form"]:
                lines.append(
                    f"Answer   : No elementary closed form ({format_math(result.answer)})"
                )
            else:
                sym = "∬" if len(axes) == 2 else ("∭" if len(axes) == 3 else f"∫^{len(axes)}")
                lines.append(
                    f"Answer   : {sym} ({format_math(problem.lhs)}) {diffs_str} = {format_math(result.answer)}"
                )
        else:
            bounds_prefix = " ".join(
                f"∫[{format_math(lo)}..{format_math(hi)}]"
                for lo, hi in reversed(limits_list)
            )
            approx = format_approx(result.answer)
            approx_str = f"  ({approx})" if approx else ""
            lines.append(
                f"Answer   : {bounds_prefix} ({format_math(problem.lhs)}) {diffs_str} = {format_math(result.answer)}{approx_str}"
            )
    elif result.category == "integral":
        var = result.extra["variable"]
        limits = result.extra["limits"]
        if limits is None:
            if not result.extra["has_closed_form"]:
                lines.append(
                    f"Answer   : No elementary closed form ({format_math(result.answer)})"
                )
            else:
                lines.append(
                    f"Answer   : ∫ ({format_math(problem.lhs)}) d{var} = {format_math(result.answer)} + C"
                )
        else:
            lower, upper = limits
            if str(result.answer) in {"nan", "zoo"}:
                lines.append(
                    f"Answer   : ∫[{format_math(lower)}..{format_math(upper)}] ({format_math(problem.lhs)}) d{var} = Divergent / Undefined ({result.answer})"
                )
            else:
                approx = format_approx(result.answer)
                approx_str = f"  ({approx})" if approx else ""
                lines.append(
                    f"Answer   : ∫[{format_math(lower)}..{format_math(upper)}] ({format_math(problem.lhs)}) d{var} = {format_math(result.answer)}{approx_str}"
                )
    elif result.category == "partial_derivative":
        mode = result.extra["mode"]
        if mode == "single":
            var = result.extra["variable"]
            lines.append(
                f"Answer   : ∂/∂{var}[{format_math(problem.lhs)}] = {format_math(result.answer)}"
            )
        elif mode == "mixed":
            denom = "".join(f"∂{v}" for v in reversed(result.extra["wrt_vars"]))
            order = len(result.extra["wrt_vars"])
            lines.append(
                f"Answer   : ∂^{order}/({denom})[{format_math(problem.lhs)}] = {format_math(result.answer)}"
            )
        else:
            lines.append("Answers  :")
            for idx, (var, val) in enumerate(result.answer.items(), start=1):
                lines.append(f"  {idx}. ∂f/∂{var} = {format_math(val)}")
    elif result.category == "derivative":
        var = result.extra["variable"]
        order = result.extra.get("order", 1)
        prefix = f"d^{order}/d{var}^{order}" if order > 1 else f"d/d{var}"
        lines.append(f"Answer   : {prefix}[{format_math(problem.lhs)}] = {format_math(result.answer)}")
    elif result.category == "system":
        if result.extra.get("status") == "identity":
            lines.append("Answer   : All values (algebraic identity — infinitely many solutions)")
        elif not result.answer:
            lines.append("Answer   : No solution")
        else:
            for idx, sol in enumerate(result.answer, start=1):
                pair = ",  ".join(
                    f"{var} = {format_math(val)}"
                    + (f" ({format_approx(val)})" if format_approx(val) else "")
                    for var, val in sol.items()
                )
                label = "Answer   :" if len(result.answer) == 1 else f"Answer {idx} :"
                lines.append(f"{label} {pair}")
    elif result.category == "equation":
        var = result.extra["variable"]
        factored = result.extra["factored"]
        unfactored = simplify(problem.lhs - problem.rhs)
        if factored != unfactored and isinstance(factored, (Mul, Pow)):
            lines.append(f"Factored : {format_math(factored)} = 0")

        if result.extra.get("status") == "identity":
            lines.append("Answer   : All values (algebraic identity — infinitely many solutions)")
        elif not result.answer:
            lines.append("Answer   : No solution")
        elif len(result.answer) == 1:
            lines.extend(_format_root_line("Answer   :", var, result.answer[0]))
        else:
            lines.append("Answers  :")
            for idx, root in enumerate(result.answer, start=1):
                lines.extend(_format_root_line(f"  {idx}.", var, root))
    elif result.category == "equality_check":
        lines.append(
            f"Check    : {format_math(result.extra['lhs_simplified'])} == "
            f"{format_math(result.extra['rhs_simplified'])}"
        )
        lines.append(f"Answer   : {result.answer}")
    else:
        lines.append(f"Answer   : {format_math(result.answer)}")
        if result.extra["expanded"] != result.answer:
            lines.append(f"Expanded : {format_math(result.extra['expanded'])}")

    plot_path: str | None = None
    if result.category in {"integral", "double_integral", "multi_integral"}:
        if os.environ.get("MATHBRIDGE_AUTO_PLOT", "1") != "0":
            try:
                from mathbridge.graphing.integral_plotter import plot_integral

                plot_info = plot_integral(problem, result)
                if plot_info is not None:
                    plot_path = plot_info["image_path"]
            except Exception:
                plot_path = None

    if plot_path is not None:
        lines.append(f"Plot     : {plot_path}")
    lines.append(f"Verified : {verified}")
    return "\n".join(lines)


def _open_image_if_interactive(output_text: str) -> None:
    """Open generated graph PNG automatically when running interactively in a terminal."""
    if not sys.stdin.isatty():
        return
    for line in output_text.splitlines():
        if line.startswith(("Saved    : ", "Plot     : ")):
            path = line.split(": ", 1)[1].strip()
            try:
                if sys.platform == "win32":
                    os.startfile(path)  # type: ignore[attr-defined]
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", path])
            except Exception:
                pass
            break


def main() -> None:
    """Start the interactive terminal loop."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("MathBridge AI — Terminal Math Platform (type 'exit' to quit)")
    print(
        "Examples: x^2 + 5x + 6 = 0  |  diff x^3 * sin(x)  |  integrate x*cos(x)  |  plot sin(x)\n"
    )

    while True:
        try:
            user_input = input("MathBridge > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if not user_input:
            continue

        try:
            rendered = solve_text(user_input)
            print(rendered)
            _open_image_if_interactive(rendered)
        except (ValueError, NotImplementedError) as err:
            print(f"Error: {err}")
        print()


if __name__ == "__main__":
    main()

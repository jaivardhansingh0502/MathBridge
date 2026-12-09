"""Application entry point for MathBridge AI (Terminal Platform v0.1)."""

from mathbridge.classifier.problem_classifier import classify_problem
from mathbridge.parser.expression_parser import parse_math_input
from mathbridge.solver.basic_solver import solve_basic_problem
from mathbridge.steps.step_generator import generate_steps
from mathbridge.verification.verifier import verify_solution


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

    if result.category == "system":
        if not result.answer:
            lines.append("Answer   : No solution")
        else:
            for idx, sol in enumerate(result.answer, start=1):
                pair = ", ".join(f"{var} = {val}" for var, val in sol.items())
                label = "Answer   :" if len(result.answer) == 1 else f"Answer {idx} :"
                lines.append(f"{label} {pair}")
    elif result.category == "equation":
        var = result.extra["variable"]
        roots_text = ", ".join(str(r) for r in result.answer) if result.answer else "No solution"
        lines.append(f"Factored : {result.extra['factored']} = 0")
        lines.append(f"Answer   : {var} = {roots_text}")
    elif result.category == "equality_check":
        lines.append(
            f"Check    : {result.extra['lhs_simplified']} == {result.extra['rhs_simplified']}"
        )
        lines.append(f"Answer   : {result.answer}")
    else:
        lines.append(f"Answer   : {result.answer}")
        if result.extra["expanded"] != result.answer:
            lines.append(f"Expanded : {result.extra['expanded']}")

    lines.append(f"Verified : {verified}")
    return "\n".join(lines)


def main() -> None:
    """Start the interactive terminal loop."""
    print("MathBridge AI — Terminal Math Platform (type 'exit' to quit)")
    print(
        "Examples: 3^2 + 4^2  |  (x + 2)^2  |  x^2 + 5x + 6 = 0  |  xy = 6, x + y = 5\n"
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
            print(solve_text(user_input))
        except ValueError as err:
            print(f"Error: {err}")
        print()


if __name__ == "__main__":
    main()

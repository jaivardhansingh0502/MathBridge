"""Translate LaTeX strings (from Math OCR models) into MathBridge solver commands."""

import re


def _read_braced(text: str, start: int) -> tuple[str, int] | None:
    """Read a balanced '{...}' group starting at text[start], returning (inner, next_idx)."""
    idx = start
    while idx < len(text) and text[idx].isspace():
        idx += 1
    if idx >= len(text) or text[idx] != "{":
        return None
    depth = 1
    pos = idx + 1
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth != 0:
        raise ValueError("Unbalanced curly braces in LaTeX expression.")
    return text[idx + 1 : pos - 1], pos


def _strip_math_delimiters(text: str) -> str:
    """Remove surrounding LaTeX display/inline delimiters and formatting spacing commands."""
    s = text.strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if s.startswith(left) and s.endswith(right) and len(s) >= len(left) + len(right):
            s = s[len(left) : len(s) - len(right)].strip()
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle)\b", "", s)
    s = re.sub(r"\\(?:quad|qquad|left|right)\b", " ", s)
    s = re.sub(r"\\[,;:!]", " ", s)
    s = re.sub(r"\\text\s*\{([^}]*)\}", r" \1 ", s)
    s = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", s)
    return s.strip()


def _replace_matrices(text: str) -> str:
    """Convert LaTeX pmatrix/bmatrix/vmatrix environments into MathBridge matrix syntax."""
    det_vmat = re.compile(
        r"\\begin\s*\{vmatrix\}(.*?)\\end\s*\{vmatrix\}",
        flags=re.DOTALL,
    )
    text = det_vmat.sub(lambda m: "det " + _matrix_body_to_brackets(m.group(1)), text)

    mat_re = re.compile(
        r"\\begin\s*\{(?:b|p|B|small)?matrix\}(.*?)\\end\s*\{(?:b|p|B|small)?matrix\}",
        flags=re.DOTALL,
    )
    return mat_re.sub(lambda m: _matrix_body_to_brackets(m.group(1)), text)


def _matrix_body_to_brackets(body: str) -> str:
    """Convert LaTeX rows ('1 & 2 \\\\ 3 & 4') into '[[1, 2], [3, 4]]'."""
    rows = [r.strip() for r in re.split(r"\\\\", body.strip()) if r.strip()]
    parsed_rows = []
    for row in rows:
        cells = [_translate_inline_expr(c.strip()) for c in row.split("&")]
        parsed_rows.append("[" + ", ".join(cells) + "]")
    return "[" + ", ".join(parsed_rows) + "]"


def _replace_sqrt(text: str) -> str:
    """Convert \\sqrt{x} and \\sqrt[n]{x} into MathBridge sqrt(x) and (x)^(1/n)."""
    out: list[str] = []
    idx = 0
    while idx < len(text):
        if text.startswith(r"\sqrt", idx):
            pos = idx + len(r"\sqrt")
            while pos < len(text) and text[pos].isspace():
                pos += 1
            root_n = None
            if pos < len(text) and text[pos] == "[":
                end_b = text.find("]", pos + 1)
                if end_b == -1:
                    raise ValueError("Unclosed '[' in LaTeX \\sqrt root index.")
                root_n = _translate_inline_expr(text[pos + 1 : end_b])
                pos = end_b + 1
            grp = _read_braced(text, pos)
            if grp is not None:
                inner, next_idx = grp
                inner_tx = _translate_inline_expr(inner)
                if root_n is None:
                    out.append(f"sqrt({inner_tx})")
                else:
                    out.append(f"({inner_tx})^(1/({root_n}))")
                idx = next_idx
                continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _replace_frac(text: str) -> str:
    """Convert \\frac{a}{b} (and Leibniz \\frac{dy}{dx}, \\frac{d}{dx} ...) cleanly."""
    out: list[str] = []
    idx = 0
    while idx < len(text):
        match = re.match(r"\\(?:d|t)?frac(?![a-zA-Z])", text[idx:])
        if match:
            pos = idx + match.end()
            num_grp = _read_braced(text, pos)
            if num_grp is not None:
                num_raw, pos2 = num_grp
                den_grp = _read_braced(text, pos2)
                if den_grp is not None:
                    den_raw, pos3 = den_grp
                    num_s = num_raw.strip()
                    den_s = den_raw.strip()
                    # Detect derivative / partial operators (1st & higher order, braced or unbraced).
                    op_num = re.fullmatch(r"d(?:\^\s*\{?\s*(\d+)\s*\}?)?", num_s)
                    op_den = re.fullmatch(r"d\s*([a-zA-Z])(?:\^\s*\{?\s*(\d+)\s*\}?)?", den_s)
                    if op_num and op_den:
                        n_ord = int(op_num.group(1) or 1)
                        d_ord = int(op_den.group(2) or 1)
                        if n_ord == d_ord:
                            if n_ord == 1:
                                out.append(f"d/d{op_den.group(1)} ")
                            else:
                                out.append(f"d^{n_ord}/d{op_den.group(1)}^{n_ord} ")
                            idx = pos3
                            continue
                    if num_s == r"\partial" and re.fullmatch(r"\\partial\s*[a-zA-Z]", den_s):
                        out.append(f"del/del{den_s[-1]} ")
                        idx = pos3
                        continue
                    ode_num = re.fullmatch(r"d(?:\^\s*\{?\s*(\d+)\s*\}?)?\s*([a-zA-Z])", num_s)
                    if ode_num and op_den:
                        n_ord = int(ode_num.group(1) or 1)
                        d_ord = int(op_den.group(2) or 1)
                        if n_ord == d_ord:
                            dep_v, indep_v = ode_num.group(2), op_den.group(1)
                            if n_ord == 1:
                                out.append(f"d{dep_v}/d{indep_v}")
                            else:
                                out.append(f"d^{n_ord}{dep_v}/d{indep_v}^{n_ord}")
                            idx = pos3
                            continue
                    num_tx = _translate_inline_expr(num_s)
                    den_tx = _translate_inline_expr(den_s)
                    out.append(f"(({num_tx})/({den_tx}))")
                    idx = pos3
                    continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _replace_braced_exponents(text: str) -> str:
    """Convert a^{b} into a^(b) and trig/log powers like \\sin^{2}(x) cleanly."""
    out: list[str] = []
    idx = 0
    while idx < len(text):
        if text[idx] == "^":
            grp = _read_braced(text, idx + 1)
            if grp is not None:
                inner, next_idx = grp
                out.append(f"^({inner})")
                idx = next_idx
                continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _replace_log_base(text: str) -> str:
    """Convert \\log_{b}(x) or \\log_b{x} into log(x, b)."""
    out: list[str] = []
    idx = 0
    while idx < len(text):
        m = re.match(r"\\log\s*_", text[idx:])
        if m:
            pos = idx + m.end()
            base_grp = _read_braced(text, pos)
            if base_grp is not None:
                base_raw, pos2 = base_grp
            else:
                while pos < len(text) and text[pos].isspace():
                    pos += 1
                if pos >= len(text):
                    out.append(text[idx])
                    idx += 1
                    continue
                base_raw, pos2 = text[pos], pos + 1

            while pos2 < len(text) and text[pos2].isspace():
                pos2 += 1
            arg_raw: str | None = None
            pos3 = pos2
            if pos2 < len(text) and text[pos2] == "{":
                arg_grp = _read_braced(text, pos2)
                if arg_grp is not None:
                    arg_raw, pos3 = arg_grp
            elif pos2 < len(text) and text[pos2] == "(":
                depth = 1
                p = pos2 + 1
                while p < len(text) and depth > 0:
                    if text[p] == "(":
                        depth += 1
                    elif text[p] == ")":
                        depth -= 1
                    p += 1
                if depth == 0:
                    arg_raw, pos3 = text[pos2 + 1 : p - 1], p
            else:
                tok_m = re.match(r"[a-zA-Z0-9]+", text[pos2:])
                if tok_m:
                    arg_raw, pos3 = tok_m.group(0), pos2 + tok_m.end()

            if arg_raw is not None:
                out.append(f"log({_translate_inline_expr(arg_raw)}, {_translate_inline_expr(base_raw)})")
                idx = pos3
                continue
        out.append(text[idx])
        idx += 1
    return "".join(out)


def _replace_tokens(text: str) -> str:
    """Replace standard LaTeX operators, functions, constants, and punctuation."""
    s = _replace_log_base(text)
    s = _replace_braced_exponents(s)
    replacements = (
        (r"\\cdot(?![a-zA-Z])", "*"),
        (r"\\times(?![a-zA-Z])", "*"),
        (r"\\div(?![a-zA-Z])", "/"),
        (r"\\infty(?![a-zA-Z])", "oo"),
        (r"\\(alpha|beta|gamma|delta|epsilon|theta|phi|omega|mu|sigma|pi)(?![a-zA-Z])", r"\1"),
        (r"\\lambda(?![a-zA-Z])", "lamda"),
        (r"\\arcsin(?![a-zA-Z])", "asin"),
        (r"\\arccos(?![a-zA-Z])", "acos"),
        (r"\\arctan(?![a-zA-Z])", "atan"),
        (r"\\operatorname\s*\{([^}]*)\}", r"\1"),
        (r"\\(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|ln|log|exp|det)(?![a-zA-Z])", r"\1"),
        (r"\\lvert\s*(.+?)\s*\\rvert", r"abs(\1)"),
        (r"\|([^|]+)\|", r"abs(\1)"),
        (r"\{", "("),
        (r"\}", ")"),
    )
    for pattern, repl in replacements:
        s = re.sub(pattern, repl, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _translate_inline_expr(text: str) -> str:
    """Translate an inline math sub-expression from LaTeX into MathBridge syntax."""
    s = _replace_frac(text)
    s = _replace_sqrt(s)
    return _replace_tokens(s)


def _read_sub_sup(text: str, pos: int) -> tuple[str | None, str | None, int]:
    """Read optional _{lower} and ^{upper} (in either order) starting at text[pos]."""
    lower: str | None = None
    upper: str | None = None
    idx = pos
    for _ in range(2):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        marker = text[idx]
        if marker not in {"_", "^"}:
            break
        grp = _read_braced(text, idx + 1)
        if grp is not None:
            val, idx = grp
        else:
            # Single-character unbraced bound such as \int_0^1.
            next_c = idx + 1
            while next_c < len(text) and text[next_c].isspace():
                next_c += 1
            if next_c >= len(text):
                break
            val, idx = text[next_c], next_c + 1
        if marker == "_":
            lower = val
        else:
            upper = val
    return lower, upper, idx


def _translate_limits(text: str) -> str | None:
    """Translate '\\lim_{x \\to 0} expr' or '\\lim_{x \\to 0^{+}} expr' into limit syntax."""
    m = re.match(r"^\\lim(?![a-zA-Z])", text)
    if not m:
        return None
    sub, _sup, next_idx = _read_sub_sup(text, m.end())
    if sub is None:
        raise ValueError("LaTeX \\lim requires a target variable and point (e.g. '\\lim_{x \\to 0}').")

    target_m = re.match(r"^\s*([a-zA-Z])\s*(?:\\to|\\rightarrow|->)\s*(.+)$", sub)
    if not target_m:
        raise ValueError(f"Could not parse LaTeX limit target: '{sub}'.")
    var_name = target_m.group(1)
    pt_raw = target_m.group(2).strip()

    direction = ""
    if pt_raw.endswith(("^{+}", "^+", "+")) and len(pt_raw) > 1:
        direction = "+"
        pt_raw = re.sub(r"(?:\^\{\+\}|\^\+|\+)$", "", pt_raw).strip()
    elif pt_raw.endswith(("^{-}", "^-", "-")) and len(pt_raw) > 1:
        direction = "-"
        pt_raw = re.sub(r"(?:\^\{-\}|\^-|-)$", "", pt_raw).strip()

    point_tx = _translate_inline_expr(pt_raw)
    body_tx = _translate_inline_expr(text[next_idx:].strip())
    return f"limit {body_tx} as {var_name} -> {point_tx}{direction}"


def _translate_integrals(text: str) -> str | None:
    """Translate single, double, or triple LaTeX integrals (indefinite or definite)."""
    if not re.match(r"^\\i{1,4}nt(?![a-zA-Z])", text):
        return None

    idx = 0
    integral_bounds: list[tuple[str | None, str | None]] = []
    macro_order = 0
    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        m = re.match(r"\\(iiiint|iiint|iint|int)(?![a-zA-Z])", text[idx:])
        if not m:
            break
        kind = m.group(1)
        macro_order += len(kind) - 2  # int->1, iint->2, iiint->3, iiiint->4
        idx += m.end()
        lo, hi, idx = _read_sub_sup(text, idx)
        integral_bounds.append((lo, hi))

    rest = text[idx:].strip()
    diffs: list[str] = []
    while True:
        dm = re.search(r"\bd\s*([a-zA-Z])\s*$", rest)
        if not dm:
            break
        diffs.insert(0, dm.group(1))
        rest = rest[: dm.start()].strip()

    expr_tx = _translate_inline_expr(rest)
    order = max(macro_order, len(integral_bounds), len(diffs), 1)

    if order == 1:
        lo, hi = integral_bounds[0]
        wrt_part = f" wrt {diffs[0]}" if diffs else ""
        if lo is not None and hi is not None:
            return f"integrate {expr_tx} from {_translate_inline_expr(lo)} to {_translate_inline_expr(hi)}{wrt_part}"
        return f"integrate {expr_tx}{wrt_part}"

    prefix = {2: "double integrate", 3: "triple integrate"}.get(order, "multiple integrate")
    # Outer-to-inner integrals match trailing differentials from right to left (d_inner ... d_outer).
    has_bounds = any(lo is not None and hi is not None for lo, hi in integral_bounds)
    if has_bounds and len(integral_bounds) == order:
        var_names = list(reversed(diffs)) if len(diffs) == order else [None] * order
        bound_parts = []
        for var_opt, (lo, hi) in zip(var_names, integral_bounds):
            if lo is None or hi is None:
                raise ValueError("All bounds must be provided in a definite multiple LaTeX integral.")
            lo_tx = _translate_inline_expr(lo)
            hi_tx = _translate_inline_expr(hi)
            if var_opt:
                bound_parts.append(f"{var_opt} = {lo_tx} to {hi_tx}")
            else:
                bound_parts.append(f"{lo_tx} to {hi_tx}")
        return f"{prefix} {expr_tx} from {', '.join(bound_parts)}"

    diff_tail = (" " + " ".join(f"d{v}" for v in diffs)) if diffs else ""
    return f"{prefix} {expr_tx}{diff_tail}"


def _translate_derivatives(text: str) -> str | None:
    """Translate \\frac{d}{dx}(...), \\frac{d^{n}}{dx^{n}}(...), or \\frac{\\partial}{\\partial x}(...)."""
    m = re.match(
        r"^\\frac\s*\{d(?:\^\s*\{?\s*(\d+)\s*\}?)?\}\s*\{d\s*([a-zA-Z])(?:\^\s*\{?\s*(\d+)\s*\}?)?\}\s*(.+)$",
        text,
    )
    if m and "=" not in m.group(4):
        n_ord = int(m.group(1) or 1)
        d_ord = int(m.group(3) or 1)
        if n_ord == d_ord:
            body_tx = _translate_inline_expr(m.group(4))
            if n_ord == 1:
                return f"diff {body_tx} wrt {m.group(2)}"
            return f"d^{n_ord}/d{m.group(2)}^{n_ord} {body_tx}"

    p_frac = re.match(r"^\\frac\b", text)
    if p_frac:
        num_grp = _read_braced(text, p_frac.end())
        if num_grp is not None:
            num_raw, pos2 = num_grp
            den_grp = _read_braced(text, pos2)
            if den_grp is not None:
                den_raw, pos3 = den_grp
                rest_body = text[pos3:].strip()
                num_m = re.fullmatch(r"\\partial(?:\^\s*\{?\s*(\d+)\s*\}?)?", num_raw.strip())
                if num_m and rest_body and "=" not in rest_body and r"\partial" in den_raw:
                    den_tokens = re.findall(r"\\partial\s*([a-zA-Z])(?:\^\s*\{?\s*(\d+)\s*\}?)?", den_raw)
                    if den_tokens:
                        vars_seq: list[str] = []
                        for var_name, pow_str in reversed(den_tokens):
                            vars_seq.extend([var_name] * int(pow_str or 1))
                        return f"partial {_translate_inline_expr(rest_body)} wrt {', '.join(vars_seq)}"
    return None


def _finalize_translated(result: str) -> str:
    """Reject any leftover unrecognized LaTeX backslash commands cleanly."""
    leftover = re.search(r"\\[a-zA-Z]+", result)
    if leftover:
        raise ValueError(f"Unsupported LaTeX command: '{leftover.group(0)}'.")
    return result


def latex_to_mathbridge(latex: str) -> str:
    """Translate a LaTeX math string into input accepted by parse_math_input()."""
    if not latex or not latex.strip():
        raise ValueError("Empty LaTeX input — could not recognize handwriting.")

    cleaned = _strip_math_delimiters(latex)
    if not cleaned:
        raise ValueError("Empty LaTeX input — could not recognize handwriting.")

    # Matrices (e.g., \det \begin{pmatrix} ... \end{pmatrix} or \begin{bmatrix} ... \end{bmatrix}).
    if r"\begin{" in cleaned:
        replaced = _replace_matrices(cleaned)
        return _finalize_translated(_translate_inline_expr(replaced))

    lim_out = _translate_limits(cleaned)
    if lim_out is not None:
        return _finalize_translated(lim_out)

    int_out = _translate_integrals(cleaned)
    if int_out is not None:
        return _finalize_translated(int_out)

    deriv_out = _translate_derivatives(cleaned)
    if deriv_out is not None:
        return _finalize_translated(deriv_out)

    return _finalize_translated(_translate_inline_expr(cleaned))

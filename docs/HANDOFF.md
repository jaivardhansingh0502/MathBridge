# MathBridge AI — Partner Handoff Guide (macOS / Apple M1)

This guide summarizes what is already built and verified in **MathBridge AI**, plus the exact Python entry points ready for **Milestone 2 (OCR Model)**, **Milestone 4 (FastAPI)**, and **Milestone 5–6 (iPad & Apple Notes Shortcuts)**.

---

## 1. Quick Setup on macOS (M1)

```bash
git clone https://github.com/jaivardhansingh0502/MathBridge.git
cd MathBridge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
```

Dependencies in `requirements.txt`: `sympy>=1.14`, `pytest>=9.0`, `matplotlib>=3.10`, `opencv-python>=4.10`, `pillow>=11.0`.

---

## 2. Ready-to-Use Python Interfaces

| Stage | Module / Symbol | Signature / Input | Returns / Behavior |
| :--- | :--- | :--- | :--- |
| **1. Image Cleanup** | `mathbridge.preprocessing.clean_math_image` | `(image_path, output_path=None, padding=24)` | Auto-composites RGBA onto white, auto-inverts Dark Mode screenshots, adaptive thresholds, removes corner noise dots, crops & pads → `CleanImageResult` |
| **2. OCR Plug-in Slot** | `mathbridge/recognition/` *(to add)* | Raw or cleaned image → LaTeX string | Plug in lightweight OCR (e.g. ONNX math OCR / `rapid-latex-ocr` / VLM) returning a LaTeX string |
| **3. LaTeX → Solver** | `mathbridge.recognition.latex_to_mathbridge` | `latex: str` | Translates fractions, roots, integrals (1D/2D/3D), derivatives, limits, matrices, ODEs, logs, `\|...\|` & Greek letters into solver input; raises `ValueError` on empty/unsupported LaTeX |
| **4. Solver Pipeline** | `mathbridge.parser.parse_math_input`, `classify_problem`, `solve_basic_problem`, `generate_steps`, `verify_solution` | Solver command string | Returns structured `SolveResult`, `StepExplanation`, and `bool` verification (`True`/`False`) |
| **5. Formatted Output / CLI** | `mathbridge.main.solve_text` | `user_input: str` | Full human-readable steps, answer, auto-generated integral plot path (when enabled), and verification |
| **6. Plotting** | `mathbridge.graphing.plot_expressions`, `plot_surface_3d`, `plot_integral` | SymPy exprs + bounds (`MATHBRIDGE_GRAPH_DIR`) | Renders 150-dpi PNGs cleanly using Matplotlib `Agg` backend (safe for headless FastAPI servers) |

---

## 3. Useful Environment Variables

- `MATHBRIDGE_GRAPH_DIR`: Directory where generated plot PNGs are saved (defaults to `graphs/`).
- `MATHBRIDGE_AUTO_PLOT`: Set to `"0"` inside `solve_text()` if you only want text steps/answers without generating integral PNG files (`"1"` by default).

---

## 4. Suggested Next Steps for Mac / iPad Integration

1. **Milestone 2.3 (OCR Engine):** Add `mathbridge/recognition/ocr_engine.py` converting `CleanImageResult.image` (or `output_path`) into a LaTeX string, then pipe through `latex_to_mathbridge(...)`.
2. **Milestone 3–4 (FastAPI Backend):** Add `mathbridge/api/app.py` with:
   - `POST /solve` (`{"query": "..."}`) calling `parse_math_input → classify_problem → solve_basic_problem → generate_steps → verify_solution`
   - `POST /solve-image` (uploaded PNG/JPEG from iPad) calling `clean_math_image → OCR → latex_to_mathbridge → solver`
3. **Milestone 5 (Apple Notes Shortcut):** Crop handwritten Apple Pencil math on iPad → Share Sheet Shortcut → `Get Contents of URL` (`POST /solve-image`) → Copy formatted solution/steps to clipboard or Quick Look PNG graph.

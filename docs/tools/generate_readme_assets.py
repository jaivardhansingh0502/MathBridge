"""Generate the README documentation assets in docs/assets/.

Writes six SVG files: mathbridge-hero.svg, mathbridge-mark.svg, engineering-dashboard.svg,
architecture-current.svg, architecture-safe-parser.svg and architecture-target.svg.

Requirements: Python 3.9 or newer, standard library only (no third-party packages).

Usage, from the repository root:

    python docs/tools/generate_readme_assets.py            # regenerate docs/assets/*.svg
    python docs/tools/generate_readme_assets.py --check    # verify docs/assets/ is up to date
    python docs/tools/generate_readme_assets.py --out DIR  # write to another folder

The dashboard figures are fixed values from the verified baseline (merged commit cf4fc0a,
full regression run 19 Dec 2026). Update BASELINE, PARSER and the per-file counts below only
after a new verified full run; the assertions keep the totals consistent.
"""
import argparse
import filecmp
import math
import os
import sys
import tempfile
from pathlib import Path

ASSET_NAMES = (
    "mathbridge-hero.svg", "mathbridge-mark.svg", "engineering-dashboard.svg",
    "architecture-current.svg", "architecture-safe-parser.svg", "architecture-target.svg",
)
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"  # docs/assets, relative to this file

_args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_args.add_argument("--out", type=Path, default=ASSETS_DIR, help="output folder (default: docs/assets)")
_args.add_argument("--check", action="store_true", help="regenerate into a temporary folder and compare with docs/assets")
ARGS = _args.parse_args()
_TMP = tempfile.TemporaryDirectory() if ARGS.check else None
OUT = Path(_TMP.name) if ARGS.check else ARGS.out
OUT.mkdir(parents=True, exist_ok=True)

OBS, NAVY, PANEL = "#080D16", "#0B1526", "#0F1D33"
BLUE, CYAN, OFF, SLATE, DIM, LINE = "#60A5FA", "#22D3EE", "#F8FAFC", "#94A3B8", "#CBD5E1", "#1E2A3D"
BASE_C, PARSER_C = "#2563EB", "#0EA5C6"  # data pair validated on #0B1526 (dataviz validator)
SANS = "'Inter','SF Pro Display','Segoe UI','Helvetica Neue',Arial,sans-serif"
MONO = "'JetBrains Mono','SF Mono',Menlo,Consolas,'Liberation Mono',monospace"


def f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


def path(points):
    return "M" + " L".join(f"{f(x)} {f(y)}" for x, y in points)


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write(name, body):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(body)


CABLE_GRAD = f"""<linearGradient id="mbCable" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="{BLUE}"/><stop offset="1" stop-color="{CYAN}"/></linearGradient>"""


def card(w, h, fill=None):
    fill = fill or NAVY
    return (f'<rect width="{w}" height="{h}" rx="20" fill="{fill}"/>'
            f'<rect x="0.75" y="0.75" width="{w-1.5}" height="{h-1.5}" rx="19.5" fill="none" stroke="{LINE}" stroke-width="1.5"/>')


# ------------------------------------------------------------------ monogram
def monogram(x, y, s, tile=True):
    """An M drawn as two bridge pylons joined by two cable spans over a deck."""
    k = s / 96
    P = lambda px, py: (x + px * k, y + py * k)
    left, right, top, base, mid = 24, 72, 23, 72, 56
    sag = 1.6

    def cy(u):
        if u <= 48:
            t = (u - left) / (48 - left); y0, y1 = top, mid
        else:
            t = (u - 48) / (right - 48); y0, y1 = mid, top
        return y0 + (y1 - y0) * t + sag * 4 * t * (1 - t)

    cable = path([P(left + (right - left) * i / 80, cy(left + (right - left) * i / 80)) for i in range(81)])
    hang = "".join(
        f'<line x1="{f(P(u, cy(u))[0])}" y1="{f(P(u, cy(u))[1])}" x2="{f(P(u, base)[0])}" y2="{f(P(u, base)[1])}"/>'
        for u in (32, 40, 56, 64))
    sw = 3.6 * k
    out = ['<g fill="none" stroke-linecap="round" stroke-linejoin="round">']
    if tile:
        out.append(f'<rect x="{f(x+1)}" y="{f(y+1)}" width="{f(s-2)}" height="{f(s-2)}" rx="{f(20*k)}" fill="{PANEL}" stroke="#24406A" stroke-width="{f(max(1.2*k,1))}"/>')
    out.append(f'<g stroke="{SLATE}" stroke-opacity="0.5" stroke-width="{f(1.4*k)}">{hang}</g>')
    for u in (left, right):
        a, b = P(u, base), P(u, top - 1)
        out.append(f'<path d="M{f(a[0])} {f(a[1])} L{f(b[0])} {f(b[1])}" stroke="{OFF}" stroke-width="{f(sw)}"/>')
    out.append(f'<path d="{cable}" stroke="url(#mbCable)" stroke-width="{f(sw)}"/>')
    a, b = P(16, base), P(80, base)
    out.append(f'<path d="M{f(a[0])} {f(a[1])} L{f(b[0])} {f(b[1])}" stroke="{BLUE}" stroke-width="{f(2.6*k)}"/>')
    c = P(48, mid)
    out.append(f'<circle cx="{f(c[0])}" cy="{f(c[1])}" r="{f(4.2*k)}" fill="{CYAN}" stroke="none"/>')
    out.append("</g>")
    return "".join(out)


write("mathbridge-mark.svg", f"""<svg xmlns="http://www.w3.org/2000/svg" width="96" height="96" viewBox="0 0 96 96" role="img" aria-labelledby="t">
<title id="t">MathBridge AI monogram: an M drawn as two bridge pylons joined by two cable spans over a deck</title>
<defs>{CABLE_GRAD}</defs>
{monogram(0, 0, 96)}
</svg>
""")

# ------------------------------------------------------------------ hero
W, H = 1280, 420
px0, px1, py0, py1 = 742, 1232, 52, 372
ox, oy = 772, 330
sx, sy = 64.0, 64.0
X = lambda u: ox + u * sx
Y = lambda v: oy - v * sy

grid = []
u = 0.0
while X(u) <= px1:
    grid.append(f'<line x1="{f(X(u))}" y1="{py0}" x2="{f(X(u))}" y2="{py1}"/>'); u += 0.5
v = -0.5
while Y(v) >= py0:
    if Y(v) <= py1:
        grid.append(f'<line x1="{px0}" y1="{f(Y(v))}" x2="{px1}" y2="{f(Y(v))}"/>')
    v += 0.5

a_c, m = 2.7, 3.6
span = (0.6, 6.6)
top_y = 3.9
b_c = top_y - a_c * math.cosh((span[1] - m) / a_c)
cab = lambda u: a_c * math.cosh((u - m) / a_c) + b_c
deck = 0.75
N = 160
cable_pts = [(X(span[0] + (span[1] - span[0]) * i / N), Y(cab(span[0] + (span[1] - span[0]) * i / N))) for i in range(N + 1)]
n = 18
dx = (span[1] - span[0]) / n
cells, hangers = [], []
for i in range(n):
    mid = span[0] + (i + 0.5) * dx
    h = cab(mid)
    cells.append(f'<rect x="{f(X(span[0] + i*dx) + 1.5)}" y="{f(Y(h))}" width="{f(dx*sx - 3)}" height="{f(Y(deck) - Y(h))}"/>')
    hangers.append(f'<line x1="{f(X(mid))}" y1="{f(Y(h))}" x2="{f(X(mid))}" y2="{f(Y(deck))}"/>')
T2 = lambda u: cab(m) + (u - m) ** 2 / (2 * a_c)
t2_pts = [(X(1.0 + 5.2 * i / 100), Y(T2(1.0 + 5.2 * i / 100))) for i in range(101)]
vx, vy = X(m), Y(cab(m))

hero = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">
<title id="title">MathBridge AI — From Mathematical Notation to Verified Computation.</title>
<desc id="desc">The MathBridge monogram and wordmark with the tagline. On the right, a coordinate grid with a catenary drawn as a bridge cable between two pylons; its vertical hangers form a midpoint Riemann sum of the area above the deck, and a dashed curve shows the second-order Taylor polynomial at the vertex.</desc>
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{OBS}"/><stop offset="1" stop-color="{NAVY}"/></linearGradient>
  {CABLE_GRAD}
  <linearGradient id="cell" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{BLUE}" stop-opacity="0.20"/><stop offset="1" stop-color="{BLUE}" stop-opacity="0.03"/></linearGradient>
  <clipPath id="panel"><rect x="{px0}" y="{py0}" width="{px1-px0}" height="{py1-py0}"/></clipPath>
</defs>
{card(W, H, "url(#bg)")}

<g clip-path="url(#panel)">
  <g stroke="{SLATE}" stroke-opacity="0.09" stroke-width="1">{''.join(grid)}</g>
  <g fill="url(#cell)">{''.join(cells)}</g>
  <g stroke="{SLATE}" stroke-opacity="0.5" stroke-width="1">{''.join(hangers)}</g>
  <path d="{path(t2_pts)}" fill="none" stroke="{DIM}" stroke-opacity="0.75" stroke-width="1.4" stroke-dasharray="5 6"/>
</g>
<g stroke="{SLATE}" stroke-opacity="0.65" stroke-width="1.3" fill="none">
  <path d="M{px0} {oy} L{px1} {oy}"/><path d="M{ox} {py1} L{ox} {py0}"/>
  <path d="M{px1-7} {oy-4.5} L{px1} {oy} L{px1-7} {oy+4.5}"/><path d="M{ox-4.5} {py0+7} L{ox} {py0} L{ox+4.5} {py0+7}"/>
</g>
<path d="M{f(X(span[0])-10)} {f(Y(deck))} L{f(X(span[1])+10)} {f(Y(deck))}" stroke="{BLUE}" stroke-width="2.6" stroke-linecap="round"/>
<g stroke="{OFF}" stroke-width="3.2" stroke-linecap="round">
  <path d="M{f(X(span[0]))} {f(Y(0))} L{f(X(span[0]))} {f(Y(top_y)-8)}"/><path d="M{f(X(span[1]))} {f(Y(0))} L{f(X(span[1]))} {f(Y(top_y)-8)}"/>
</g>
<path d="{path(cable_pts)}" fill="none" stroke="url(#mbCable)" stroke-width="3.2" stroke-linecap="round"/>
<circle cx="{f(vx)}" cy="{f(vy)}" r="5.5" fill="{CYAN}"/>
<circle cx="{f(vx)}" cy="{f(vy)}" r="11" fill="none" stroke="{CYAN}" stroke-opacity="0.35"/>
<g font-family="{MONO}" font-size="15">
  <text x="{f(X(m))}" y="{f(Y(top_y)+2)}" text-anchor="middle" fill="{OFF}">y = a·cosh((x − m)/a) + b</text>
  <text x="{f(X(m))}" y="{f(Y(top_y)+26)}" text-anchor="middle" fill="{BLUE}">∫ₐᵇ (y − d) dx ≈ Σ (yᵢ − d)·Δx</text>
  <g fill="{SLATE}" font-size="14">
    <text x="{f(X(span[0]))}" y="{oy+22}" text-anchor="middle">a</text>
    <text x="{f(X(span[1]))}" y="{oy+22}" text-anchor="middle">b</text>
    <text x="{f(vx)}" y="{f(vy+30)}" text-anchor="middle">T₂ at the vertex</text>
    <text x="{px1-2}" y="{oy+22}" text-anchor="end">x</text>
    <text x="{ox+10}" y="{py0+14}">y</text>
  </g>
</g>

{monogram(64, 64, 84)}
<g font-family="{SANS}">
  <text x="62" y="236" font-size="64" font-weight="800" letter-spacing="4" fill="{OFF}">MATHBRIDGE<tspan fill="{BLUE}" dx="18">AI</tspan></text>
  <rect x="66" y="258" width="64" height="4" rx="2" fill="{CYAN}"/>
  <text x="64" y="306" font-size="27" font-weight="600" fill="{OFF}">From Mathematical Notation to Verified Computation.</text>
</g>
<g font-family="{MONO}" font-size="17" fill="{SLATE}">
  <text x="64" y="356">parse <tspan fill="{BLUE}">→</tspan> classify <tspan fill="{BLUE}">→</tspan> solve <tspan fill="{BLUE}">→</tspan> explain <tspan fill="{CYAN}">→</tspan> <tspan fill="{CYAN}" font-weight="700">verify</tspan></text>
</g>
</svg>
"""
write("mathbridge-hero.svg", hero)

# ------------------------------------------------------------------ dashboard
BASELINE, PARSER = 2812, 3363
TOTAL = BASELINE + PARSER
assert TOTAL == 6175 and round(PARSER / BASELINE * 100, 1) == 119.6
files = [("golden corpus", 1592), ("multiple integrals", 356), ("matrices", 356), ("LaTeX wrapper", 337),
         ("grammar", 200), ("ODEs", 170), ("command layer", 154), ("security", 75),
         ("hardening", 51), ("limits", 46), ("decimal zero", 26)]
assert sum(c for _, c in files) == PARSER

DW, DH = 1280, 700
d = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="{DW}" height="{DH}" viewBox="0 0 {DW} {DH}" role="img" aria-labelledby="dt dd">
<title id="dt">MathBridge engineering dashboard, verified baseline: merged commit cf4fc0a, 19 December 2026</title>
<desc id="dd">Five figures: 6,175 passing automated tests; 2,812 original application tests; 3,363 additional parser tests; 356 multiple-integral parser tests; 119.6 percent test-suite growth. A stacked bar shows the current suite as the unchanged 2,812 baseline plus 3,363 parser tests. A second chart lists parser tests by file: golden corpus 1,592; multiple integrals 356; matrices 356; LaTeX wrapper 337; grammar 200; ODEs 170; command layer 154; security 75; hardening 51; limits 46; decimal zero 26. Test counts are not a measure of mathematical accuracy, code coverage or production reliability.</desc>
{card(DW, DH)}
<g font-family="{SANS}">
<text x="48" y="62" font-size="24" font-weight="700" fill="{OFF}">Engineering dashboard</text>
<text x="{DW-48}" y="62" font-size="15" fill="{SLATE}" text-anchor="end">verified baseline <tspan font-family="{MONO}" fill="{BLUE}">cf4fc0a</tspan> · full regression run 19 Dec 2026 · 0 failures</text>
"""]
tiles = [("6,175", "passing automated tests", OFF), ("2,812", "original application tests", OFF),
         ("+3,363", "safe-parser tests", OFF), ("356", "multiple-integral parser tests", OFF),
         ("+119.6%", "growth over baseline", CYAN)]
tw, tg, tx0, ty0, th = 220, 21, 48, 92, 128
for i, (num, lab, col) in enumerate(tiles):
    x = tx0 + i * (tw + tg)
    d.append(f'<rect x="{x}" y="{ty0}" width="{tw}" height="{th}" rx="12" fill="{OBS}" stroke="{LINE}"/>')
    sw_col = BASE_C if i == 1 else PARSER_C if i in (2, 3) else None
    if sw_col:
        d.append(f'<rect x="{x+20}" y="{ty0+24}" width="10" height="10" rx="2.5" fill="{sw_col}"/>')
    d.append(f'<text x="{x+20}" y="{ty0+78}" font-size="44" font-weight="700" fill="{col}" letter-spacing="-0.5">{num}</text>')
    d.append(f'<text x="{x+20}" y="{ty0+106}" font-size="14.5" fill="{SLATE}">{esc(lab)}</text>')

# composition chart
cx0, cw = 48, 560
sc = cw / 6500
d.append(f'<text x="{cx0}" y="282" font-size="16" font-weight="600" fill="{OFF}">Suite composition</text>')
for t in range(0, 6501, 1000):
    x = cx0 + t * sc
    d.append(f'<line x1="{f(x)}" y1="300" x2="{f(x)}" y2="486" stroke="{SLATE}" stroke-opacity="0.13"/>')
    d.append(f'<text x="{f(x)}" y="508" font-size="13" fill="{SLATE}" text-anchor="middle">{t:,}</text>')
d.append(f'<text x="{cx0}" y="326" font-size="14.5" fill="{DIM}">Original baseline</text>')
d.append(f'<rect x="{cx0}" y="338" width="{f(BASELINE*sc)}" height="40" rx="4" fill="{BASE_C}"/>')
d.append(f'<text x="{f(cx0+BASELINE*sc+12)}" y="364" font-size="17" font-weight="700" fill="{OFF}">2,812</text>')
d.append(f'<text x="{cx0}" y="414" font-size="14.5" fill="{DIM}">Current suite</text>')
d.append(f'<rect x="{cx0}" y="426" width="{f(BASELINE*sc-1)}" height="40" rx="4" fill="{BASE_C}"/>')
d.append(f'<rect x="{f(cx0+BASELINE*sc+1)}" y="426" width="{f(PARSER*sc-1)}" height="40" rx="4" fill="{PARSER_C}"/>')
d.append(f'<text x="{f(cx0+BASELINE*sc/2)}" y="451" font-size="14" fill="{OFF}" text-anchor="middle">2,812 baseline</text>')
d.append(f'<text x="{f(cx0+BASELINE*sc+PARSER*sc/2)}" y="451" font-size="14" font-weight="700" fill="{OBS}" text-anchor="middle">+3,363 parser</text>')
d.append(f'<text x="{f(cx0+TOTAL*sc+12)}" y="452" font-size="17" font-weight="700" fill="{OFF}">6,175</text>')
d.append(f'<line x1="{cx0}" y1="300" x2="{cx0}" y2="486" stroke="{SLATE}" stroke-opacity="0.6"/>')
d.append(f'<rect x="{cx0}" y="536" width="12" height="12" rx="3" fill="{BASE_C}"/><text x="{cx0+20}" y="547" font-size="14" fill="{SLATE}">Original application regression tests</text>')
d.append(f'<rect x="{cx0+300}" y="536" width="12" height="12" rx="3" fill="{PARSER_C}"/><text x="{cx0+320}" y="547" font-size="14" fill="{SLATE}">Standalone safe-parser tests</text>')

# per-file chart
rx, rlab, rw = 712, 862, 300
rs = rw / 1600
d.append(f'<text x="{rx}" y="282" font-size="16" font-weight="600" fill="{OFF}">Parser tests by file <tspan font-weight="400" fill="{SLATE}" font-size="14">tests/test_parser_*.py</tspan></text>')
r0, rh = 300, 25
for i, (name, c) in enumerate(files):
    y = r0 + i * rh
    hl = name == "multiple integrals"
    bold = ' font-weight="700"' if hl else ""
    d.append(f'<text x="{rlab-12}" y="{y+15}" font-size="14" fill="{OFF if hl else SLATE}" text-anchor="end"{bold}>{name}</text>')
    d.append(f'<rect x="{rlab}" y="{y+3}" width="{f(c*rs)}" height="16" rx="3" fill="{PARSER_C}"/>')
    d.append(f'<text x="{f(rlab+c*rs+9)}" y="{y+16}" font-size="14" fill="{OFF}"{bold}>{c:,}</text>')
d.append(f'<line x1="{rlab}" y1="{r0}" x2="{rlab}" y2="{r0+len(files)*rh}" stroke="{SLATE}" stroke-opacity="0.6"/>')
d.append(f'<line x1="48" y1="610" x2="{DW-48}" y2="610" stroke="{LINE}"/>')
d.append(f'<text x="48" y="642" font-size="14" fill="{SLATE}">Counts of collected pytest cases. Test growth measures the size of the regression suite; it is not mathematical accuracy, code coverage or production reliability.</text>')
d.append(f'<text x="48" y="666" font-size="14" fill="{SLATE}">Reproduce with <tspan font-family="{MONO}" fill="{DIM}">python -m pytest --collect-only -q</tspan></text>')
d.append("</g></svg>\n")
write("engineering-dashboard.svg", "\n".join(d))

# ------------------------------------------------------------------ diagram kit
STYLE = {
    "built": dict(fill=PANEL, stroke=BLUE, dash="", title=OFF, tag="BUILT", tagc=BLUE),
    "standalone": dict(fill=OBS, stroke=CYAN, dash="", title=OFF, tag="STANDALONE", tagc=CYAN),
    "planned": dict(fill=OBS, stroke=SLATE, dash=' stroke-dasharray="7 5"', title=DIM, tag="PLANNED", tagc=SLATE),
    "io": dict(fill="#121C2C", stroke="#3B4A61", dash="", title=OFF, tag="", tagc=SLATE),
}


def box(x, y, w, h, title, sub, kind, tag=True):
    s = STYLE[kind]
    out = [f'<rect x="{f(x)}" y="{f(y)}" width="{f(w)}" height="{f(h)}" rx="12" fill="{s["fill"]}" stroke="{s["stroke"]}" stroke-width="2"{s["dash"]}/>']
    cx = x + w / 2
    if tag and s["tag"]:
        out.append(f'<text x="{f(cx)}" y="{f(y+22)}" font-size="11.5" font-weight="700" letter-spacing="1.6" fill="{s["tagc"]}" text-anchor="middle">{s["tag"]}</text>')
        ty = y + h / 2 + 10
    else:
        ty = y + h / 2 + (2 if sub else 8)
    out.append(f'<text x="{f(cx)}" y="{f(ty)}" font-size="20" font-weight="700" fill="{s["title"]}" text-anchor="middle">{esc(title)}</text>')
    if sub:
        out.append(f'<text x="{f(cx)}" y="{f(ty+23)}" font-size="14.5" fill="{SLATE}" text-anchor="middle">{esc(sub)}</text>')
    return "".join(out)


def arrow(pts, dashed=False, color=None):
    color = color or "#7C8CA3"
    da = ' stroke-dasharray="5 5"' if dashed else ""
    return f'<path d="{path(pts)}" fill="none" stroke="{color}" stroke-width="2"{da} marker-end="url(#ah)"/>'


def diagram(name, w, h, title, subtitle, body, legend=("built", "standalone", "planned"), desc=""):
    leg = []
    lx = w - 40
    items = list(reversed(legend))
    for k in items:
        s = STYLE[k]
        label = {"built": "built, in the app", "standalone": "built, standalone", "planned": "planned"}[k]
        tw = len(label) * 7.6 + 30
        lx -= tw
        leg.append(f'<rect x="{f(lx)}" y="44" width="18" height="12" rx="3" fill="{s["fill"]}" stroke="{s["stroke"]}" stroke-width="2"{s["dash"].replace("7 5","4 3")}/>'
                   f'<text x="{f(lx+25)}" y="55" font-size="14" fill="{SLATE}">{label}</text>')
        lx -= 14
    write(name, f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t d">
<title id="t">{esc(title)}</title>
<desc id="d">{esc(desc)}</desc>
<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#7C8CA3"/></marker></defs>
{card(w, h)}
<g font-family="{SANS}">
<text x="40" y="56" font-size="23" font-weight="700" fill="{OFF}">{esc(title)}</text>
<text x="40" y="84" font-size="15.5" fill="{SLATE}">{esc(subtitle)}</text>
{''.join(leg)}
{body}
</g>
</svg>
""")


# ------------------------------------------------------------------ A: current application
bw, gap, x0 = 200, 40, 40
col = lambda i: x0 + i * (bw + gap)
r1, r2, bh = 124, 294, 100
A = []
A.append(box(col(0), r1, bw, bh, "Typed command", "interactive CLI", "io"))
A.append(box(col(1), r1, bw, bh, "Legacy parser", "parse_expr-based", "built"))
A.append(box(col(2), r1, bw, bh, "Classifier", "problem type", "built"))
A.append(box(col(3), r1, bw, bh, "SymPy solver", "symbolic engine", "built"))
A.append(box(col(4), r1, bw, bh, "Graphing", "PNG via Matplotlib", "built"))
A.append(box(col(3), r2, bw, bh, "Step generator", "rule-named steps", "built"))
A.append(box(col(2), r2, bw, bh, "Verifier", "per-type checks", "built"))
A.append(box(col(1), r2, bw, bh, "Result", "steps · answer · check", "io"))
mid1, mid2 = r1 + bh / 2, r2 + bh / 2
for i in range(4):
    A.append(arrow([(col(i) + bw + 3, mid1), (col(i + 1) - 5, mid1)]))
A.append(arrow([(col(3) + bw / 2, r1 + bh + 3), (col(3) + bw / 2, r2 - 5)]))
A.append(arrow([(col(3) - 3, mid2), (col(2) + bw + 5, mid2)]))
A.append(arrow([(col(2) - 3, mid2), (col(1) + bw + 5, mid2)]))
# library strip
A.append(f'<rect x="{col(0)}" y="440" width="{col(4)+bw-col(0)}" height="56" rx="12" fill="none" stroke="#3B4A61" stroke-width="1.5" stroke-dasharray="6 5"/>')
A.append(f'<text x="{col(0)+22}" y="474" font-size="15.5" fill="{SLATE}"><tspan font-weight="700" fill="{DIM}">Library modules, not in the command loop:</tspan>  OpenCV image preprocessing · LaTeX → command translator</text>')
diagram("architecture-current.svg", 1200, 530, "A · Current symbolic application",
        "What runs today when a command is typed (mathbridge/main.py → solve_text)", "".join(A), legend=("built",),
        desc="Typed command, then legacy parser, classifier and SymPy solver. The solver feeds graphing (PNG output) and the step generator; steps go to the verifier and then the result. OpenCV preprocessing and the LaTeX translator exist as library modules outside the command loop.")

# ------------------------------------------------------------------ B: safe parser
B = []
bw6, g6, x6 = 168, 26, 40
c6 = lambda i: x6 + i * (bw6 + g6)
rb1, rb2 = 124, 300
B.append(box(col(0), rb1, bw, bh, "LaTeX input", "", "io"))
B.append(box(col(1), rb1, bw, bh, "LaTeX guard", "check · translate · verify", "standalone"))
B.append(box(col(2), rb1, bw, bh, "Entry points", "one per input type", "standalone"))
B.append(box(col(3), rb1, bw, bh, "Text input", "", "io"))
B.append(arrow([(col(0) + bw + 3, rb1 + bh / 2), (col(1) - 5, rb1 + bh / 2)]))
B.append(arrow([(col(1) + bw + 3, rb1 + bh / 2), (col(2) - 5, rb1 + bh / 2)]))
B.append(arrow([(col(3) - 3, rb1 + bh / 2), (col(2) + bw + 5, rb1 + bh / 2)]))
core = [("Tokenizer", "allowlist only"), ("Pratt grammar", "depth-limited"), ("Immutable AST", "frozen nodes"),
        ("Static guards", "size estimates"), ("Builder", "explicit SymPy")]
B.append(f'<rect x="{c6(0)-14}" y="{rb2-34}" width="{c6(4)+bw6-c6(0)+28}" height="{bh+56}" rx="16" fill="{OBS}" fill-opacity="0.55" stroke="{LINE}" stroke-width="1.5"/>')
B.append(f'<text x="{c6(4)+bw6}" y="{rb2-12}" font-size="13" font-weight="700" letter-spacing="1.6" fill="{CYAN}" text-anchor="end">CORE PIPELINE · EVERY ROUTE</text>')
for i, (t, s) in enumerate(core):
    B.append(box(c6(i), rb2, bw6, bh, t, s, "standalone", tag=False))
    if i:
        B.append(arrow([(c6(i - 1) + bw6 + 3, rb2 + bh / 2), (c6(i) - 5, rb2 + bh / 2)]))
B.append(box(c6(5) + 14, rb2, bw6 - 14, bh, "Result", "typed object", "io"))
B.append(arrow([(c6(4) + bw6 + 3, rb2 + bh / 2), (c6(5) + 9, rb2 + bh / 2)]))
# entry -> tokenizer elbow (between rows)
ex = col(2) + bw / 2
B.append(arrow([(ex, rb1 + bh + 3), (ex, 246), (c6(0) + bw6 / 2, 246), (c6(0) + bw6 / 2, rb2 - 5)]))
# rejection rail
rail_y = 470
B.append(f'<rect x="{c6(0)-14}" y="{rail_y}" width="{c6(4)+bw6-c6(0)+28}" height="50" rx="12" fill="none" stroke="{SLATE}" stroke-width="1.6" stroke-dasharray="6 5"/>')
B.append(f'<text x="{c6(0)+8}" y="{rail_y+31}" font-size="15.5" fill="{DIM}"><tspan font-weight="700">Typed rejection</tspan><tspan fill="{SLATE}">  ·  MathSyntaxError · AmbiguousNotationError · LimitExceededError · UndefinedExpressionError</tspan></text>')
for i in range(5):
    xx = c6(i) + bw6 / 2
    B.append(f'<path d="M{f(xx)} {rb2+bh+4} L{f(xx)} {rail_y-4}" stroke="{SLATE}" stroke-width="1.6" stroke-dasharray="4 4"/>')
B.append(f'<text x="40" y="560" font-size="15" fill="{SLATE}">The caller picks one entry point; the LaTeX guard routes each input to exactly one. There is no fallback to the legacy parser.</text>')
diagram("architecture-safe-parser.svg", 1200, 590, "B · Standalone safe mathematical parser",
        "Implemented and tested in mathbridge/parser/; not yet called by the application", "".join(B), legend=("standalone",),
        desc="LaTeX input passes the LaTeX guard (raw checks, translation, cross-check) into the entry points for commands, ODEs and matrices; text input goes directly to one entry point chosen by the caller. Every route runs the core pipeline: tokenizer, Pratt grammar, immutable AST, static guards and builder, producing a typed result. Any stage can reject the input with a typed error. There is no fallback to the legacy parser.")

# ------------------------------------------------------------------ C: target system
C = []
zw, zg, zx = 196, 36, 40
zc = lambda i: zx + i * (zw + zg)
zones = ["DEVICE", "SERVICE", "RECOGNITION", "REASONING", "EXPLANATION"]
rows = [140, 262, 384, 506]
ch = 92
for i, zname in enumerate(zones):
    C.append(f'<rect x="{zc(i)-12}" y="104" width="{zw+24}" height="508" rx="16" fill="{OBS}" fill-opacity="0.45" stroke="{LINE}"/>')
    C.append(f'<text x="{zc(i)+zw/2}" y="128" font-size="12.5" font-weight="700" letter-spacing="1.8" fill="{SLATE}" text-anchor="middle">{zname}</text>')
C.append(box(zc(0), rows[0], zw, ch, "iPad + Pencil", "handwritten maths", "planned"))
C.append(box(zc(0), rows[1], zw, ch, "Notes Shortcut", "Apple Notes", "planned"))
C.append(box(zc(1), rows[1], zw, ch, "FastAPI", "/solve · /solve-image", "planned"))
C.append(box(zc(2), rows[0], zw, ch, "Preprocessing", "OpenCV", "built"))
C.append(box(zc(2), rows[1], zw, ch, "OCR model", "evaluate · fine-tune", "planned"))
C.append(box(zc(2), rows[2], zw, ch, "Confirm LaTeX", "user approves", "planned"))
C.append(box(zc(3), rows[0], zw, ch, "Safe parser", "parse_safe_latex", "standalone"))
C.append(box(zc(3), rows[1], zw, ch, "Solver selection", "engine or SymPy", "planned"))
hh = (ch - 8) / 2
C.append(f'<rect x="{zc(3)}" y="{rows[2]}" width="{zw}" height="{hh}" rx="10" fill="{OBS}" stroke="{SLATE}" stroke-width="2" stroke-dasharray="7 5"/>')
C.append(f'<text x="{zc(3)+zw/2}" y="{rows[2]+hh/2+6}" font-size="17" font-weight="700" fill="{DIM}" text-anchor="middle">Reasoning engine</text>')
C.append(f'<rect x="{zc(3)}" y="{rows[2]+hh+8}" width="{zw}" height="{hh}" rx="10" fill="{PANEL}" stroke="{BLUE}" stroke-width="2"/>')
C.append(f'<text x="{zc(3)+zw/2}" y="{rows[2]+hh+8+hh/2+6}" font-size="17" font-weight="700" fill="{OFF}" text-anchor="middle">SymPy reference</text>')
C.append(box(zc(3), rows[3], zw, ch, "Verification", "answers and steps", "planned"))
C.append(box(zc(4), rows[3], zw, ch, "Explanations", "wording only", "planned"))
cxm = lambda i: zc(i) + zw / 2
C.append(arrow([(cxm(0), rows[0] + ch + 3), (cxm(0), rows[1] - 5)]))
C.append(arrow([(zc(0) + zw + 3, rows[1] + ch / 2 - 14), (zc(1) - 5, rows[1] + ch / 2 - 14)]))
C.append(arrow([(zc(1) + zw + 3, rows[1] + ch / 2), (zc(1) + zw + 20, rows[1] + ch / 2), (zc(1) + zw + 20, rows[0] + ch / 2), (zc(2) - 5, rows[0] + ch / 2)]))
C.append(arrow([(cxm(2), rows[0] + ch + 3), (cxm(2), rows[1] - 5)]))
C.append(arrow([(cxm(2), rows[1] + ch + 3), (cxm(2), rows[2] - 5)]))
C.append(arrow([(zc(2) + zw + 3, rows[2] + ch / 2), (zc(2) + zw + 20, rows[2] + ch / 2), (zc(2) + zw + 20, rows[0] + ch / 2), (zc(3) - 5, rows[0] + ch / 2)]))
C.append(arrow([(cxm(3), rows[0] + ch + 3), (cxm(3), rows[1] - 5)]))
C.append(arrow([(cxm(3), rows[1] + ch + 3), (cxm(3), rows[2] - 5)]))
C.append(arrow([(cxm(3), rows[2] + ch + 3), (cxm(3), rows[3] - 5)]))
C.append(arrow([(zc(3) + zw + 3, rows[3] + ch / 2), (zc(4) - 5, rows[3] + ch / 2)]))
# return path: explanations -> FastAPI -> Notes
ry = 640
C.append(arrow([(cxm(4), rows[3] + ch + 3), (cxm(4), ry), (cxm(1), ry), (cxm(1), rows[1] + ch + 5)]))
C.append(f'<text x="{f((cxm(1)+cxm(4))/2)}" y="{ry+26}" font-size="15" fill="{SLATE}" text-anchor="middle">verified solution and explanation returned through the API</text>')
C.append(arrow([(zc(1) - 3, rows[1] + ch / 2 + 14), (zc(0) + zw + 5, rows[1] + ch / 2 + 14)]))
diagram("architecture-target.svg", 1200, 690, "C · Planned end-to-end MathBridge AI",
        "Target architecture. Dashed components do not exist yet.", "".join(C),
        desc="Planned: iPad and Apple Pencil, Apple Notes Shortcut and a FastAPI service. Recognition: OpenCV preprocessing (built), an OCR model and user confirmation of LaTeX (planned). Reasoning: the safe parser (built, standalone), solver selection, a reasoning engine (planned) alongside the SymPy reference (built), then verification of answers and steps. Explanations adapt wording only. The verified solution returns through the API to the device.")

if ARGS.check:
    stale = [n for n in ASSET_NAMES
             if not (ASSETS_DIR / n).is_file() or not filecmp.cmp(OUT / n, ASSETS_DIR / n, shallow=False)]
    _TMP.cleanup()
    if stale:
        print("Out of date: " + ", ".join(stale) + ". Run: python docs/tools/generate_readme_assets.py")
        sys.exit(1)
    print(f"docs/assets is up to date ({len(ASSET_NAMES)} files).")
else:
    print(f"Wrote {len(ASSET_NAMES)} files to {OUT}")

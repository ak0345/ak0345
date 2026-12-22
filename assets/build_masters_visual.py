#!/usr/bin/env python3
"""Generate dark and light SVGs visualising cross-architecture molecular guidance results.

Data source: ak0345/masters-diss (quetzal/comparison_figures/comparison_table.csv)
Outputs: mol-guidance-dark.svg, mol-guidance-light.svg (600 x 440)
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg0": "#0b0f14",
        "bg1": "#131c27",
        "panel": "#0f1620",
        "edge": "#1f2a37",
        "text": "#e6edf3",
        "muted": "#8b949e",
        "dim": "#5c6773",
        "accent": "#7c9cff",
        "accent2": "#5eead4",
        "warn": "#f87171",
        "amber": "#fbbf24",
        "grid_opacity": "0.55",
        "pill_bg_opacity": "0.14",
        "pill_stroke_opacity": "0.48",
        "glow_opacity": "0.09",
    },
    "light": {
        "bg0": "#ffffff",
        "bg1": "#eef2f7",
        "panel": "#f6f8fa",
        "edge": "#d8dee6",
        "text": "#0b0f14",
        "muted": "#57606a",
        "dim": "#8c959f",
        "accent": "#4457c9",
        "accent2": "#0f9d78",
        "warn": "#dc2626",
        "amber": "#d97706",
        "grid_opacity": "0.75",
        "pill_bg_opacity": "0.11",
        "pill_stroke_opacity": "0.42",
        "glow_opacity": "0.06",
    },
}

# Real empirical results from quetzal/comparison_figures/comparison_table.csv
ARCH_CARDS = [
    {
        "title": "Quetzal (3D)",
        "subtitle": "3D AR + coord diff.",
        "stats": "Parse 93.1% · Deliv 100%",
        "dot_key": "accent",
    },
    {
        "title": "MolGPT (1D)",
        "subtitle": "1D SMILES",
        "stats": "Parse 26.9% · Deliv 100%",
        "dot_key": "accent2",
    },
    {
        "title": "G2PT (2D)",
        "subtitle": "2D graph grammar",
        "stats": "Parse 23.1% · Deliv 0%",
        "dot_key": "warn",
    },
]

# Each row specifies exact score data + collision-free label placements
# placement options: "left", "right", "above", "below"
BENCHMARKS = [
    {
        "name": "Osimertinib",
        "kind": "MPO",
        "quetzal": 0.792,
        "molgpt": 0.772,
        "g2pt": 0.747,
        "geom": 0.812,
        "chembl": 0.839,
        "exceeds": False,
        "offsets": {"quetzal": (0, 0), "molgpt": (0, 0), "g2pt": (0, 0)},
        "labels": {"g2pt": "left", "molgpt": "below", "quetzal": "above-left"},
    },
    {
        "name": "Fexofenadine",
        "kind": "MPO",
        "quetzal": 0.709,
        "molgpt": 0.651,
        "g2pt": 0.662,
        "geom": 0.710,
        "chembl": 0.817,
        "exceeds": False,
        "offsets": {"quetzal": (0, 0), "molgpt": (0, 0), "g2pt": (0, 0)},
        "labels": {"molgpt": "left", "g2pt": "below", "quetzal": "right"},
    },
    {
        "name": "Perindopril",
        "kind": "MPO",
        "quetzal": 0.457,
        "molgpt": 0.400,
        "g2pt": 0.399,
        "geom": 0.474,
        "chembl": 0.575,
        "exceeds": False,
        "offsets": {"quetzal": (0, 0), "molgpt": (0, -2.5), "g2pt": (0, 2.5)},
        "labels": {"g2pt": "left", "molgpt": "above", "quetzal": "below-left"},
    },
    {
        "name": "Nitrogen",
        "kind": "Atom",
        "quetzal": 0.598,
        "molgpt": 0.621,
        "g2pt": 0.308,
        "geom": 0.478,
        "chembl": None,
        "exceeds": True,
        "offsets": {"quetzal": (0, 0), "molgpt": (0, 0), "g2pt": (0, 0)},
        "labels": {"g2pt": "below", "quetzal": "above", "molgpt": "right"},
    },
]

PLOT_X0 = 144.0
PLOT_X1 = 446.0
X_MIN = 0.25
X_MAX = 0.90


def x_pos(val: float) -> float:
    return PLOT_X0 + (val - X_MIN) / (X_MAX - X_MIN) * (PLOT_X1 - PLOT_X0)


def render_label(
    cx: float,
    cy: float,
    text: str,
    placement: str,
    color: str,
) -> str:
    if placement == "left":
        lx, ly, anchor = cx - 8.5, cy + 3.2, "end"
    elif placement == "right":
        lx, ly, anchor = cx + 8.5, cy + 3.2, "start"
    elif placement == "above":
        lx, ly, anchor = cx, cy - 9.5, "middle"
    elif placement == "above-left":
        lx, ly, anchor = cx + 2.0, cy - 9.5, "end"
    elif placement == "below-left":
        lx, ly, anchor = cx + 2.0, cy + 16.0, "end"
    else:  # below
        lx, ly, anchor = cx, cy + 16.0, "middle"
    return (
        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
        f'class="mono val-lbl" fill="{color}">{escape(text)}</text>'
    )


def build_svg(mode: str) -> str:
    t = THEMES[mode]
    uid = f"mg-{mode}"

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 440" '
        f'width="600" height="440" role="img" '
        f'aria-label="Cross-Architecture Molecular Guidance Ceiling: Quetzal, MolGPT, and G2PT vs GEOM-Drugs Best-of-10k Prior Ceiling">'
    )

    # Defs & CSS
    parts.append(
        f"""  <defs>
    <linearGradient id="{uid}-bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t['bg0']}"/>
      <stop offset="100%" stop-color="{t['bg1']}"/>
    </linearGradient>
    <radialGradient id="{uid}-glow-a" cx="12%" cy="8%" r="55%">
      <stop offset="0%" stop-color="{t['accent']}" stop-opacity="{t['glow_opacity']}"/>
      <stop offset="100%" stop-color="{t['accent']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="{uid}-glow-b" cx="88%" cy="88%" r="50%">
      <stop offset="0%" stop-color="{t['accent2']}" stop-opacity="{t['glow_opacity']}"/>
      <stop offset="100%" stop-color="{t['accent2']}" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="{uid}-card-clip">
      <rect x="0.5" y="0.5" width="599" height="439" rx="14"/>
    </clipPath>
  </defs>
  <style>
    .sans {{ font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
    .title {{ font-size: 16px; font-weight: 600; letter-spacing: -0.2px; }}
    .subtitle {{ font-size: 11.5px; font-weight: 400; }}
    .card-title {{ font-size: 12px; font-weight: 600; }}
    .card-sub {{ font-size: 9.5px; font-weight: 400; }}
    .card-stat {{ font-size: 9.6px; font-weight: 500; }}
    .sec-hdr {{ font-size: 9.6px; font-weight: 600; letter-spacing: 0.45px; }}
    .row-name {{ font-size: 11.2px; font-weight: 600; }}
    .row-kind {{ font-size: 9.2px; font-weight: 500; }}
    .axis-lbl {{ font-size: 9.5px; font-weight: 500; }}
    .val-lbl {{ font-size: 8.8px; font-weight: 600; }}
    .legend-lbl {{ font-size: 9.6px; font-weight: 500; }}
    .annot-lbl {{ font-size: 9.6px; font-weight: 600; }}
    .footer {{ font-size: 10.4px; font-weight: 400; }}
    @keyframes {uid}-pulse {{
      0%, 100% {{ opacity: 0.22; transform: scale(1); }}
      50% {{ opacity: 0.55; transform: scale(1.45); }}
    }}
    .pulse-ring {{
      transform-box: fill-box;
      transform-origin: center;
      animation: {uid}-pulse 3.2s ease-in-out infinite;
    }}
    @media (prefers-reduced-motion: reduce) {{
      .pulse-ring {{ animation: none; opacity: 0.30; }}
    }}
  </style>"""
    )

    # Outer card & ambient gradients
    parts.append(
        f'  <g clip-path="url(#{uid}-card-clip)">'
        f'<rect x="0" y="0" width="600" height="440" fill="url(#{uid}-bg)"/>'
        f'<rect x="0" y="0" width="600" height="440" fill="url(#{uid}-glow-a)"/>'
        f'<rect x="0" y="0" width="600" height="440" fill="url(#{uid}-glow-b)"/>'
        f"</g>"
    )
    parts.append(
        f'  <rect x="0.5" y="0.5" width="599" height="439" rx="14" '
        f'fill="none" stroke="{t["edge"]}" stroke-width="1"/>'
    )

    # Header
    parts.append(
        f'  <text x="24" y="36" class="sans title" fill="{t["text"]}">'
        f"{escape('Cross-Architecture Molecular Guidance Ceiling')}</text>"
    )
    parts.append(
        f'  <text x="24" y="54" class="sans subtitle" fill="{t["muted"]}">'
        f"{escape('UCL MSc Dissertation · Frozen GEOM-Drugs priors + GFlowNet atom-logit guides')}</text>"
    )

    # Top 3 Architecture Stat Cards (y=69..125)
    card_w = 178
    card_h = 56
    card_y = 69
    card_xs = [22, 211, 400]
    for cx, card in zip(card_xs, ARCH_CARDS):
        dot_color = t[card["dot_key"]]
        parts.append(
            f'  <g>\n'
            f'    <rect x="{cx}" y="{card_y}" width="{card_w}" height="{card_h}" rx="10" '
            f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>\n'
            f'    <circle cx="{cx + 15}" cy="{card_y + 16}" r="4" fill="{dot_color}"/>\n'
            f'    <text x="{cx + 25}" y="{card_y + 20}" class="sans card-title" fill="{t["text"]}">'
            f'{escape(card["title"])}</text>\n'
            f'    <text x="{cx + 12}" y="{card_y + 34}" class="sans card-sub" fill="{t["dim"]}">'
            f'{escape(card["subtitle"])}</text>\n'
            f'    <text x="{cx + 12}" y="{card_y + 47}" class="mono card-stat" fill="{t["muted"]}">'
            f'{escape(card["stats"])}</text>\n'
            f'  </g>'
        )

    # Main Chart Panel (x=22..578, y=137..384)
    parts.append(
        f'  <rect x="22" y="137" width="556" height="247" rx="12" '
        f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="36" y="156" class="mono sec-hdr" fill="{t["muted"]}">'
        f"{escape('GUIDED TOP-10 SCORE VS. GEOM-DRUGS BEST-OF-10K PRIOR CEILING')}</text>"
    )

    # Vertical gridlines & axis labels
    y_top_grid = 168
    y_bot_grid = 336
    ticks = [0.3, 0.5, 0.7, 0.9]
    for tv in ticks:
        gx = x_pos(tv)
        parts.append(
            f'  <line x1="{gx:.1f}" y1="{y_top_grid}" x2="{gx:.1f}" y2="{y_bot_grid}" '
            f'stroke="{t["edge"]}" stroke-width="1" stroke-dasharray="2.5 3.5" '
            f'stroke-opacity="{t["grid_opacity"]}"/>'
        )
        parts.append(
            f'  <text x="{gx:.1f}" y="349" text-anchor="middle" class="mono axis-lbl" '
            f'fill="{t["dim"]}">{tv:.1f}</text>'
        )

    # Subtle bottom axis rule
    parts.append(
        f'  <line x1="{PLOT_X0:.1f}" y1="{y_bot_grid}" x2="{PLOT_X1:.1f}" y2="{y_bot_grid}" '
        f'stroke="{t["edge"]}" stroke-width="1"/>'
    )

    # Benchmark Rows
    row_ys = [190, 232, 274, 316]
    model_colors = {
        "quetzal": t["accent"],
        "molgpt": t["accent2"],
        "g2pt": t["warn"],
    }

    for ry, row in zip(row_ys, BENCHMARKS):
        # Row label on left
        parts.append(
            f'  <text x="134" y="{ry - 3}" text-anchor="end" class="sans row-name" '
            f'fill="{t["text"]}">{escape(row["name"])}</text>'
        )
        parts.append(
            f'  <text x="134" y="{ry + 11.5}" text-anchor="end" class="mono row-kind" '
            f'fill="{t["dim"]}">({escape(row["kind"])})</text>'
        )

        # Horizontal baseline track
        parts.append(
            f'  <line x1="{PLOT_X0:.1f}" y1="{ry}" x2="{PLOT_X1:.1f}" y2="{ry}" '
            f'stroke="{t["edge"]}" stroke-width="1.2" stroke-opacity="0.85"/>'
        )

        geom_x = x_pos(row["geom"])

        # Subtle highlight bar: on Nitrogen show breakthrough beyond GEOM ceiling
        if row["exceeds"]:
            max_model_x = x_pos(max(row["quetzal"], row["molgpt"]))
            parts.append(
                f'  <rect x="{geom_x:.1f}" y="{ry - 5}" width="{max_model_x - geom_x:.1f}" '
                f'height="10" rx="5" fill="{t["accent2"]}" fill-opacity="0.18"/>'
            )
            # Subtle pulse ring behind the top breakthrough point (MolGPT 0.621)
            parts.append(
                f'  <circle cx="{max_model_x:.1f}" cy="{ry}" r="7.5" '
                f'fill="none" stroke="{t["accent2"]}" stroke-width="1.5" class="pulse-ring"/>'
            )
        else:
            # Subtle lollipop span from lowest model to highest model
            min_mx = x_pos(min(row["quetzal"], row["molgpt"], row["g2pt"]))
            max_mx = x_pos(max(row["quetzal"], row["molgpt"], row["g2pt"]))
            parts.append(
                f'  <line x1="{min_mx:.1f}" y1="{ry}" x2="{max_mx:.1f}" y2="{ry}" '
                f'stroke="{t["muted"]}" stroke-width="2" stroke-opacity="0.35"/>'
            )

        # ChEMBL reference dim vertical tick (where available)
        if row["chembl"] is not None:
            cx_ref = x_pos(row["chembl"])
            parts.append(
                f'  <line x1="{cx_ref:.1f}" y1="{ry - 9}" x2="{cx_ref:.1f}" y2="{ry + 9}" '
                f'stroke="{t["dim"]}" stroke-width="1.6" stroke-linecap="round"/>'
            )
            parts.append(
                f'  <line x1="{cx_ref - 2.5:.1f}" y1="{ry - 9}" x2="{cx_ref + 2.5:.1f}" y2="{ry - 9}" '
                f'stroke="{t["dim"]}" stroke-width="1.2"/>'
            )
            parts.append(
                f'  <line x1="{cx_ref - 2.5:.1f}" y1="{ry + 9}" x2="{cx_ref + 2.5:.1f}" y2="{ry + 9}" '
                f'stroke="{t["dim"]}" stroke-width="1.2"/>'
            )

        # GEOM Best-of-10k prior ceiling marker (amber dashed tick + diamond cap)
        parts.append(
            f'  <line x1="{geom_x:.1f}" y1="{ry - 11}" x2="{geom_x:.1f}" y2="{ry + 10}" '
            f'stroke="{t["amber"]}" stroke-width="1.6" stroke-dasharray="3 2"/>'
        )
        parts.append(
            f'  <polygon points="{geom_x:.1f},{ry - 14.5} {geom_x + 3.5:.1f},{ry - 11} '
            f'{geom_x:.1f},{ry - 7.5} {geom_x - 3.5:.1f},{ry - 11}" '
            f'fill="{t["amber"]}"/>'
        )

        # Model dots + collision-free value labels (draw G2PT -> MolGPT -> Quetzal so Quetzal sits crisp on top)
        for key in ("g2pt", "molgpt", "quetzal"):
            val = row[key]
            dx, dy = row["offsets"][key]
            px = x_pos(val) + dx
            py = ry + dy
            col = model_colors[key]
            parts.append(
                f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" fill="{col}" '
                f'stroke="{t["panel"]}" stroke-width="1.3"/>'
            )
            parts.append(
                render_label(px, py, f"{val:.3f}", row["labels"][key], col)
            )

    # Right-side bracket for Osim / Fexo / Peri (capped at prior support)
    parts.append(
        f'  <path d="M 456 180 L 463 180 L 463 284 L 456 284 M 463 232 L 470 232" '
        f'fill="none" stroke="{t["amber"]}" stroke-width="1.2" stroke-opacity="0.7" '
        f'stroke-linecap="round" stroke-linejoin="round"/>'
    )
    parts.append(
        f'  <text x="476" y="226" class="sans annot-lbl" fill="{t["amber"]}">capped at</text>'
    )
    parts.append(
        f'  <text x="476" y="241" class="sans annot-lbl" fill="{t["amber"]}">prior support</text>'
    )

    # Right-side mint-teal pill for Nitrogen row
    parts.append(
        f'  <rect x="454" y="304" width="114" height="24" rx="12" '
        f'fill="{t["accent2"]}" fill-opacity="{t["pill_bg_opacity"]}" '
        f'stroke="{t["accent2"]}" stroke-opacity="{t["pill_stroke_opacity"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="511" y="319.3" text-anchor="middle" class="sans annot-lbl" '
        f'fill="{t["accent2"]}">{escape("exceeds prior (+0.14)")}</text>'
    )

    # Legend row inside chart panel bottom (y=371)
    ly = 371
    parts.append(
        f'  <g>\n'
        f'    <circle cx="44" cy="{ly - 3}" r="3.8" fill="{t["accent"]}"/>\n'
        f'    <text x="53" y="{ly}" class="sans legend-lbl" fill="{t["muted"]}">Quetzal</text>\n'
        f'    <circle cx="114" cy="{ly - 3}" r="3.8" fill="{t["accent2"]}"/>\n'
        f'    <text x="123" y="{ly}" class="sans legend-lbl" fill="{t["muted"]}">MolGPT</text>\n'
        f'    <circle cx="185" cy="{ly - 3}" r="3.8" fill="{t["warn"]}"/>\n'
        f'    <text x="194" y="{ly}" class="sans legend-lbl" fill="{t["muted"]}">G2PT</text>\n'
        f'    <line x1="246" y1="{ly - 9}" x2="246" y2="{ly + 3}" stroke="{t["amber"]}" '
        f'stroke-width="1.5" stroke-dasharray="2.5 1.8"/>\n'
        f'    <polygon points="246,{ly - 11.5} 249,{ly - 8.5} 246,{ly - 5.5} 243,{ly - 8.5}" fill="{t["amber"]}"/>\n'
        f'    <text x="255" y="{ly}" class="sans legend-lbl" fill="{t["muted"]}">GEOM Best-of-10k</text>\n'
        f'    <line x1="376" y1="{ly - 8}" x2="376" y2="{ly + 2}" stroke="{t["dim"]}" stroke-width="1.6"/>\n'
        f'    <line x1="373.5" y1="{ly - 8}" x2="378.5" y2="{ly - 8}" stroke="{t["dim"]}" stroke-width="1.2"/>\n'
        f'    <line x1="373.5" y1="{ly + 2}" x2="378.5" y2="{ly + 2}" stroke="{t["dim"]}" stroke-width="1.2"/>\n'
        f'    <text x="385" y="{ly}" class="sans legend-lbl" fill="{t["muted"]}">ChEMBL ref</text>\n'
        f'  </g>'
    )

    # Footer takeaway (clean 2-line wrap with generous side margins)
    parts.append(
        f'  <text x="300" y="405" text-anchor="middle" class="sans footer" fill="{t["muted"]}">'
        f"{escape('Atom-only guides surpass prior best-of-10k on local atom targets,')}"
        f"</text>"
    )
    parts.append(
        f'  <text x="300" y="421" text-anchor="middle" class="sans footer" fill="{t["muted"]}">'
        f"{escape('but hit a hard prior ceiling on multi-property drug MPOs.')}"
        f"</text>"
    )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    for mode in ("dark", "light"):
        out_path = OUT_DIR / f"mol-guidance-{mode}.svg"
        svg = build_svg(mode)
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({len(svg.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()

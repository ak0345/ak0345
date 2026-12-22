#!/usr/bin/env python3
"""Generate dark and light hero banner SVGs for Muhammad Ali Khan's GitHub profile."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent

FONT_SANS = 'ui-sans-serif, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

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
        "tile_mask_bg": "#0f1620",
        "tile_mask_stroke": "#243242",
        "tile_commit_opacity": "0.14",
        "tile_remask_opacity": "0.18",
        "tile_resolved_bg": "#111a25",
        "tile_resolved_stroke": "#273547",
        "glow_opacity": "0.10",
        "dot_opacity": "0.14",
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
        "tile_mask_bg": "#f6f8fa",
        "tile_mask_stroke": "#d8dee6",
        "tile_commit_opacity": "0.10",
        "tile_remask_opacity": "0.13",
        "tile_resolved_bg": "#ffffff",
        "tile_resolved_stroke": "#cbd5e1",
        "glow_opacity": "0.07",
        "dot_opacity": "0.22",
    },
}


def build_denoising_grid(t: dict[str, str]) -> str:
    """Build the 4x8 any-order masked diffusion denoising grid + dependency arcs."""
    # Grid spans x=660..965, y=30..200
    # Step labels right-aligned at x=680; 8 tiles start at x=688 (30px wide, 5px gap -> ends at 963)
    x0 = 688
    tile_w = 30
    tile_h = 24
    gap_x = 5
    step_x = tile_w + gap_x

    row_ys = [46, 86, 126, 166]
    row_labels = ["1.0", "0.6", "0.3", "0.0"]
    resolved_tokens = ["s0", "a1", "s2", "a3", "s4", "a5", "s6", "a7"]

    # State per cell: "mask", "commit", "remask", "resolved", "resolved_remasked"
    grid_states = [
        ["mask"] * 8,
        ["mask", "mask", "commit", "mask", "mask", "commit", "mask", "mask"],
        ["commit", "mask", "commit", "commit", "remask", "commit", "mask", "commit"],
        [
            "resolved",
            "resolved",
            "resolved",
            "resolved",
            "resolved_remasked",
            "resolved",
            "resolved",
            "resolved",
        ],
    ]

    def tile_center(r: int, c: int) -> tuple[float, float]:
        return (x0 + c * step_x + tile_w / 2.0, row_ys[r] + tile_h / 2.0)

    parts: list[str] = []

    # Micro header inside x=660..965, y=30..40
    parts.append(
        f'  <text x="{x0}" y="35" font-family="{FONT_MONO}" font-size="8.5" '
        f'letter-spacing="0.08em" fill="{t["dim"]}">ANY-ORDER MASKED DIFFUSION</text>'
    )
    parts.append(
        f'  <circle cx="924" cy="32" r="2.6" fill="{t["accent2"]}" class="remask-dot"/>'
    )
    parts.append(
        f'  <text x="963" y="35" text-anchor="end" font-family="{FONT_MONO}" '
        f'font-size="8.5" fill="{t["accent2"]}">remask</text>'
    )

    # Subtle background dependency arcs (drawn behind tiles)
    arcs_accent = [
        # Row 0 -> Row 1 initial any-order anchor commits
        (0, 2, 1, 2, 0),
        (0, 5, 1, 5, 0),
        # Row 1 anchors -> Row 2 any-order propagation
        (1, 2, 2, 0, -14),
        (1, 2, 2, 3, 6),
        (1, 5, 2, 7, 14),
        # Row 2 -> Row 3 final fill-in
        (2, 0, 3, 1, 6),
        (2, 7, 3, 6, -6),
    ]

    parts.append('  <g fill="none" stroke-linecap="round">')
    for r1, c1, r2, c2, bend in arcs_accent:
        x1, y1 = tile_center(r1, c1)
        x2, y2 = tile_center(r2, c2)
        y1_edge = y1 + tile_h / 2.0
        y2_edge = y2 - tile_h / 2.0
        mx = (x1 + x2) / 2.0 + bend
        my = (y1_edge + y2_edge) / 2.0
        parts.append(
            f'    <path d="M {x1:.1f} {y1_edge:.1f} Q {mx:.1f} {my:.1f} {x2:.1f} {y2_edge:.1f}" '
            f'stroke="{t["accent"]}" stroke-width="1.15" stroke-opacity="0.30"/>'
        )

    # Highlighted remasking trajectory arc: Row 1 col 2 & col 5 -> Row 2 col 4 [R] -> Row 3 col 4
    rx1, ry1 = tile_center(1, 2)
    rx2, ry2 = tile_center(2, 4)
    rx3, ry3 = tile_center(1, 5)
    rx4, ry4 = tile_center(3, 4)

    parts.append(
        f'    <path d="M {rx1:.1f} {ry1 + tile_h/2:.1f} C {rx1 + 18:.1f} {ry1 + 26:.1f}, '
        f'{rx2 - 22:.1f} {ry2 - 26:.1f}, {rx2:.1f} {ry2 - tile_h/2:.1f}" '
        f'stroke="{t["accent2"]}" stroke-width="1.3" stroke-opacity="0.55" '
        f'stroke-dasharray="3 3" class="arc-flow"/>'
    )
    parts.append(
        f'    <path d="M {rx3:.1f} {ry3 + tile_h/2:.1f} Q {(rx3 + rx2)/2 + 4:.1f} {(ry3 + ry2)/2:.1f} '
        f'{rx2:.1f} {ry2 - tile_h/2:.1f}" '
        f'stroke="{t["accent2"]}" stroke-width="1.15" stroke-opacity="0.40" '
        f'stroke-dasharray="3 3" class="arc-flow"/>'
    )
    parts.append(
        f'    <path d="M {rx2:.1f} {ry2 + tile_h/2:.1f} L {rx4:.1f} {ry4 - tile_h/2:.1f}" '
        f'stroke="{t["accent2"]}" stroke-width="1.5" stroke-opacity="0.72" '
        f'stroke-dasharray="3 2.5" class="arc-flow"/>'
    )
    parts.append("  </g>")

    # Draw 4 rows x 8 tiles
    for r, y in enumerate(row_ys):
        label_fill = t["muted"] if r == 3 else t["dim"]
        parts.append(
            f'  <text x="680" y="{y + 15.5:.1f}" text-anchor="end" '
            f'font-family="{FONT_MONO}" font-size="9.5" fill="{label_fill}">{row_labels[r]}</text>'
        )
        for c in range(8):
            x = x0 + c * step_x
            state = grid_states[r][c]
            cx = x + tile_w / 2.0
            cy = y + 15.2

            if state == "mask":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" rx="5" '
                    f'fill="{t["tile_mask_bg"]}" stroke="{t["tile_mask_stroke"]}" '
                    f'stroke-width="1" stroke-dasharray="2.5 2"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="8.5" fill="{t["dim"]}">[M]</text>'
                )
            elif state == "commit":
                delay = f"{(r * 0.4 + c * 0.15):.2f}s"
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" rx="5" '
                    f'fill="{t["accent"]}" fill-opacity="{t["tile_commit_opacity"]}" '
                    f'stroke="{t["accent"]}" stroke-width="1" '
                    f'class="tile-commit" style="animation-delay:{delay}"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="9" font-weight="600" '
                    f'fill="{t["accent"]}">{resolved_tokens[c]}</text>'
                )
            elif state == "remask":
                parts.append(
                    f'  <rect x="{x - 2}" y="{y - 2}" width="{tile_w + 4}" height="{tile_h + 4}" rx="7" '
                    f'fill="none" stroke="{t["accent2"]}" stroke-width="1.2" stroke-opacity="0.35" '
                    f'class="remask-halo"/>'
                )
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" rx="5" '
                    f'fill="{t["accent2"]}" fill-opacity="{t["tile_remask_opacity"]}" '
                    f'stroke="{t["accent2"]}" stroke-width="1.4" '
                    f'class="remask-tile"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="9" font-weight="700" '
                    f'fill="{t["accent2"]}">[R]</text>'
                )
            elif state == "resolved_remasked":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" rx="5" '
                    f'fill="{t["tile_resolved_bg"]}" stroke="{t["accent2"]}" stroke-width="1.15"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="9" font-weight="600" '
                    f'fill="{t["text"]}">{resolved_tokens[c]}</text>'
                )
            else:  # resolved
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{tile_w}" height="{tile_h}" rx="5" '
                    f'fill="{t["tile_resolved_bg"]}" stroke="{t["tile_resolved_stroke"]}" '
                    f'stroke-width="1"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="9" font-weight="500" '
                    f'fill="{t["text"]}">{resolved_tokens[c]}</text>'
                )

    return "\n".join(parts)


def render_hero(theme_name: str) -> str:
    t = THEMES[theme_name]

    role_text = escape("ML Researcher · MSc Data Science & ML, UCL · First-Class BSc, KCL")
    cred_text = escape("NeurIPS 2026 BeNTo Workshop (equal first author) · London, UK")

    grid_svg = build_denoising_grid(t)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="230" viewBox="0 0 1000 230" role="img" aria-label="Muhammad Ali Khan — ML Researcher">
  <title>Muhammad Ali Khan — ML Researcher</title>
  <defs>
    <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{t["bg0"]}"/>
      <stop offset="100%" stop-color="{t["bg1"]}"/>
    </linearGradient>
    <linearGradient id="rule-grad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="{t["accent"]}" stop-opacity="1"/>
      <stop offset="60%" stop-color="{t["accent2"]}" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="{t["accent2"]}" stop-opacity="0"/>
    </linearGradient>
    <radialGradient id="motif-glow" cx="50%" cy="50%" r="55%">
      <stop offset="0%" stop-color="{t["accent"]}" stop-opacity="{t["glow_opacity"]}"/>
      <stop offset="65%" stop-color="{t["accent2"]}" stop-opacity="0.03"/>
      <stop offset="100%" stop-color="{t["accent"]}" stop-opacity="0"/>
    </radialGradient>
    <pattern id="dot-grid" x="0" y="0" width="18" height="18" patternUnits="userSpaceOnUse">
      <circle cx="1.5" cy="1.5" r="1" fill="{t["dim"]}" fill-opacity="{t["dot_opacity"]}"/>
    </pattern>
    <clipPath id="card-clip">
      <rect x="0.5" y="0.5" width="999" height="229" rx="14"/>
    </clipPath>
  </defs>

  <style>
    .remask-halo {{
      animation: pulse-halo 3.2s ease-in-out infinite;
    }}
    .remask-tile {{
      animation: pulse-tile 3.2s ease-in-out infinite;
    }}
    .remask-dot {{
      animation: pulse-tile 3.2s ease-in-out infinite;
    }}
    .tile-commit {{
      animation: breathe 4.6s ease-in-out infinite;
    }}
    .arc-flow {{
      animation: dash-drift 5.5s linear infinite;
    }}
    @keyframes pulse-halo {{
      0%, 100% {{ stroke-opacity: 0.16; }}
      50% {{ stroke-opacity: 0.58; }}
    }}
    @keyframes pulse-tile {{
      0%, 100% {{ opacity: 0.86; }}
      50% {{ opacity: 1; }}
    }}
    @keyframes breathe {{
      0%, 100% {{ opacity: 0.84; }}
      50% {{ opacity: 1; }}
    }}
    @keyframes dash-drift {{
      from {{ stroke-dashoffset: 22; }}
      to {{ stroke-dashoffset: 0; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      .remask-halo, .remask-tile, .remask-dot, .tile-commit, .arc-flow {{
        animation: none !important;
      }}
    }}
  </style>

  <!-- Outer card -->
  <g clip-path="url(#card-clip)">
    <rect x="0.5" y="0.5" width="999" height="229" rx="14" fill="url(#bg-grad)"/>
    <rect x="646" y="0" width="354" height="230" fill="url(#dot-grid)"/>
    <ellipse cx="826" cy="116" rx="175" ry="102" fill="url(#motif-glow)"/>
  </g>
  <rect x="0.5" y="0.5" width="999" height="229" rx="14" fill="none" stroke="{t["edge"]}" stroke-width="1"/>

  <!-- Left typography block -->
  <rect x="42" y="46" width="116" height="3" rx="1.5" fill="url(#rule-grad)"/>

  <text x="42" y="98" font-family='{FONT_SANS}' font-size="38" font-weight="700" letter-spacing="-0.02em" fill="{t["text"]}">Muhammad Ali Khan</text>

  <text x="42" y="128" font-family='{FONT_SANS}' font-size="15.5" font-weight="500" fill="{t["text"]}" fill-opacity="0.90">{role_text}</text>

  <text x="42" y="152" font-family='{FONT_SANS}' font-size="13" font-weight="400" fill="{t["muted"]}">{cred_text}</text>

  <text x="42" y="186" font-family="{FONT_MONO}" font-size="12.5" fill="{t["muted"]}">reinforcement learning<tspan fill="{t["accent"]}">  /  </tspan>masked diffusion<tspan fill="{t["accent"]}">  /  </tspan>GFlowNets<tspan fill="{t["accent"]}">  /  </tspan>world models</text>

  <!-- Right motif: any-order masked diffusion denoising grid -->
{grid_svg}
</svg>
"""


def main() -> None:
    for theme in ("dark", "light"):
        out_path = OUT_DIR / f"hero-{theme}.svg"
        out_path.write_text(render_hero(theme), encoding="utf-8")
        print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

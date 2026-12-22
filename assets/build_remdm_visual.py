#!/usr/bin/env python3
"""Generate dark and light ReMDM NeurIPS 2026 BeNTo workshop visual SVGs."""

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
        "pill_fill_opacity": "0.13",
        "pill_stroke_opacity": "0.45",
        "chip_mask_bg": "#0b0f14",
        "chip_mask_stroke": "#253244",
        "chip_commit_opacity": "0.14",
        "chip_remask_opacity": "0.18",
        "chip_resolved_bg": "#131c27",
        "chip_resolved_stroke": "#2b3a4d",
        "takeaway_fill_opacity": "0.08",
        "takeaway_stroke_opacity": "0.34",
        "track_bg": "#0b0f14",
        "on_accent2": "#0b0f14",
        "delta_fill_opacity": "0.14",
        "delta_stroke_opacity": "0.45",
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
        "pill_fill_opacity": "0.09",
        "pill_stroke_opacity": "0.36",
        "chip_mask_bg": "#ffffff",
        "chip_mask_stroke": "#d0d7de",
        "chip_commit_opacity": "0.10",
        "chip_remask_opacity": "0.13",
        "chip_resolved_bg": "#ffffff",
        "chip_resolved_stroke": "#cbd5e1",
        "takeaway_fill_opacity": "0.08",
        "takeaway_stroke_opacity": "0.32",
        "track_bg": "#eaeff5",
        "on_accent2": "#ffffff",
        "delta_fill_opacity": "0.10",
        "delta_stroke_opacity": "0.35",
    },
}

ABLATION_ROWS: list[tuple[str, float, str, float, str | None]] = [
    ("Matched sampling (50-step)", 11.74, "accent2", 1.00, "drop: 3.68 → 0.26"),
    ("LoRA (best of 25 conds)", 11.63, "accent", 1.00, None),
    ("Group C · Arch. freezing", 10.53, "accent", 0.78, None),
    ("Group A · Regularisation", 9.74, "accent", 0.62, None),
    ("Baseline RW-ELBO RL", 8.22, "warn", 1.00, "−3.59"),
    ("Group B · Training signal", 7.07, "warn", 0.75, None),
    ("Unweighted self-imitation", 4.73, "warn", 0.58, None),
    ("Normalised adv. (worst)", 3.73, "warn", 0.45, None),
]


def build_left_panel(t: dict[str, str]) -> str:
    """Build the ReMDM 4-step denoising schematic + 2-pill gradient diagnosis box."""
    parts: list[str] = []

    # Panel container: x=24..416, y=82..354 (width=392, height=272)
    parts.append(
        f'  <rect x="24" y="82" width="392" height="272" rx="10" '
        f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="40" y="103" font-family="{FONT_MONO}" font-size="11" '
        f'font-weight="600" letter-spacing="0.02em" fill="{t["muted"]}">'
        f'ANY-ORDER REMASKING DIFFUSION PLANNER (ReMDM)</text>'
    )
    parts.append(
        f'  <line x1="40" y1="112" x2="400" y2="112" stroke="{t["edge"]}" stroke-width="1" stroke-opacity="0.8"/>'
    )

    # 4 rows x 6 chips: x=82..400 (6*48 + 5*6 = 318)
    chip_x0 = 82
    chip_w = 48
    chip_h = 24
    chip_gap = 6
    step_x = chip_w + chip_gap
    row_ys = [122, 155, 188, 235]

    rows = [
        ("t=1.0", [("[M]", "mask")] * 6),
        (
            "t=0.6",
            [
                ("[M]", "mask"),
                ("wood", "commit"),
                ("[M]", "mask"),
                ("[M]", "mask"),
                ("pick", "commit"),
                ("[M]", "mask"),
            ],
        ),
        (
            "t=0.3",
            [
                ("move", "commit"),
                ("wood", "commit_soft"),
                ("table", "commit"),
                ("[R]", "remask"),
                ("pick", "commit_soft"),
                ("stone", "commit"),
            ],
        ),
        (
            "t=0.0",
            [
                ("move", "resolved"),
                ("wood", "resolved"),
                ("table", "resolved"),
                ("craft", "resolved_remask"),
                ("pick", "resolved"),
                ("stone", "resolved"),
            ],
        ),
    ]

    def chip_cx(idx: int) -> float:
        return chip_x0 + idx * step_x + chip_w / 2.0

    # Faint commitment guides between rows
    parts.append('  <g fill="none" stroke-linecap="round">')
    # Anchor commits from t=1.0 -> t=0.6 (wood, pick)
    for idx in (1, 4):
        cx = chip_cx(idx)
        parts.append(
            f'    <line x1="{cx:.1f}" y1="{row_ys[0] + chip_h}" x2="{cx:.1f}" y2="{row_ys[1]}" '
            f'stroke="{t["accent"]}" stroke-width="1" stroke-opacity="0.35"/>'
        )
    # Any-order spread from t=0.6 anchors -> t=0.3 neighbors
    for src, dst in ((1, 0), (1, 2), (4, 5)):
        x1, y1 = chip_cx(src), row_ys[1] + chip_h
        x2, y2 = chip_cx(dst), row_ys[2]
        parts.append(
            f'    <path d="M {x1:.1f} {y1} Q {(x1 + x2)/2:.1f} {(y1 + y2)/2:.1f} {x2:.1f} {y2}" '
            f'stroke="{t["accent"]}" stroke-width="1" stroke-opacity="0.28"/>'
        )
    # Remask transition from [R] at t=0.3 (idx=3) -> craft at t=0.0 (idx=3)
    rcx = chip_cx(3)
    parts.append(
        f'    <line x1="{rcx:.1f}" y1="{row_ys[2] + chip_h + 1}" x2="{rcx:.1f}" y2="{row_ys[3] - 4}" '
        f'stroke="{t["accent2"]}" stroke-width="1.4" stroke-dasharray="3 2.5" class="remask-arrow"/>'
    )
    parts.append(
        f'    <path d="M {rcx - 3.5:.1f} {row_ys[3] - 6} L {rcx:.1f} {row_ys[3] - 1.5} L {rcx + 3.5:.1f} {row_ys[3] - 6}" '
        f'stroke="{t["accent2"]}" stroke-width="1.35" stroke-linejoin="round"/>'
    )
    parts.append("  </g>")

    # Tiny annotation next to the [R] -> craft arrow
    parts.append(
        f'  <text x="{rcx + 8:.1f}" y="{row_ys[2] + chip_h + 14.5:.1f}" '
        f'font-family="{FONT_MONO}" font-size="9.5" font-weight="500" '
        f'fill="{t["accent2"]}">remask low-conf</text>'
    )

    # Render rows and chips
    for r_idx, (t_label, chips) in enumerate(rows):
        y = row_ys[r_idx]
        lbl_fill = t["muted"] if r_idx == 3 else t["dim"]
        parts.append(
            f'  <text x="40" y="{y + 15.5:.1f}" font-family="{FONT_MONO}" '
            f'font-size="10.5" fill="{lbl_fill}">{t_label}</text>'
        )
        for c_idx, (tok, kind) in enumerate(chips):
            x = chip_x0 + c_idx * step_x
            cx = x + chip_w / 2.0
            ty = y + 15.5
            if kind == "mask":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["chip_mask_bg"]}" stroke="{t["chip_mask_stroke"]}" '
                    f'stroke-width="1" stroke-dasharray="2.5 2"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10" fill="{t["dim"]}">{escape(tok)}</text>'
                )
            elif kind == "commit":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["accent"]}" fill-opacity="{t["chip_commit_opacity"]}" '
                    f'stroke="{t["accent"]}" stroke-width="1"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10" font-weight="600" '
                    f'fill="{t["accent"]}">{escape(tok)}</text>'
                )
            elif kind == "commit_soft":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["accent"]}" fill-opacity="{t["chip_commit_opacity"]}" '
                    f'stroke="{t["accent"]}" stroke-width="1" stroke-opacity="0.55"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10" font-weight="500" '
                    f'fill="{t["text"]}">{escape(tok)}</text>'
                )
            elif kind == "remask":
                parts.append(
                    f'  <rect x="{x - 2}" y="{y - 2}" width="{chip_w + 4}" height="{chip_h + 4}" rx="7" '
                    f'fill="none" stroke="{t["accent2"]}" stroke-width="1.25" stroke-opacity="0.35" '
                    f'class="remask-halo"/>'
                )
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["accent2"]}" fill-opacity="{t["chip_remask_opacity"]}" '
                    f'stroke="{t["accent2"]}" stroke-width="1.4" class="remask-chip"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10.5" font-weight="700" '
                    f'fill="{t["accent2"]}">{escape(tok)}</text>'
                )
            elif kind == "resolved_remask":
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["chip_resolved_bg"]}" stroke="{t["accent2"]}" stroke-width="1.2"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10" font-weight="600" '
                    f'fill="{t["text"]}">{escape(tok)}</text>'
                )
            else:  # resolved
                parts.append(
                    f'  <rect x="{x}" y="{y}" width="{chip_w}" height="{chip_h}" rx="5" '
                    f'fill="{t["chip_resolved_bg"]}" stroke="{t["chip_resolved_stroke"]}" '
                    f'stroke-width="1"/>'
                )
                parts.append(
                    f'  <text x="{cx:.1f}" y="{ty:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_MONO}" font-size="10" font-weight="500" '
                    f'fill="{t["text"]}">{escape(tok)}</text>'
                )

    # 2-pill gradient diagnosis box inside left panel (y=271..344)
    # Pill 1: gradient decomposition & ratio
    parts.append(
        f'  <rect x="40" y="271" width="360" height="30" rx="7" '
        f'fill="{t["bg0"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="52" y="290" font-family="{FONT_MONO}" font-size="11" fill="{t["text"]}">'
        f'∇L = ∇L<tspan dy="2.5" font-size="8.5" fill="{t["muted"]}">imitation</tspan>'
        f'<tspan dy="-2.5"> + </tspan>'
        f'<tspan fill="{t["warn"]}" font-weight="600">g</tspan>'
        f'<tspan dy="2.5" font-size="8.5" fill="{t["warn"]}" font-weight="600">δ</tspan></text>'
    )
    parts.append(
        f'  <text x="388" y="290" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" '
        f'fill="{t["amber"]}" font-weight="600">'
        f'‖g<tspan dy="2.2" font-size="8">δ</tspan><tspan dy="-2.2">‖ / ‖∇L</tspan>'
        f'<tspan dy="2.2" font-size="8">BC</tspan><tspan dy="-2.2">‖ = 0.48</tspan></text>'
    )

    # Pill 2: core empirical takeaway
    parts.append(
        f'  <rect x="40" y="308" width="360" height="36" rx="7" '
        f'fill="{t["accent2"]}" fill-opacity="{t["takeaway_fill_opacity"]}" '
        f'stroke="{t["accent2"]}" stroke-opacity="{t["takeaway_stroke_opacity"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="52" y="323" font-family=\'{FONT_SANS}\' font-size="11" fill="{t["text"]}">'
        f'Suppressing <tspan font-family="{FONT_MONO}" fill="{t["warn"]}" font-weight="600">g</tspan>'
        f'<tspan font-family="{FONT_MONO}" dy="2" font-size="8.5" fill="{t["warn"]}" font-weight="600">δ</tspan>'
        f'<tspan dy="-2"> alone fails — matching rollout &amp; eval</tspan></text>'
    )
    parts.append(
        f'  <text x="52" y="338" font-family=\'{FONT_SANS}\' font-size="11" font-weight="600" '
        f'fill="{t["accent2"]}">sampling removes ~93% of the drop</text>'
    )

    return "\n".join(parts)


def build_right_panel(t: dict[str, str]) -> str:
    """Build the Craftax Classic ablation suite horizontal bar chart."""
    parts: list[str] = []

    # Panel container: x=434..976, y=82..354 (width=542, height=272)
    parts.append(
        f'  <rect x="434" y="82" width="542" height="272" rx="10" '
        f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="450" y="103" font-family="{FONT_MONO}" font-size="11" '
        f'font-weight="600" letter-spacing="0.02em" fill="{t["muted"]}">'
        f'CRAFTAX CLASSIC ABLATION SUITE (MEAN ACHIEVEMENT SCORE)</text>'
    )
    parts.append(
        f'  <line x1="450" y1="112" x2="960" y2="112" stroke="{t["edge"]}" stroke-width="1" stroke-opacity="0.8"/>'
    )

    # Chart geometry:
    # Left labels: right-aligned at x=632 (x=450..632 -> 182px)
    # Bar area: x=642..902 (width=260px -> 20.0 px per unit for 0..13.0)
    # Numeric values: left-aligned at x=912 (x=912..960 -> 48px)
    bar_x0 = 642.0
    bar_max_w = 260.0
    scale_max = 13.0
    px_per_unit = bar_max_w / scale_max  # 20.0

    ref_score = 11.81
    ref_x = bar_x0 + ref_score * px_per_unit  # 878.2

    y_start = 136.0
    row_step = 23.5
    bar_h = 15.5
    chart_bottom = y_start + (len(ABLATION_ROWS) - 1) * row_step + bar_h + 6.0  # 322.0

    # Vertical grid ticks (subtle)
    for tick in (0, 5, 10, 13):
        tx = bar_x0 + tick * px_per_unit
        if tick > 0:
            parts.append(
                f'  <line x1="{tx:.1f}" y1="133" x2="{tx:.1f}" y2="{chart_bottom:.1f}" '
                f'stroke="{t["edge"]}" stroke-width="1" stroke-opacity="0.55"/>'
            )
        parts.append(
            f'  <text x="{tx:.1f}" y="{chart_bottom + 17:.1f}" text-anchor="middle" '
            f'font-family="{FONT_MONO}" font-size="10" fill="{t["dim"]}">{tick}</text>'
        )

    # Bottom axis line
    parts.append(
        f'  <line x1="{bar_x0:.1f}" y1="{chart_bottom:.1f}" x2="{bar_x0 + bar_max_w:.1f}" '
        f'y2="{chart_bottom:.1f}" stroke="{t["edge"]}" stroke-width="1"/>'
    )

    # Render bars
    for i, (label, score, color_key, opacity, note) in enumerate(ABLATION_ROWS):
        y = y_start + i * row_step
        w = score * px_per_unit
        color = t[color_key]
        is_highlight = i in (0, 4)

        # Left label
        label_fill = t["text"] if is_highlight else t["muted"]
        label_weight = "600" if is_highlight else "400"
        parts.append(
            f'  <text x="632" y="{y + 11.6:.1f}" text-anchor="end" '
            f'font-family=\'{FONT_SANS}\' font-size="11.5" font-weight="{label_weight}" '
            f'fill="{label_fill}">{escape(label)}</text>'
        )

        # Background track
        parts.append(
            f'  <rect x="{bar_x0:.1f}" y="{y:.1f}" width="{bar_max_w:.1f}" height="{bar_h:.1f}" '
            f'rx="3.5" fill="{t["track_bg"]}"/>'
        )

        # Data bar
        parts.append(
            f'  <rect x="{bar_x0:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bar_h:.1f}" '
            f'rx="3.5" fill="{color}" fill-opacity="{opacity:.2f}"/>'
        )

        # Annotations for row 0 ("drop: 3.68 → 0.26") and row 4 ("−3.59" delta tag)
        if i == 0 and note:
            parts.append(
                f'  <text x="{bar_x0 + w - 8:.1f}" y="{y + 11.3:.1f}" text-anchor="end" '
                f'font-family="{FONT_MONO}" font-size="9.8" font-weight="600" '
                f'fill="{t["on_accent2"]}">{escape(note)}</text>'
            )
        elif i == 4 and note:
            # Draw clean gap indicator & pill between Baseline bar end (806.4) and DAgger ref (878.2)
            gap_mid = (bar_x0 + w + ref_x) / 2.0
            pill_w = 44.0
            parts.append(
                f'  <line x1="{bar_x0 + w + 2:.1f}" y1="{y + bar_h/2:.1f}" '
                f'x2="{ref_x - 2:.1f}" y2="{y + bar_h/2:.1f}" '
                f'stroke="{t["warn"]}" stroke-width="1" stroke-opacity="0.55" stroke-dasharray="2 2"/>'
            )
            parts.append(
                f'  <rect x="{gap_mid - pill_w/2:.1f}" y="{y + 0.8:.1f}" width="{pill_w:.1f}" '
                f'height="{bar_h - 1.6:.1f}" rx="3.5" fill="{t["panel"]}"/>'
            )
            parts.append(
                f'  <rect x="{gap_mid - pill_w/2:.1f}" y="{y + 0.8:.1f}" width="{pill_w:.1f}" '
                f'height="{bar_h - 1.6:.1f}" rx="3.5" fill="{t["warn"]}" '
                f'fill-opacity="{t["delta_fill_opacity"]}" stroke="{t["warn"]}" '
                f'stroke-opacity="{t["delta_stroke_opacity"]}" stroke-width="0.9"/>'
            )
            parts.append(
                f'  <text x="{gap_mid:.1f}" y="{y + 11.1:.1f}" text-anchor="middle" '
                f'font-family="{FONT_MONO}" font-size="9.5" font-weight="600" '
                f'fill="{t["warn"]}">{escape(note)}</text>'
            )

        # Numeric value column (right of track)
        val_fill = t["accent2"] if i == 0 else (t["warn"] if i == 4 else t["text"])
        val_weight = "700" if is_highlight else "500"
        parts.append(
            f'  <text x="912" y="{y + 11.6:.1f}" font-family="{FONT_MONO}" '
            f'font-size="11.5" font-weight="{val_weight}" fill="{val_fill}">{score:.2f}</text>'
        )

    # Vertical dashed reference line at 11.81 (drawn on top of tracks for crispness)
    parts.append(
        f'  <line x1="{ref_x:.1f}" y1="129" x2="{ref_x:.1f}" y2="{chart_bottom + 2:.1f}" '
        f'stroke="{t["text"]}" stroke-width="1.25" stroke-opacity="0.65" stroke-dasharray="4 3"/>'
    )
    parts.append(
        f'  <circle cx="{ref_x:.1f}" cy="129" r="2.2" fill="{t["text"]}" fill-opacity="0.8"/>'
    )
    parts.append(
        f'  <text x="{ref_x:.1f}" y="124" text-anchor="middle" font-family="{FONT_MONO}" '
        f'font-size="10" font-weight="600" fill="{t["text"]}">DAgger ckpt 11.81</text>'
    )

    return "\n".join(parts)


def render_remdm(theme_name: str) -> str:
    t = THEMES[theme_name]

    title_text = escape("Return-Weighted ELBO Fine-Tuning Degrades Masked Diffusion Planners")
    badge_text = escape("NeurIPS 2026 · BeNTo Workshop")
    subtitle_prefix = escape(
        "Craftax Classic (JAX · H=32) & MiniHack (PyTorch · H=64) · 25 ablation conditions × 3 seeds · Spearman "
    )
    footer_prefix = escape("MiniHack (PyTorch): DAgger ckpt 47.5% → Baseline RL ")
    footer_suffix = escape(" · zero-shot OOD transfer across held-out dungeon layouts")

    left_panel = build_left_panel(t)
    right_panel = build_right_panel(t)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="390" viewBox="0 0 1000 390" role="img" aria-label="Return-Weighted ELBO Fine-Tuning Degrades Masked Diffusion Planners — NeurIPS 2026 BeNTo Workshop">
  <title>Return-Weighted ELBO Fine-Tuning Degrades Masked Diffusion Planners</title>
  <defs>
    <linearGradient id="bg-grad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="{t["bg0"]}"/>
      <stop offset="100%" stop-color="{t["bg1"]}"/>
    </linearGradient>
  </defs>

  <style>
    .remask-halo {{
      animation: pulse-halo 3.2s ease-in-out infinite;
    }}
    .remask-chip {{
      animation: pulse-chip 3.2s ease-in-out infinite;
    }}
    .remask-arrow {{
      animation: dash-flow 3.4s linear infinite;
    }}
    @keyframes pulse-halo {{
      0%, 100% {{ stroke-opacity: 0.16; }}
      50% {{ stroke-opacity: 0.62; }}
    }}
    @keyframes pulse-chip {{
      0%, 100% {{ opacity: 0.88; }}
      50% {{ opacity: 1; }}
    }}
    @keyframes dash-flow {{
      from {{ stroke-dashoffset: 16.5; }}
      to {{ stroke-dashoffset: 0; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      .remask-halo, .remask-chip, .remask-arrow {{
        animation: none !important;
      }}
    }}
  </style>

  <!-- Outer card -->
  <rect x="0.5" y="0.5" width="999" height="389" rx="14" fill="url(#bg-grad)" stroke="{t["edge"]}" stroke-width="1"/>

  <!-- Header strip -->
  <text x="24" y="40" font-family='{FONT_SANS}' font-size="17" font-weight="600" letter-spacing="-0.01em" fill="{t["text"]}">{title_text}</text>

  <rect x="758" y="23" width="218" height="24" rx="12" fill="{t["accent"]}" fill-opacity="{t["pill_fill_opacity"]}" stroke="{t["accent"]}" stroke-opacity="{t["pill_stroke_opacity"]}" stroke-width="1"/>
  <text x="867" y="39" text-anchor="middle" font-family='{FONT_SANS}' font-size="11.5" font-weight="600" fill="{t["accent"]}">{badge_text}</text>

  <text x="24" y="62" font-family='{FONT_SANS}' font-size="12.5" fill="{t["muted"]}">{subtitle_prefix}<tspan font-family="{FONT_MONO}" font-weight="600" fill="{t["text"]}">ρ(KL, score) = −0.92</tspan></text>

  <!-- Left panel: ReMDM trajectory denoising & gradient diagnosis -->
{left_panel}

  <!-- Right panel: Craftax Classic ablation bar chart -->
{right_panel}

  <!-- Bottom footer -->
  <text x="24" y="374" font-family='{FONT_SANS}' font-size="11.5" fill="{t["muted"]}">{footer_prefix}<tspan font-weight="600" fill="{t["warn"]}">43.8%</tspan>{footer_suffix}</text>
</svg>
"""


def main() -> None:
    for theme in ("dark", "light"):
        out_path = OUT_DIR / f"remdm-bento-{theme}.svg"
        out_path.write_text(render_remdm(theme), encoding="utf-8")
        print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

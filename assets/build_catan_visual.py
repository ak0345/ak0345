#!/usr/bin/env python3
"""Generate dark and light SVGs visualising Mini-Catan Multi-Agent RL & The Conversion Gap.

Project: ak0345/catan-RL (KCL First-Class BSc Dissertation)
Outputs: catan-rl-dark.svg, catan-rl-light.svg (600 x 440)
"""

from __future__ import annotations

import math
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
        "bar_track": "#16202d",
        "token_bg": "#0b0f14",
        "glow_opacity": "0.09",
        # Subtle tinted hex fills on dark background
        "tile_wood": "#132924",
        "tile_brick": "#2a1b1d",
        "tile_sheep": "#152b29",
        "tile_wheat": "#292316",
        "tile_ore": "#182032",
        "tile_desert": "#1c1f24",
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
        "bar_track": "#e6ebf2",
        "token_bg": "#ffffff",
        "glow_opacity": "0.06",
        # Subtle tinted hex fills on light background
        "tile_wood": "#e2f3ec",
        "tile_brick": "#fae8e6",
        "tile_sheep": "#e1f4f0",
        "tile_wheat": "#fbf3dc",
        "tile_ore": "#e6ecfa",
        "tile_desert": "#eceff3",
    },
}

# 6-head DQN action heads (stylised relative Q-head activation)
DQN_HEADS = [
    {"label": "Player Trade", "weight": 0.88, "color": "accent2", "tag": "econ"},
    {"label": "Bank Trade", "weight": 0.79, "color": "accent2", "tag": "econ"},
    {"label": "Road", "weight": 0.66, "color": "accent", "tag": "expand"},
    {"label": "Dev Card", "weight": 0.52, "color": "accent", "tag": "card"},
    {"label": "Settlement", "weight": 0.34, "color": "amber", "tag": "VP ↓"},
    {"label": "End Turn", "weight": 0.28, "color": "dim", "tag": "pass"},
]


def hex_vertices(cx: float, cy: float, r: float) -> list[tuple[float, float]]:
    """Return 6 vertices of a pointy-top hexagon clockwise starting from top (-90 deg)."""
    verts: list[tuple[float, float]] = []
    for k in range(6):
        ang = math.radians(-90 + 60 * k)
        verts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return verts


def settlement_marker(
    x: float, y: float, fill: str, stroke: str, label: str = ""
) -> str:
    """Crisp mini-house polygon centered at (x, y)."""
    pts = [
        (x, y - 6.5),
        (x + 5.5, y - 1.5),
        (x + 5.5, y + 5.0),
        (x - 5.5, y + 5.0),
        (x - 5.5, y - 1.5),
    ]
    pts_str = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    return (
        f'<polygon points="{pts_str}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.5" stroke-linejoin="round"/>'
    )


def build_svg(mode: str) -> str:
    t = THEMES[mode]
    uid = f"ct-{mode}"

    parts: list[str] = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 440" '
        f'width="600" height="440" role="img" '
        f'aria-label="Mini-Catan Multi-Agent RL and The Conversion Gap: 7-Hex Board, 6-Head DQN, and Empirical Diagnostic">'
    )

    # Defs & CSS
    parts.append(
        f"""  <defs>
    <linearGradient id="{uid}-bg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{t['bg0']}"/>
      <stop offset="100%" stop-color="{t['bg1']}"/>
    </linearGradient>
    <radialGradient id="{uid}-glow-a" cx="15%" cy="10%" r="55%">
      <stop offset="0%" stop-color="{t['accent']}" stop-opacity="{t['glow_opacity']}"/>
      <stop offset="100%" stop-color="{t['accent']}" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="{uid}-glow-b" cx="85%" cy="85%" r="50%">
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
    .sec-hdr {{ font-size: 9.6px; font-weight: 600; letter-spacing: 0.45px; }}
    .sub-note {{ font-size: 9.5px; font-weight: 400; }}
    .tile-num {{ font-size: 10px; font-weight: 700; }}
    .tile-res {{ font-size: 7.2px; font-weight: 600; letter-spacing: 0.4px; }}
    .head-lbl {{ font-size: 10.5px; font-weight: 500; }}
    .head-tag {{ font-size: 8.8px; font-weight: 500; }}
    .badge-txt {{ font-size: 9.8px; font-weight: 500; }}
    .stat-big {{ font-size: 25px; font-weight: 700; letter-spacing: -0.5px; }}
    .stat-sub {{ font-size: 10.2px; font-weight: 400; }}
    .diag-hdr {{ font-size: 12.2px; font-weight: 600; }}
    .diag-txt {{ font-size: 10.1px; font-weight: 400; }}
    .legend-lbl {{ font-size: 9.5px; font-weight: 500; }}
    .footer {{ font-size: 10.3px; font-weight: 400; }}
    @keyframes {uid}-edge-pulse {{
      0%, 100% {{ stroke-opacity: 0.30; stroke-width: 5.5; }}
      50% {{ stroke-opacity: 0.85; stroke-width: 8.0; }}
    }}
    @keyframes {uid}-node-pulse {{
      0%, 100% {{ opacity: 0.18; transform: scale(1); }}
      50% {{ opacity: 0.55; transform: scale(1.45); }}
    }}
    .active-edge-glow {{
      animation: {uid}-edge-pulse 2.8s ease-in-out infinite;
    }}
    .active-node-ring {{
      transform-box: fill-box;
      transform-origin: center;
      animation: {uid}-node-pulse 2.8s ease-in-out infinite;
    }}
    @media (prefers-reduced-motion: reduce) {{
      .active-edge-glow {{ animation: none; stroke-opacity: 0.45; stroke-width: 6.5; }}
      .active-node-ring {{ animation: none; opacity: 0.30; }}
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
        f'  <text x="24" y="38" class="sans title" fill="{t["text"]}">'
        f"{escape('Mini-Catan Multi-Agent RL & The Conversion Gap')}</text>"
    )
    parts.append(
        f'  <text x="24" y="57" class="sans subtitle" fill="{t["muted"]}">'
        f"{escape('KCL First-Class BSc Dissertation · Custom Gym engine & 6-head self-play DQN')}</text>"
    )

    # Main Visual Panel (x=22..578, y=76..304)
    parts.append(
        f'  <rect x="22" y="76" width="556" height="228" rx="12" '
        f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    # Center divider between hex board and DQN architecture
    parts.append(
        f'  <line x1="312" y1="90" x2="312" y2="290" stroke="{t["edge"]}" stroke-width="1"/>'
    )

    # ---- LEFT PANEL: 7-Hex Mini-Catan Board ----
    parts.append(
        f'  <text x="36" y="95" class="mono sec-hdr" fill="{t["muted"]}">'
        f"{escape('7-HEX MINI-CATAN BOARD')}</text>"
    )

    board_cx = 167.0
    board_cy = 188.0
    R = 32.0
    d = math.sqrt(3.0) * R  # center-to-center distance for exact shared edges

    # Center + 6 surrounding tiles (angles 0, 60, 120, 180, 240, 300 deg)
    # 0=East, 60=SE, 120=SW, 180=West, 240=NW, 300=NE
    tiles = [
        {"name": "DESERT", "key": "tile_desert", "num": "7", "hot": False, "dx": 0.0, "dy": 0.0},
        {"name": "ORE", "key": "tile_ore", "num": "5", "hot": False, "dx": d * math.cos(math.radians(0)), "dy": d * math.sin(math.radians(0))},
        {"name": "BRICK", "key": "tile_brick", "num": "9", "hot": False, "dx": d * math.cos(math.radians(60)), "dy": d * math.sin(math.radians(60))},
        {"name": "SHEEP", "key": "tile_sheep", "num": "4", "hot": False, "dx": d * math.cos(math.radians(120)), "dy": d * math.sin(math.radians(120))},
        {"name": "WHEAT", "key": "tile_wheat", "num": "10", "hot": False, "dx": d * math.cos(math.radians(180)), "dy": d * math.sin(math.radians(180))},
        {"name": "WOOD", "key": "tile_wood", "num": "6", "hot": True, "dx": d * math.cos(math.radians(240)), "dy": d * math.sin(math.radians(240))},
        {"name": "WHEAT", "key": "tile_wheat", "num": "8", "hot": True, "dx": d * math.cos(math.radians(300)), "dy": d * math.sin(math.radians(300))},
    ]

    tile_verts: list[list[tuple[float, float]]] = []
    for tile in tiles:
        hx = board_cx + tile["dx"]
        hy = board_cy + tile["dy"]
        verts = hex_vertices(hx, hy, R)
        tile_verts.append(verts)
        pts_str = " ".join(f"{vx:.1f},{vy:.1f}" for vx, vy in verts)
        parts.append(
            f'  <polygon points="{pts_str}" fill="{t[tile["key"]]}" '
            f'stroke="{t["edge"]}" stroke-width="1.3" stroke-linejoin="round"/>'
        )
        # Dice number token
        num_color = t["warn"] if tile["hot"] else (t["dim"] if tile["num"] == "7" else t["text"])
        parts.append(
            f'  <circle cx="{hx:.1f}" cy="{hy - 3.5:.1f}" r="10" '
            f'fill="{t["token_bg"]}" stroke="{t["edge"]}" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{hx:.1f}" y="{hy + 0.1:.1f}" text-anchor="middle" '
            f'class="mono tile-num" fill="{num_color}">{tile["num"]}</text>'
        )
        # Subtle resource label below token
        parts.append(
            f'  <text x="{hx:.1f}" y="{hy + 16.5:.1f}" text-anchor="middle" '
            f'class="mono tile-res" fill="{t["muted"]}">{tile["name"]}</text>'
        )

    # Exact shared vertex references:
    # tile_verts[0] = Center (DESERT), [1] = East (ORE), [2] = SE (BRICK),
    # [3] = SW (SHEEP), [4] = West (WHEAT 10), [5] = NW (WOOD 6), [6] = NE (WHEAT 8)
    c_v = tile_verts[0]
    ore_v = tile_verts[1]
    sheep_v = tile_verts[3]
    wood_v = tile_verts[5]

    # Player 1 (DQN, accent):
    # Settlement 1 at Center top vertex c_v[0] (Wood 6 / Wheat 8 / Center)
    # Settlement 2 at Ore top vertex ore_v[0] (Wheat 8 / Ore 5)
    # Roads: c_v[0] -> c_v[1] (active glowing trade/expansion edge), c_v[1] -> ore_v[0], c_v[0] -> wood_v[1]?
    # Wait: check exact edge lengths so every road lies strictly along a hex edge (length R)!
    # c_v[0] -> c_v[1] is Center edge 0-1 (length R)
    # c_v[1] -> ore_v[0] is Wheat8/Ore5 shared edge (length R)
    # c_v[0] -> wood_v[1] is Wood6 edge 2-1 (length R)
    p1_edges = [
        (c_v[0], c_v[1], True),   # active animated edge
        (c_v[1], ore_v[0], False),
        (c_v[0], wood_v[1], False),
    ]
    p1_settlements = [c_v[0], ore_v[0]]

    # Player 2 (Opp, accent2):
    # Settlement 1 at Center bottom vertex c_v[3] (Sheep 4 / Brick 9 / Center)
    # Settlement 2 at Sheep top-left vertex sheep_v[5] (Wheat 10 / Sheep 4)
    # Roads: c_v[3] -> c_v[4] (length R), c_v[4] -> sheep_v[5] (length R), c_v[3] -> c_v[2] (length R)
    p2_edges = [
        (c_v[3], c_v[4], False),
        (c_v[4], sheep_v[5], False),
        (c_v[3], c_v[2], False),
    ]
    p2_settlements = [c_v[3], sheep_v[5]]

    # Sanity-check exact hex-edge geometry
    for (x1, y1), (x2, y2), _ in p1_edges + p2_edges:
        dist = math.hypot(x2 - x1, y2 - y1)
        assert abs(dist - R) < 1e-6, f"Road segment length {dist:.3f} != R ({R})"

    # Draw roads (under settlements)
    for (x1, y1), (x2, y2), is_active in p1_edges:
        if is_active:
            parts.append(
                f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{t["accent"]}" stroke-linecap="round" class="active-edge-glow"/>'
            )
        parts.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{t["accent"]}" stroke-width="3.4" stroke-linecap="round"/>'
        )
    for (x1, y1), (x2, y2), _ in p2_edges:
        parts.append(
            f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{t["accent2"]}" stroke-width="3.4" stroke-linecap="round"/>'
        )

    # Subtle animated pulse ring on Player 1's active frontier vertex
    fx, fy = c_v[0]
    parts.append(
        f'  <circle cx="{fx:.1f}" cy="{fy:.1f}" r="9.5" fill="none" '
        f'stroke="{t["accent"]}" stroke-width="1.5" class="active-node-ring"/>'
    )

    # Draw settlements
    for sx, sy in p1_settlements:
        parts.append("  " + settlement_marker(sx, sy, t["accent"], t["panel"]))
    for sx, sy in p2_settlements:
        parts.append("  " + settlement_marker(sx, sy, t["accent2"], t["panel"]))

    # Compact Board Legend (y=290)
    parts.append(
        f'  <g>\n'
        f'    <polygon points="73,281.5 77,285 77,289.5 69,289.5 69,285" fill="{t["accent"]}"/>\n'
        f'    <text x="83" y="289" class="sans legend-lbl" fill="{t["muted"]}">Player 1 · DQN</text>\n'
        f'    <polygon points="183,281.5 187,285 187,289.5 179,289.5 179,285" fill="{t["accent2"]}"/>\n'
        f'    <text x="193" y="289" class="sans legend-lbl" fill="{t["muted"]}">Player 2 · Opp</text>\n'
        f'  </g>'
    )

    # ---- RIGHT PANEL: 6-Head DQN Decomposition ----
    rx0 = 326
    parts.append(
        f'  <text x="{rx0}" y="95" class="mono sec-hdr" fill="{t["muted"]}">'
        f"{escape('6-HEAD DQN DECOMPOSITION')}</text>"
    )
    parts.append(
        f'  <text x="{rx0}" y="110" class="sans sub-note" fill="{t["dim"]}">'
        f"{escape('Stylised Q-head weights: trading vs. VP')}</text>"
    )

    bar_x = 408
    bar_w = 114
    bar_h = 8
    y_start = 128
    row_step = 21.5

    for idx, head in enumerate(DQN_HEADS):
        ry = y_start + idx * row_step
        fill_col = t[head["color"]]
        fw = bar_w * head["weight"]
        tag_col = t["amber"] if head["color"] == "amber" else t["dim"]
        parts.append(
            f'  <g>\n'
            f'    <text x="{rx0}" y="{ry + 3.2:.1f}" class="sans head-lbl" fill="{t["text"]}">'
            f'{escape(head["label"])}</text>\n'
            f'    <rect x="{bar_x}" y="{ry - 4:.1f}" width="{bar_w}" height="{bar_h}" rx="4" '
            f'fill="{t["bar_track"]}"/>\n'
            f'    <rect x="{bar_x}" y="{ry - 4:.1f}" width="{fw:.1f}" height="{bar_h}" rx="4" '
            f'fill="{fill_col}" fill-opacity="0.88"/>\n'
            f'    <text x="{bar_x + bar_w + 8}" y="{ry + 2.8:.1f}" class="mono head-tag" fill="{tag_col}">'
            f'{escape(head["tag"])}</text>\n'
            f'  </g>'
        )

    # Compact environment spec badge below the 6 heads (y=265..291)
    parts.append(
        f'  <rect x="{rx0}" y="265" width="238" height="26" rx="8" '
        f'fill="{t["bg0"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{rx0 + 119}" y="281.5" text-anchor="middle" class="mono badge-txt" '
        f'fill="{t["muted"]}">{escape("PyTorch · OpenAI Gym · 2P Self-Play")}</text>'
    )

    # ---- BOTTOM DIAGNOSTIC PANEL (x=22..578, y=316..398) ----
    parts.append(
        f'  <rect x="22" y="316" width="556" height="82" rx="12" '
        f'fill="{t["panel"]}" stroke="{t["edge"]}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="36" y="334" class="mono sec-hdr" fill="{t["muted"]}">'
        f"{escape('EMPIRICAL DIAGNOSTIC (HONEST EVALUATION)')}</text>"
    )

    # Left stat block
    parts.append(
        f'  <text x="36" y="369" class="sans stat-big" fill="{t["accent2"]}">88.9%</text>'
    )
    parts.append(
        f'  <text x="36" y="386" class="sans stat-sub" fill="{t["muted"]}">'
        f"{escape('Win rate vs. Random baseline')}</text>"
    )

    # Vertical divider
    parts.append(
        f'  <line x1="204" y1="342" x2="204" y2="388" stroke="{t["edge"]}" stroke-width="1"/>'
    )

    # Right insight block
    parts.append(
        f'  <text x="220" y="354" class="sans diag-hdr" fill="{t["amber"]}">'
        f"{escape('Conversion Gap vs. Greedy')}</text>"
    )
    parts.append(
        f'  <text x="220" y="371" class="sans diag-txt" fill="{t["muted"]}">'
        f"{escape('Sustains trading & resource inventories, yet fails')}</text>"
    )
    parts.append(
        f'  <text x="220" y="386" class="sans diag-txt" fill="{t["muted"]}">'
        f"{escape('to convert into wins — motivating world models.')}</text>"
    )

    # Footer
    parts.append(
        f'  <text x="300" y="420" text-anchor="middle" class="sans footer" fill="{t["muted"]}">'
        f"{escape('Next: vectorised JAX port for 3–4P emergent economy & world-model MARL.')}"
        f"</text>"
    )

    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    for mode in ("dark", "light"):
        out_path = OUT_DIR / f"catan-rl-{mode}.svg"
        svg = build_svg(mode)
        out_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {out_path} ({len(svg.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()

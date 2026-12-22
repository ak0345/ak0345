#!/usr/bin/env python3
"""Rebuild all dark/light SVG visual assets for the ak0345 GitHub profile and repos."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "build_hero.py",
    "build_remdm_visual.py",
    "build_masters_visual.py",
    "build_catan_visual.py",
]


def main() -> None:
    assets_dir = Path(__file__).resolve().parent
    for script_name in SCRIPTS:
        script_path = assets_dir / script_name
        if not script_path.is_file():
            raise FileNotFoundError(f"Expected asset builder script not found: {script_path}")
        print(f"Running {script_name}...")
        subprocess.run([sys.executable, str(script_path)], cwd=assets_dir, check=True)
    print("All SVG assets rebuilt successfully.")


if __name__ == "__main__":
    main()

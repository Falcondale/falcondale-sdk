"""
Regenerates the assessment report screenshots used in the docs, in light and
dark variants (selected on the page with Material's #only-light/#only-dark
image fragments).

    uv run python scripts/generate_assessment_screenshot.py
"""

import re
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.terminal_theme import SVG_EXPORT_THEME, TerminalTheme
from sklearn import datasets

from falcondale import Project

ASSETS = "docs/assets"


def rgb(hexstr: str) -> tuple[int, int, int]:
    h = hexstr.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


# Same ANSI slots as the dark export, darkened so they stay readable on white
LIGHT_THEME = TerminalTheme(
    rgb("#ffffff"),
    rgb("#111827"),
    [rgb(h) for h in ["#1f2937", "#b91c1c", "#4d7c0f", "#92400e", "#1d6fb8", "#a21caf", "#0e7490", "#374151"]],
    [rgb(h) for h in ["#6b7280", "#dc2626", "#15803d", "#b45309", "#2563eb", "#9333ea", "#0891b2", "#111827"]],
)


def main() -> None:
    X, y = datasets.make_circles(400, noise=0.08, factor=0.5, random_state=0)
    circles = pd.DataFrame(X, columns=["x", "y"]).assign(target=y)
    myproject = Project(circles, target="target")
    myproject.preprocess()
    assessment = myproject.assess()

    for filename, theme in [
        ("assessment-dark.svg", SVG_EXPORT_THEME),
        ("assessment-light.svg", LIGHT_THEME),
    ]:
        # 80 columns, the same width as the notebook repr and report()
        console = Console(width=80, record=True, legacy_windows=False)
        console.print(assessment)
        path = f"{ASSETS}/{filename}"
        console.save_svg(path, title="myproject.assess().report()", theme=theme)
        # Rich's SVG has a viewBox but no width/height, so browsers render it at a
        # small intrinsic size. Give it the viewBox size; the page scales it down
        # to the content width like the notebook reports.
        svg = Path(path).read_text()
        match = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
        assert match is not None
        width, height = match.groups()
        svg = svg.replace("<svg ", f'<svg width="{width}" height="{height}" ', 1)
        Path(path).write_text(svg)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

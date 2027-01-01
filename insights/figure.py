"""Render a portable, labelled comparison using only the standard library."""

import argparse
import csv
import math
from html import escape
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent


class Bar(NamedTuple):
    name: str
    value: float
    display: str
    detail: str


def read(source):
    with (HERE.parent / source).open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f, strict=True))
    if not records:
        raise ValueError(f"Empty table {source}")
    return records


def render(title, units, bars):
    values = [float(b.value) for b in bars]
    if not values or not all(math.isfinite(n) for n in values):
        raise ValueError("Expected a finite value for each comparison")
    left = min(0, *values)
    span = max(0, *values) - left or 1
    x0 = 314 - 433 * left / span
    height = 135 + 60 * len(bars)
    desc = " ".join(f"{b.name} {b.display} ({b.detail})." for b in bars)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" width="960" height="{height}" role="img" aria-labelledby="t d">',
        f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>',
        f'<rect width="960" height="{height}" rx="18" fill="#102b3f"/>',
        '<g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, text, size, color, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    label(32, 38, units.upper(), 16, "#89edcc", 700)
    label(32, 80, title, 28, "#ffffff", 700)
    svg.append('<path d="M32 101H928" stroke="#345368"/>')
    for i, b in enumerate(bars):
        y = 139 + i * 60
        dx = float(b.value) * 433 / span
        color = "#ffb49f" if dx < 0 else "#89edcc"
        label(32, y - 2, b.name, 19, "#f5fafc", 700)
        label(32, y + 19, b.detail, 15, "#c1d7e7")
        svg.append(
            f'<rect x="314" y="{y - 8}" width="433" height="16" rx="4" fill="#26495e"/>'
        )
        if dx:
            svg.append(
                f'<rect x="{min(x0, x0 + dx):.3f}" y="{y - 8}" width="{abs(dx):.3f}" height="16" rx="3" fill="{color}"/>'
            )
        svg.append(
            f'<path d="M{x0:.3f} {y - 13}v26" stroke="#d5e5f1" stroke-width="2"/>'
        )
        label(927, y + 7, b.display, 22, color, 700, "end")
    return "\n".join(svg + ["</g></svg>", ""])


def report(title, units, bars):
    parser = argparse.ArgumentParser(description=title)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--write", action="store_true", help="Refresh the chart in this folder"
    )
    group.add_argument(
        "--check", action="store_true", help="Compare the chart with the input records"
    )
    args = parser.parse_args()
    image = render(title, units, bars)
    dest = HERE / "result.svg"
    if args.write:
        dest.write_text(image, encoding="utf8", newline="\n")
    if args.check and dest.read_text(encoding="utf8") != image:
        raise SystemExit("The figure is stale. Review the data before using --write.")
    print(title)
    for b in bars:
        print(f"{b.name:<25} {b.display:>12}    {b.detail}")

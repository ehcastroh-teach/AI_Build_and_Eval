"""Shared drawing helpers for the expected-output images (deterministic, no clock, no random numbers).

WHY: a student compares their output with a picture, so the picture must look the same on every machine
and on every run. Everything here uses the Agg backend, a fixed font, a fixed figure size per call and a fixed
resolution, and `save_figure` writes the PNG without the "Software" text that matplotlib adds by default.

The two main helpers:
  table_figure(frame, ...)   a data frame drawn as a table (monospace text, numbers right-aligned)
  bar_figure(labels, values) a simple bar chart with the value printed on each bar
"""
from __future__ import annotations

import io
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window; must happen before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

DPI = 110
FONT = "DejaVu Sans Mono"
FONT_SIZE = 9.0
CHAR_W = 0.6 * FONT_SIZE / 72.0  # width of one monospace character, in inches
LINE_H = 0.205  # height of one text line, in inches
PAD_X = 0.07
PAD_Y = 0.05
HEADER_FILL = "#1f3a5f"
ZEBRA_FILL = "#f2f5f9"
EDGE = "#c9d2de"
TEXT = "#1b1f24"
MUTED = "#5a6572"
BAR = "#2f6b9a"

ILLUSTRATIVE_NOTE = "Computed from the illustrative recordings (made by a script, not by a model)."


def _style() -> None:
    """Fix the rc settings that change the look, so two machines draw the same pixels."""
    plt.rcParams.update({
        "font.family": [FONT], "font.size": FONT_SIZE, "figure.dpi": DPI, "savefig.dpi": DPI,
        "axes.unicode_minus": False, "text.color": TEXT,
    })


def _note_width(note: str | None) -> float:
    """The figure width (inches) a footnote needs: its characters at the footnote size, plus the margins."""
    return 0.0 if not note else len(note) * 0.6 * (FONT_SIZE - 1.5) / 72.0 + 0.5


def _title_width(title: str | None) -> float:
    """The figure width (inches) a bold title needs: its characters at the title size, plus the margins."""
    return 0.0 if not title else len(title) * 0.62 * (FONT_SIZE + 1) / 72.0 + 0.5


def _cell(value: object, fmt: str | None) -> tuple[str, bool]:
    """(text, right-align?) for one cell."""
    if value is None:
        return "None", False
    if isinstance(value, float) and value != value:
        return "", False
    if isinstance(value, bool):
        return str(value), False
    if isinstance(value, int):
        return f"{value:,}" if fmt is None and abs(value) >= 10000 else (fmt.format(value) if fmt else str(value)), True
    if isinstance(value, float):
        return (fmt.format(value) if fmt else f"{value:.2f}"), True
    return str(value), False


def table_figure(frame: pd.DataFrame, *, title: str | None = None, note: str | None = None, index: bool = True,
                 formats: dict[str, str] | None = None, wrap: int = 46, min_width: float = 4.2) -> Figure:
    """Draw a data frame as a table. Long text is wrapped at `wrap` characters. `formats` maps column to a format string."""
    _style()
    formats = formats or {}
    data = frame.reset_index() if index else frame
    headers = [str(c) for c in data.columns]
    grid: list[list[tuple[list[str], bool]]] = []
    columns_as_lists = [data[c].tolist() for c in data.columns]  # tolist() gives Python ints, floats and bools (iterrows would turn ints into floats)
    for row in zip(*columns_as_lists):
        cells = []
        for column, value in zip(data.columns, row):
            text, right = _cell(value, formats.get(str(column)))
            lines = textwrap.wrap(text, wrap) or [""]
            cells.append((lines, right))
        grid.append(cells)
    widths = []
    for j, header in enumerate(headers):
        longest = max([len(header), *(len(line) for row in grid for line in row[j][0])])
        widths.append(longest * CHAR_W + 2 * PAD_X)
    heights = [LINE_H + 2 * PAD_Y] + [max(len(cell[0]) for cell in row) * LINE_H + 2 * PAD_Y for row in grid]
    title_h = 0.34 if title else 0.0
    note_h = 0.28 if note else 0.0
    width = max(sum(widths) + 0.3, min_width, _note_width(note), _title_width(title))
    height = sum(heights) + title_h + note_h + 0.3
    fig = Figure(figsize=(round(width, 2), round(height, 2)), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    x0, y = 0.15, height - 0.15
    if title:
        ax.text(x0, y - 0.1, title, fontsize=FONT_SIZE + 1, fontweight="bold", va="center", ha="left")
        y -= title_h
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w)
    for i, h in enumerate(heights):
        top = y
        y -= h
        fill = HEADER_FILL if i == 0 else (ZEBRA_FILL if i % 2 == 0 else "white")
        ax.add_patch(Rectangle((x0, y), xs[-1] - x0, h, facecolor=fill, edgecolor=EDGE, linewidth=0.6))
        for j in range(len(widths)):
            if i == 0:
                lines, right, color, weight = [headers[j]], False, "white", "bold"
            else:
                (lines, right), color, weight = grid[i - 1][j], TEXT, "normal"
            for k, line in enumerate(lines):
                ty = top - PAD_Y - LINE_H * (k + 0.5)
                if right:
                    ax.text(xs[j + 1] - PAD_X, ty, line, ha="right", va="center", color=color, fontweight=weight)
                else:
                    ax.text(xs[j] + PAD_X, ty, line, ha="left", va="center", color=color, fontweight=weight)
    if note:
        ax.text(x0, 0.2, note, fontsize=FONT_SIZE - 1.5, color=MUTED, va="center", ha="left", style="italic")
    return fig


def bar_figure(labels: list[str], values: list[float], *, title: str, ylabel: str, ylim: tuple[float, float] | None = None,
               fmt: str = "{:.2f}", note: str | None = None, size: tuple[float, float] = (6.0, 3.6)) -> Figure:
    """A bar chart, one bar per label, with the value written above each bar."""
    _style()
    fig = Figure(figsize=size, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.12, 0.22 if note else 0.16, 0.85, 0.66])
    positions = list(range(len(labels)))
    bars = ax.bar(positions, values, color=BAR, width=0.6)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=FONT_SIZE + 1, fontweight="bold")
    if ylim:
        ax.set_ylim(*ylim)
    top = ax.get_ylim()[1]
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, min(value, top) + 0.01 * (top - ax.get_ylim()[0]), fmt.format(value),
                ha="center", va="bottom", fontsize=FONT_SIZE - 0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=EDGE, linewidth=0.5)
    ax.set_axisbelow(True)
    if note:
        fig.text(0.12, 0.04, note, fontsize=FONT_SIZE - 1.5, color=MUTED, style="italic")
    return fig


def histogram_figure(counts: dict[int, int], *, title: str, xlabel: str, note: str | None = None) -> Figure:
    """A bar chart of counts for the whole numbers 0, 1, 2, ... (for a simulated number of passes)."""
    fig = bar_figure([str(k) for k in counts], [float(v) for v in counts.values()], title=title,
                     ylabel="number of experiments", fmt="{:,.0f}", note=note)
    fig.axes[0].set_xlabel(xlabel)
    return fig


def text_figure(text: str, *, title: str | None = None, note: str | None = None, wrap: int = 78) -> Figure:
    """A block of monospace text (a prompt, a message), wrapped at `wrap` characters, on a light panel."""
    _style()
    lines: list[str] = []
    for raw in text.splitlines() or [""]:
        lines += textwrap.wrap(raw, wrap) or [""]
    title_h = 0.34 if title else 0.0
    note_h = 0.28 if note else 0.0
    width = max(4.2, max(len(line) for line in lines) * CHAR_W + 0.7, _note_width(note), _title_width(title))
    height = len(lines) * LINE_H + 2 * PAD_Y + title_h + note_h + 0.45
    fig = Figure(figsize=(round(width, 2), round(height, 2)), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    y = height - 0.15
    if title:
        ax.text(0.15, y - 0.1, title, fontsize=FONT_SIZE + 1, fontweight="bold", va="center", ha="left")
        y -= title_h
    panel_h = len(lines) * LINE_H + 2 * PAD_Y
    ax.add_patch(Rectangle((0.15, y - panel_h), width - 0.3, panel_h, facecolor=ZEBRA_FILL, edgecolor=EDGE, linewidth=0.6))
    for k, line in enumerate(lines):
        ax.text(0.15 + PAD_X + 0.05, y - PAD_Y - LINE_H * (k + 0.5), line, ha="left", va="center", color=TEXT)
    if note:
        ax.text(0.15, 0.2, note, fontsize=FONT_SIZE - 1.5, color=MUTED, va="center", ha="left", style="italic")
    return fig


def kv_figure(pairs: list[tuple[str, object]], *, title: str | None = None, note: str | None = None,
              columns: tuple[str, str] = ("variable", "value")) -> Figure:
    """Name and value pairs as a two-column table (a value that is not a number or a bool is shown as text)."""
    rows = [(k, v if isinstance(v, (bool, int, float, str)) else str(v)) for k, v in pairs]
    return table_figure(pd.DataFrame(rows, columns=list(columns)), title=title, note=note, index=False)


def save_figure(fig: Figure, target: Path) -> Path:
    """Write the figure as a PNG with no timestamp and no software tag, so two runs are byte-identical."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, format="png", dpi=DPI, metadata={"Software": None}, facecolor="white")
    return target


def same_image(a: bytes, b: bytes) -> bool:
    """True when two PNGs hold exactly the same pixels (same mode, same size, same decoded bytes).

    WHY: the pixels are what a student compares, but the PNG file bytes also depend on the deflate library inside
    Pillow, which differs by platform (the Windows and macOS wheels bundle zlib-ng, the Linux wheel uses the system
    zlib). The same picture is therefore a different file on each OS. Equal bytes are accepted at once; otherwise
    the decoded pixels must match exactly, with no tolerance, so a changed digit or a moved label still fails.
    """
    if a == b:
        return True
    from PIL import Image  # Pillow comes with matplotlib, which this module already needs

    with Image.open(io.BytesIO(a)) as first, Image.open(io.BytesIO(b)) as second:
        return first.mode == second.mode and first.size == second.size and first.tobytes() == second.tobytes()

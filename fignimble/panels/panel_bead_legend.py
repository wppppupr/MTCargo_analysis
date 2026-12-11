"""Standalone shared legend-only panel for the 6 cargo bead diameters."""

import pandas as pd
from matplotlib.lines import Line2D

try:
    from style import get_bead_style, get_mt_bead_style
except ImportError:  # pragma: no cover
    from fignimble.style import get_bead_style, get_mt_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

BEAD_ENTRIES = [
    ("beads06um", 0.63, r"0.63 $\mu$m"),
    ("beads1um", 1.18, r"1.18 $\mu$m"),
    ("beads3um", 3.37, r"3.37 $\mu$m"),
    ("beads5um", 5.00, r"5.0 $\mu$m"),
    ("beads7um", 7.24, r"7.24 $\mu$m"),
    ("beads20um", 20.0, r"20 $\mu$m"),
]


def _resolve_style(palette: str, d_um: float, bead_name: str) -> tuple[str, str]:
    if palette == "mt":
        return get_mt_bead_style(d_um=d_um, bead_name=bead_name)
    return get_bead_style(d_um=d_um, bead_name=bead_name)


def _resolve_ncol(fig, ncol, show_line: bool) -> int:
    n_items = len(BEAD_ENTRIES)
    if ncol is not None:
        return max(1, min(n_items, int(ncol)))
    w_mm = float(fig.get_figwidth()) * 25.4
    item_w = 22.0 if show_line else 19.5
    if w_mm >= 6.0 * item_w:
        return 6
    if w_mm >= 3.0 * item_w:
        return 3
    if w_mm >= 2.0 * item_w:
        return 2
    return 1


def source_data(ncol=None, show_line=False, palette="bead", title=None, frameon=False):
    rows = []
    for bname, d_um, label in BEAD_ENTRIES:
        color, marker = _resolve_style(palette, d_um, bname)
        rows.append({
            "bead_name": bname,
            "diameter_um": d_um,
            "color": color,
            "marker": marker,
            "label": label,
        })
    return pd.DataFrame(rows)


def draw(fig, ncol=None, show_line=False, palette="bead", title=None, frameon=False):
    """Draw a clean legend-only panel of all 6 cargo bead sizes, auto-wrapping by panel width."""
    ax = fig.add_subplot(111)
    ax.set_axis_off()

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    bg_col = "black" if dark else "white"

    eff_ncol = _resolve_ncol(fig, ncol, bool(show_line))
    handles = []
    for bname, d_um, label in BEAD_ENTRIES:
        color, marker = _resolve_style(palette, d_um, bname)
        handles.append(
            Line2D(
                [0], [0],
                color=color if show_line else "none",
                linestyle="-" if show_line else "none",
                marker=marker,
                markersize=4.8,
                markerfacecolor=color,
                markeredgecolor=edge_col,
                label=label,
            )
        )

    # Reorder handles from column-major (Matplotlib default) to natural row-major order
    ordered_handles = [handles[i] for col in range(eff_ncol) for i in range(col, len(handles), eff_ncol)]

    ax.legend(
        handles=ordered_handles,
        loc="center",
        ncol=eff_ncol,
        frameon=bool(frameon),
        title=title,
        facecolor=bg_col,
        handlelength=1.4 if show_line else 1.0,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.4,
        borderpad=0.2,
    )

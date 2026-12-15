"""Standalone legend-only panel for MT relative-angle distribution (BuGn palette)."""

import pandas as pd
from matplotlib.lines import Line2D

try:
    from style import get_mt_bead_style
except ImportError:  # pragma: no cover
    from fignimble.style import get_mt_bead_style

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


def _resolve_ncol(fig, ncol, n_items: int, show_line: bool) -> int:
    if ncol is not None:
        return max(1, min(n_items, int(ncol)))
    w_mm = float(fig.get_figwidth()) * 25.4
    item_w = 22.0 if show_line else 19.5
    if w_mm >= n_items * item_w:
        return n_items
    for cand in (4, 3, 2):
        if cand <= n_items and w_mm >= cand * item_w:
            return cand
    return 1


def source_data(ncol=None, show_line=True, show_uniform=True, title=None, frameon=False):
    """Return legend entries table matching panel_p_mt_theta_histogram.py."""
    rows = []
    iso_col = "#bbbbbb" if is_dark() else "#555555"
    if show_uniform:
        rows.append({
            "bead_name": "uniform",
            "diameter_um": float("nan"),
            "color": iso_col,
            "marker": "",
            "linestyle": "--",
            "label": r"Uniform $1/(2\pi)$",
        })
    for bname, d_um, label in BEAD_ENTRIES:
        color, marker = get_mt_bead_style(d_um=d_um, bead_name=bname)
        rows.append({
            "bead_name": bname,
            "diameter_um": d_um,
            "color": color,
            "marker": marker,
            "linestyle": "-" if show_line else "none",
            "label": label,
        })
    return pd.DataFrame(rows)


def draw(fig, ncol=None, show_line=True, show_uniform=True, title=None, frameon=False):
    """Draw a standalone legend-only panel matching panel_p_mt_theta_histogram.py."""
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111)
    ax.patch.set_alpha(0.0)
    ax.set_axis_off()

    dark = is_dark()
    iso_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    handles = []
    if show_uniform:
        handles.append(
            Line2D(
                [0], [0],
                color=iso_col,
                linestyle="--",
                label=r"Uniform $1/(2\pi)$",
            )
        )
    for bname, d_um, label in BEAD_ENTRIES:
        color, marker = get_mt_bead_style(d_um=d_um, bead_name=bname)
        handles.append(
            Line2D(
                [0], [0],
                color=color if show_line else "none",
                linestyle="-" if show_line else "none",
                marker=marker,
                markersize=3.8,
                markerfacecolor=color,
                markeredgecolor=color,
                label=label,
            )
        )

    eff_ncol = _resolve_ncol(fig, ncol, len(handles), bool(show_line))
    # Reorder handles from column-major (Matplotlib default) to row-major order
    ordered_handles = [handles[i] for col in range(eff_ncol) for i in range(col, len(handles), eff_ncol)]

    ax.legend(
        handles=ordered_handles,
        loc="center",
        ncol=eff_ncol,
        frameon=bool(frameon),
        title=title,
        facecolor=bg_col,
        handlelength=1.4 if (show_line or show_uniform) else 1.0,
        handletextpad=0.4,
        columnspacing=1.0,
        labelspacing=0.4,
        borderpad=0.2,
    )

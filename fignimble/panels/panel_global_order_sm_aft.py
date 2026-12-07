"""SM 3-category comparison of FOV-global structural AFT nematic, flow nematic, and flow polar order."""

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from style import get_bead_style

try:
    from panels.panel_global_order import EXP_CSV_CANDIDATES, _beeswarm_offsets, _fmt_diam
except ImportError:
    from panel_global_order import EXP_CSV_CANDIDATES, _beeswarm_offsets, _fmt_diam

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


def source_data():
    exp_path = next((p for p in EXP_CSV_CANDIDATES if p.exists()), None)
    if exp_path is None:
        return pd.DataFrame()
    return pd.read_csv(exp_path).sort_values("diameter_um").reset_index(drop=True)


def draw(fig):
    """Draw 3-category beeswarm comparison of S_AFT, S_flow, and Phi_flow across FOV."""
    ax = fig.add_subplot(111)
    exp_path = next((p for p in EXP_CSV_CANDIDATES if p.exists()), None)
    if exp_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nglobal_nematic_polar_order_experiments.csv\nRun analysis/calc_global_nematic_polar_order.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(exp_path).sort_values(["diameter_um", "exp_name"]).reset_index(drop=True)
    if "nematic_order_aft_fov" not in df.columns:
        ax.text(
            0.5, 0.5,
            "Missing column 'nematic_order_aft_fov'\nRun analysis/calc_global_nematic_polar_order.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    ax.axhline(1.0, color=ref_col, linestyle=":", alpha=0.55, zorder=0)
    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.35, zorder=0)

    diams = df["diameter_um"].to_numpy(dtype=float)
    if dark:
        categories = [
            (0.0, "nematic_order_aft_fov", "#34D399", 0.25, "#6EE7B7", "#6EE7B7"),
            (1.0, "nematic_order", "#FB923C", 0.25, "#FDBA74", "#FDBA74"),
            (2.0, "polar_order", "#A78BFA", 0.25, "#C4B5FD", "#C4B5FD"),
        ]
    else:
        categories = [
            (0.0, "nematic_order_aft_fov", "#A7F3D0", 0.50, "#10B981", "#059669"),
            (1.0, "nematic_order", "#FED7AA", 0.50, "#F97316", "#EA580C"),
            (2.0, "polar_order", "#DDD6FE", 0.50, "#8B5CF6", "#7C3AED"),
        ]

    for cat_x, col_name, fill_col, fill_alpha, stroke_col, text_col in categories:
        vals = df[col_name].to_numpy(dtype=float)
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0

        ax.boxplot(
            [vals],
            positions=[cat_x],
            widths=0.54,
            whis=(0, 100),
            showfliers=False,
            patch_artist=True,
            manage_ticks=False,
            boxprops=dict(
                facecolor=to_rgba(fill_col, fill_alpha),
                edgecolor=to_rgba(stroke_col, 0.85),
                zorder=2,
            ),
            whiskerprops=dict(color=stroke_col, alpha=0.85, zorder=2),
            capprops=dict(color=stroke_col, alpha=0.85, zorder=2),
            medianprops=dict(color=stroke_col, zorder=5),
        )

        x_offs = _beeswarm_offsets(vals, diams)
        for i, row in df.iterrows():
            bname = str(row["bead_name"]) if "bead_name" in df.columns else None
            color, marker = get_bead_style(d_um=row["diameter_um"], bead_name=bname)
            ax.plot(
                cat_x + float(x_offs[i]),
                float(vals[i]),
                linestyle="none",
                marker=marker,
                markersize=4.3,
                markerfacecolor=color,
                markeredgecolor=edge_col,
                alpha=0.92,
                zorder=4,
            )

        ax.text(
            cat_x, 1.07,
            rf"${mean:.2f} \pm {sd:.2f}$",
            ha="center", va="center", color=text_col, zorder=5,
        )

    bead_entries = (
        df[["bead_name", "diameter_um"]]
        .drop_duplicates()
        .sort_values("diameter_um")
    )
    handles = []
    for _, r in bead_entries.iterrows():
        bname = str(r["bead_name"])
        d_um = float(r["diameter_um"])
        color, marker = get_bead_style(d_um=d_um, bead_name=bname)
        handles.append(
            Line2D(
                [0], [0],
                linestyle="none",
                marker=marker,
                markersize=4.3,
                markerfacecolor=color,
                markeredgecolor=edge_col,
                label=rf"{_fmt_diam(d_um)} $\mu$m",
            )
        )

    ax.legend(
        handles=handles,
        loc="lower left",
        ncol=2,
        framealpha=0.88,
        markerscale=0.85,
        handlelength=1.0,
        handletextpad=0.35,
        columnspacing=0.7,
        facecolor=bg_col,
    )

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([
        "AFT Nematic\n" + r"$S_{\mathrm{AFT}}$",
        "Flow Nematic\n" + r"$S_{\mathrm{flow}}$",
        "Flow Polar\n" + r"$\Phi_{\mathrm{flow}}$",
    ])
    for tick_label, (_, _, _, _, _, text_col) in zip(ax.get_xticklabels(), categories):
        tick_label.set_color(text_col)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.04, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Global Order Parameter (FOV)")

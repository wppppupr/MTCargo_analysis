"""Panel (d): Normalized potential well-depth retention relative to 0.63 um cargo."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import COLOR_CARGO, COLOR_MT, get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "effective_potential_landscape_vs_cargo_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data():
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw_on_ax(ax, df: pd.DataFrame):
    """Draw normalized well-depth retention Delta U(x) / Delta U(0.63 um) on a provided Axes."""
    df = df.sort_values("rc_over_xi").reset_index(drop=True)
    x = 2.0 * df["rc_over_xi"].to_numpy(dtype=float)
    mt_norm = df["dU_mt_norm"].to_numpy(dtype=float)
    cargo_norm = df["dU_cargo_norm"].to_numpy(dtype=float)

    dark = is_dark()
    edge_col = "white" if dark else "black"
    bg_col = "black" if dark else "white"
    ref_col = "#bbbbbb" if dark else "#555555"

    ax.axhline(0.0, color="#888888", linestyle="-", alpha=0.5, zorder=1)
    ax.axhline(1.0, color=ref_col, linestyle=":", alpha=0.6, zorder=1)
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)

    ax.fill_between(
        x, cargo_norm, mt_norm,
        color="#ffcccc", alpha=0.25, edgecolor="none", zorder=1,
    )

    ax.plot(x, mt_norm, linestyle="--", color=COLOR_MT, zorder=3)

    yerr_norm = None
    if "dU_cargo_norm_ci_lo" in df.columns and "dU_cargo_norm_ci_hi" in df.columns:
        err_lo = np.maximum(0.0, cargo_norm - df["dU_cargo_norm_ci_lo"].to_numpy(dtype=float))
        err_hi = np.maximum(0.0, df["dU_cargo_norm_ci_hi"].to_numpy(dtype=float) - cargo_norm)
        yerr_norm = [err_lo, err_hi]

    ax.plot(x, cargo_norm, linestyle="-", color=COLOR_CARGO, zorder=4)
    ax.errorbar(x, cargo_norm, yerr=yerr_norm, fmt="none", ecolor=COLOR_CARGO, capsize=2.5, zorder=4)

    offsets = {
        "beads06um": (7, 5, "left", "bottom"),
        "beads1um": (7, 6, "left", "bottom"),
        "beads3um": (2, 12, "left", "bottom"),
        "beads7um": (6, 6, "left", "bottom"),
        "beads5um": (7, 5, "left", "bottom"),
        "beads20um": (0, 10, "center", "bottom"),
    }

    for _, r in df.iterrows():
        bname = str(r["bead_name"])
        d_um = float(r["diameter_um"])
        _, marker = get_bead_style(d_um=d_um, bead_name=bname)
        xv = 2.0 * float(r["rc_over_xi"])
        ym = float(r["dU_mt_norm"])
        yc = float(r["dU_cargo_norm"])

        ax.plot(
            xv, ym,
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=bg_col, markeredgecolor=COLOR_MT, zorder=4,
        )
        ax.plot(
            xv, yc,
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=COLOR_CARGO, markeredgecolor=edge_col, zorder=5,
        )

        dx, dy, ha, va = offsets.get(bname, (6, 5, "left", "bottom"))
        ax.annotate(
            rf"{_fmt_diam(d_um)} $\mu$m",
            xy=(xv, ym),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=COLOR_MT,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    r20 = df[df["bead_name"] == "beads20um"]
    if not r20.empty:
        r20_row = r20.iloc[0]
        x20 = 2.0 * float(r20_row["rc_over_xi"])
        y20_m = float(r20_row["dU_mt_norm"])
        y20_c = float(r20_row["dU_cargo_norm"])
        ax.annotate(
            "",
            xy=(x20, y20_c),
            xytext=(x20, y20_m),
            arrowprops=dict(arrowstyle="<->", color=COLOR_CARGO, lw=1.0),
            zorder=5,
        )
        ax.text(
            x20 * 1.11,
            0.5 * (y20_m + y20_c),
            f"MT: {100.0 * y20_m:.0f}%\nCargo: {100.0 * y20_c:.0f}%",
            color=COLOR_CARGO,
            ha="left",
            va="center",
            zorder=5,
        )

    handles = [
        Patch(facecolor="#ffcccc", alpha=0.35, edgecolor="none", label="Excess cargo loss"),
        Line2D(
            [0], [0], color=COLOR_MT, linestyle="--", marker="o", markersize=4.5,
            markerfacecolor=bg_col, markeredgecolor=COLOR_MT,
            label=r"$\Delta\tilde{U}_{\mathrm{MT}}(x) / \Delta\tilde{U}_{\mathrm{MT}}(0.63)$",
        ),
        Line2D(
            [0], [0], color=COLOR_CARGO, linestyle="-", marker="o", markersize=4.5,
            markerfacecolor=COLOR_CARGO, markeredgecolor=edge_col,
            label=r"$\Delta\tilde{U}_{\mathrm{cargo}}(x) / \Delta\tilde{U}_{\mathrm{cargo}}(0.63)$",
        ),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=r"$2R_c / \xi = 1$"),
    ]

    ax.set_xscale("log")
    ax.set_xlim(0.09, 8.8)
    ax.set_ylim(-0.12, 1.32)
    ax.set_xlabel(r"Dimensionless Cargo Diameter $2R_c / \xi$")
    ax.set_ylabel(r"Normalized Depth $\Delta\tilde{U} / \Delta\tilde{U}(0.63\,\mu\mathrm{m})$")
    ax.legend(handles=handles, loc="upper right", framealpha=0.88, markerscale=0.85, handlelength=1.4, facecolor=bg_col)


def draw(fig):
    """Draw normalized well-depth retention vs 2R_c / xi."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\neffective_potential_landscape_vs_cargo_summary.csv\nRun analysis/plot_potential_landscape_vs_convolution.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    draw_on_ax(ax, pd.read_csv(csv_path))

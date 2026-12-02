"""Fignimble panel showing observed P_cargo(theta) vs size-specific empirical circular convolution."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

try:
    from style import COLOR_NEMATIC, COLOR_TOTAL, get_bead_style
except ImportError:  # pragma: no cover
    from fignimble.style import COLOR_NEMATIC, COLOR_TOTAL, get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parents[2]
CURVES_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_curves_B36.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_curves_B36.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/empirical_convolution_curves_B36.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "empirical_convolution_curves_B36.csv",
]
BEAD_ORDER = ["beads06um", "beads1um", "beads3um", "beads5um", "beads7um", "beads20um"]


def _resolve_csv():
    return next((p for p in CURVES_CSV_CANDIDATES if p.exists()), None)


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(show_common_06: bool = False):
    csv_path = _resolve_csv()
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def _plot_bead_on_ax(
    ax,
    sub: pd.DataFrame,
    bead_name: str,
    show_xlabel: bool,
    show_ylabel: bool,
    show_legend: bool,
    show_common_06: bool = False,
):
    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    conv_col = "#F8FAFC" if dark else COLOR_TOTAL
    iso_col = "#94A3B8" if dark else "#777777"
    bg_col = "black" if dark else "white"

    d_um = float(sub["diameter_um"].iloc[0])
    color, marker = get_bead_style(d_um=d_um, bead_name=bead_name)
    x = sub["theta_rad"].to_numpy(dtype=float)
    p_iso = float(sub["p_iso"].iloc[0]) if "p_iso" in sub.columns else 1.0 / (2.0 * np.pi)

    ax.axhline(p_iso, color=iso_col, linestyle=":", zorder=1)
    if "pdf_cargo_ci_low" in sub.columns and "pdf_cargo_ci_high" in sub.columns:
        ax.fill_between(
            x,
            sub["pdf_cargo_ci_low"].to_numpy(dtype=float),
            sub["pdf_cargo_ci_high"].to_numpy(dtype=float),
            color=color,
            alpha=0.18,
            edgecolor="none",
            zorder=2,
        )

    ax.plot(
        x, sub["pdf_cargo"].to_numpy(dtype=float),
        marker=marker, markersize=2.8, markeredgecolor=edge_col,
        color=color, linestyle="-", zorder=4,
    )
    ax.plot(
        x, sub["pdf_conv_size"].to_numpy(dtype=float),
        linestyle="--", color=conv_col, zorder=5,
    )
    if show_common_06 and "pdf_conv_06um" in sub.columns:
        ax.plot(
            x, sub["pdf_conv_06um"].to_numpy(dtype=float),
            linestyle="-.", color=COLOR_NEMATIC, zorder=3,
        )

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0.0, 0.85)
    ax.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    if show_xlabel:
        ax.set_xlabel(r"$\theta_{\mathrm{pt}} = \theta_{\mathbf{v}} - \theta_{\mathbf{u}}$ [rad]")
    if show_ylabel:
        ax.set_ylabel(r"Probability Density [$\mathrm{rad}^{-1}$]")

    badge_handle = Line2D(
        [0], [0],
        marker=marker, linestyle="none", markersize=4.4,
        markerfacecolor=color, markeredgecolor=edge_col,
        label=rf"{_fmt_diam(d_um)} $\mu$m",
    )
    badge_leg = ax.legend(
        handles=[badge_handle],
        loc="upper left",
        frameon=True,
        facecolor=bg_col,
        edgecolor=color,
        framealpha=0.90,
        handlelength=1.0,
        handletextpad=0.4,
        borderpad=0.3,
    )

    if show_legend:
        ax.add_artist(badge_leg)
        curve_handles = [
            Line2D([0], [0], color=edge_col, marker="o", markersize=3.2,
                   markerfacecolor="#7f7f7f", markeredgecolor=edge_col,
                   linestyle="-", label=r"$P_{\mathrm{cargo}}$ (Obs.)"),
            Line2D([0], [0], color=conv_col, linestyle="--",
                   label=r"$K_{\mathrm{emp}}(R_c)*\widetilde{P}_{\mathrm{MT}}$"),
        ]
        if show_common_06:
            curve_handles.append(
                Line2D([0], [0], color=COLOR_NEMATIC, linestyle="-.",
                       label=r"$K_{\mathrm{emp}}(0.63)*\widetilde{P}_{\mathrm{MT}}$")
            )
        ax.legend(
            handles=curve_handles,
            loc="upper right",
            frameon=True,
            facecolor=bg_col,
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.3,
        )


def draw_single(
    fig,
    bead_name: str,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
    show_legend: bool = False,
    show_common_06: bool = False,
):
    """Draw observed vs size-specific empirical circular convolution distribution for one cargo size."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv()
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nempirical_convolution_curves_B36.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    sub = df[df["bead_name"] == bead_name].sort_values("theta_rad")
    if sub.empty:
        ax.text(0.5, 0.5, f"No data for {bead_name}", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    _plot_bead_on_ax(ax, sub, bead_name, show_xlabel, show_ylabel, show_legend, show_common_06=show_common_06)


def draw(fig, show_common_06: bool = False):
    """Draw 2x3 comparison of P_cargo vs size-specific K_emp(R_c) * ~P_MT across all 6 cargo sizes."""
    csv_path = _resolve_csv()
    if csv_path is None:
        ax = fig.add_subplot(111)
        ax.text(
            0.5, 0.5,
            "Missing:\nempirical_convolution_curves_B36.csv\nRun analysis/verify_empirical_convolution.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    for idx, (ax, bname) in enumerate(zip(axes.flat, BEAD_ORDER)):
        sub = df[df["bead_name"] == bname].sort_values("theta_rad")
        if sub.empty:
            ax.set_axis_off()
            continue
        _plot_bead_on_ax(
            ax, sub, bname,
            show_xlabel=(idx // 3 == 1),
            show_ylabel=(idx % 3 == 0),
            show_legend=(idx == 2),
            show_common_06=show_common_06,
        )

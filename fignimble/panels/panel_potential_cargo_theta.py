"""Panel (b): Observed cargo dimensionless potential U_cargo(theta) = -ln(P_cargo / P_iso)."""

from pathlib import Path

import numpy as np
import pandas as pd
from style import get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_curves_B36.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_curves_B36.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_landscape_vs_cargo_curves_B36.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "effective_potential_landscape_vs_cargo_curves_B36.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(show_legend=False, axis_labels=True):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path)


def draw_on_ax(ax, df: pd.DataFrame, show_legend=False, axis_labels=True):
    """Draw observed cargo effective potential U_cargo(theta) with 95% CI on a provided Axes."""
    dark = is_dark()
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    ax.axhline(0.0, color=ref_col, linestyle="--", alpha=0.7, zorder=1, label=r"Isotropic ($\tilde{U}=0$)")
    ax.axvline(0.0, color="#888888", linestyle=":", alpha=0.5, zorder=1)

    for d_um, grp in df.groupby("diameter_um", sort=True):
        grp = grp.sort_values("theta_rad")
        bname = str(grp["bead_name"].iloc[0]) if "bead_name" in grp.columns else None
        color, marker = get_bead_style(d_um=d_um, bead_name=bname)
        x = grp["theta_rad"].to_numpy(dtype=float)
        y = grp["U_cargo"].to_numpy(dtype=float)
        valid = np.isfinite(y)
        if not np.any(valid):
            continue

        if "U_cargo_ci_lo" in grp.columns and "U_cargo_ci_hi" in grp.columns:
            y_lo = grp["U_cargo_ci_lo"].to_numpy(dtype=float)
            y_hi = grp["U_cargo_ci_hi"].to_numpy(dtype=float)
            v_ci = valid & np.isfinite(y_lo) & np.isfinite(y_hi)
            ax.fill_between(x[v_ci], y_lo[v_ci], y_hi[v_ci], color=color, alpha=0.14, edgecolor="none", zorder=2)

        ax.plot(
            x[valid],
            y[valid],
            marker=marker,
            linestyle="-",
            markersize=3.0,
            color=color,
            label=rf"{_fmt_diam(d_um)} $\mu$m",
            zorder=4,
        )

    ax.set_xlim(-np.pi, np.pi)
    ax.set_xticks([-np.pi, -0.5 * np.pi, 0.0, 0.5 * np.pi, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
    ax.set_ylim(-2,1.5)#ax.set_ylim(-3.1, 5.6)
    if axis_labels:
        ax.set_xlabel(r"Relative Angle $\theta = \theta_{\mathbf{v}} - \theta_{\mathbf{u}}$ [rad]")
        ax.set_ylabel(r"Cargo Potential $\tilde{U}_{\mathrm{cargo}}(\theta)$")
    if show_legend:
        ax.legend(
            loc="upper center",
            ncol=2,
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.4,
            columnspacing=0.9,
            facecolor=bg_col,
        )


def draw(fig, show_legend=False, axis_labels=True):
    """Draw observed cargo effective potential U_cargo(theta)."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\neffective_potential_landscape_vs_cargo_curves_B36.csv\nRun analysis/plot_potential_landscape_vs_convolution.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    draw_on_ax(ax, pd.read_csv(csv_path), show_legend=show_legend, axis_labels=axis_labels)

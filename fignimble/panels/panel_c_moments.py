"""Single-axis angular moments (m1 = <cos theta>, m2 = <cos 2theta>) vs R_c / xi."""

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from style import METRIC_PALETTE

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False


ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "gvm_moments_and_potential_summary.csv",
    ROOT / "figure" / "gvm_moments_and_potential_summary.csv",
]


def source_data():
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig):
    """Draw single-axis 1st and 2nd moments (m1 = <cos theta>, m2 = <cos 2theta>) with direct labels."""
    ax = fig.add_subplot(111)

    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ngvm_moments_and_potential_summary.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    x = df["rc_over_xi"].to_numpy(dtype=float)

    dark = is_dark()
    c1 = "#F8FAFC" if dark else METRIC_PALETTE[0]
    c2 = METRIC_PALETTE[1]

    m1 = df["m1_cos_theta"].to_numpy(dtype=float)
    m1_lo = df["m1_ci_low"].to_numpy(dtype=float)
    m1_hi = df["m1_ci_high"].to_numpy(dtype=float)

    m2 = df["m2_cos_2theta"].to_numpy(dtype=float)
    m2_lo = df["m2_ci_low"].to_numpy(dtype=float)
    m2_hi = df["m2_ci_high"].to_numpy(dtype=float)

    x_lock = 45.0 * np.pi / 512.0
    x_bulk = 45.0 * np.pi / 128.0
    ax.axhline(0.0, color="#666666", linestyle="--", alpha=0.7, zorder=1)
    ax.axvline(x_lock, color="#888888", linestyle=":", alpha=0.7, zorder=1)
    ax.axvline(x_bulk, color="#888888", linestyle="-.", alpha=0.7, zorder=1)

    m1_err = [np.clip(m1 - m1_lo, 0.0, None), np.clip(m1_hi - m1, 0.0, None)]
    m2_err = [np.clip(m2 - m2_lo, 0.0, None), np.clip(m2_hi - m2, 0.0, None)]

    ax.errorbar(
        x, m1, yerr=m1_err, marker="o", linestyle="-", markersize=3.5,
        color=c1, ecolor=c1, capsize=2.2, zorder=4,
    )
    ax.errorbar(
        x, m2, yerr=m2_err, marker="s", linestyle="--", markersize=3.5,
        color=c2, ecolor=c2, capsize=2.2, zorder=4,
    )

    handles = [
        Line2D([0], [0], color=c1, marker="o", linestyle="-", markersize=3.5, label=r"$\langle \cos\theta \rangle$"),
        Line2D([0], [0], color=c2, marker="s", linestyle="--", markersize=3.5, label=r"$\langle \cos 2\theta \rangle$"),
    ]
    ax.legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        markerscale=0.85,
        handlelength=1.4,
        handletextpad=0.4,
        labelspacing=0.25,
        borderpad=0.1,
    )

    ax.set_xscale("log")
    ax.set_xlim(0.045, 3.2)
    ax.set_ylim(-0.22, 0.50)
    ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
    ax.set_ylabel("Angular Moments")

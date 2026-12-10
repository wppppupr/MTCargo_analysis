"""Single-axis GvM coupling parameters (kappa_1, kappa_2) vs 2R_c / xi."""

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

import importlib.util as _importlib_util

_xhelper_spec = _importlib_util.spec_from_file_location(
    "_xi_perp_helper_local", Path(__file__).resolve().parent / "_xi_perp_helper.py"
)
_xhelper = _importlib_util.module_from_spec(_xhelper_spec)
_xhelper_spec.loader.exec_module(_xhelper)
get_x_arrays = _xhelper.get_x_arrays
set_log_x_axis = _xhelper.set_log_x_axis
sort_df_by_x_mode = _xhelper.sort_df_by_x_mode


ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/gvm_moments_and_potential_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "gvm_moments_and_potential_summary.csv",
    ROOT / "figure" / "gvm_moments_and_potential_summary.csv",
]


def source_data(x_mode="xi", xscale="log", xlim=None):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, x_mode="xi", xscale="log", xlim=None):
    """Draw single-axis GvM coupling parameters (kappa_1, kappa_2) with direct labels."""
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

    df_out = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, _, xlabel, _ = get_x_arrays(df_out, x_mode=x_mode)

    dark = is_dark()
    c1 = "#F8FAFC" if dark else METRIC_PALETTE[0]
    c2 = METRIC_PALETTE[1]

    k1 = df_out["kappa_1_gvm"].to_numpy(dtype=float)
    k1_lo = df_out["kappa_1_ci_low"].to_numpy(dtype=float)
    k1_hi = df_out["kappa_1_ci_high"].to_numpy(dtype=float)

    k2 = df_out["kappa_2_gvm"].to_numpy(dtype=float)
    k2_lo = df_out["kappa_2_ci_low"].to_numpy(dtype=float)
    k2_hi = df_out["kappa_2_ci_high"].to_numpy(dtype=float)

    ax.axhline(0.0, color="#666666", linestyle="--", alpha=0.7, zorder=1)
    if x_mode == "xi_perp":
        ax.axvline(1.0, color="#888888", linestyle="-.", alpha=0.6, zorder=1)
    # x_lock = 45.0 * np.pi / 512.0
    # x_bulk = 45.0 * np.pi / 128.0
    ax.axvline(1, color="#888888", linestyle=":", alpha=0.7, zorder=1)
    # ax.axvline(x_bulk, color="#888888", linestyle="-.", alpha=0.7, zorder=1)

    k1_err = [np.clip(k1 - k1_lo, 0.0, None), np.clip(k1_hi - k1, 0.0, None)]
    k2_err = [np.clip(k2 - k2_lo, 0.0, None), np.clip(k2_hi - k2, 0.0, None)]

    ax.errorbar(
        x, k1, yerr=k1_err, marker="o", linestyle="-", markersize=3.5,
        color=c1, ecolor=c1, capsize=2.2, zorder=4,
    )
    ax.errorbar(
        x, k2, yerr=k2_err, marker="s", linestyle="--", markersize=3.5,
        color=c2, ecolor=c2, capsize=2.2, zorder=4,
    )

    handles = [
        Line2D([0], [0], color=c1, marker="o", linestyle="-", markersize=3.5, label=r"$\kappa_1$"),
        Line2D([0], [0], color=c2, marker="s", linestyle="--", markersize=3.5, label=r"$\kappa_2$"),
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

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 6.4), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim,
    )
    ax.set_ylim(-0.48, 0.95)
    ax.set_ylabel(r"Coupling $\kappa_1, \kappa_2$")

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
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ROOT / "data_processing_inequality_summary.csv",
]


def source_data(x_mode="xi", xscale="log", xlim=None):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, x_mode="xi", xscale="log", xlim=None):
    """Draw model-free Data Processing Inequality hierarchy: D_KL <= D_MT."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ndata_processing_inequality_summary.csv\nRun analysis/calc_data_processing_inequality.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, xerr_val, xlabel, ref_lbl = get_x_arrays(df, x_mode=x_mode)
    d_mt = df["D_MT_total"].to_numpy(dtype=float)
    d_kl = df["D_KL_obs"].to_numpy(dtype=float)

    col_dkl = COLOR_CARGO
    col_dmt = COLOR_MT
    edge_col = "white" if is_dark() else "black"
    bg_col = "black" if is_dark() else "white"
    ref_col = "#bbbbbb" if is_dark() else "#555555"

    ax.fill_between(
        x, d_mt, 10.0,
        color="#ffcccc", alpha=0.22, edgecolor="none", zorder=1,
    )
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)

    yerr_dmt = df["D_MT_total_sem"].to_numpy(dtype=float) if "D_MT_total_sem" in df.columns else None

    ax.plot(x, d_mt, linestyle="--", color=col_dmt, zorder=3)
    ax.errorbar(x, d_mt, yerr=yerr_dmt, xerr=xerr_val, fmt="none", ecolor=col_dmt, capsize=2.5, zorder=3)

    yerr_dkl = None
    if "D_KL_obs_ci_low" in df.columns and "D_KL_obs_ci_high" in df.columns:
        lo = np.maximum(1e-4, df["D_KL_obs_ci_low"].to_numpy(dtype=float))
        hi = df["D_KL_obs_ci_high"].to_numpy(dtype=float)
        yerr_dkl = [np.maximum(0.0, d_kl - lo), np.maximum(0.0, hi - d_kl)]

    ax.plot(x, d_kl, linestyle="-", color=col_dkl, zorder=4)
    ax.errorbar(x, d_kl, yerr=yerr_dkl, xerr=xerr_val, fmt="none", ecolor=col_dkl, capsize=2.5, zorder=4)

    for i, r in df.iterrows():
        bname = str(r["bead_name"]) if "bead_name" in df.columns else None
        _, marker = get_bead_style(d_um=r["diameter_um"], bead_name=bname)
        xv = float(x[i])
        ax.plot(
            xv, r["D_MT_total"],
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=bg_col, markeredgecolor=col_dmt, zorder=4,
        )
        ax.plot(
            xv, r["D_KL_obs"],
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=col_dkl, markeredgecolor=edge_col, zorder=5,
        )

    handles = [
        Patch(facecolor="#ffcccc", alpha=0.35, edgecolor="none", label=r"Forbidden ($D^\mathrm{c}_{\mathrm{KL}} > D^\mathrm{MT}_{\mathrm{KL}}$)"),
        Line2D([0], [0], color=col_dmt, linestyle="--", marker="o", markersize=4.5,
               markerfacecolor=bg_col, markeredgecolor=col_dmt, label=r"$D^\mathrm{MT}_{\mathrm{KL}}$ (Virtual MT footprint)"),
        Line2D([0], [0], color=col_dkl, linestyle="-", marker="o", markersize=4.5,
               markerfacecolor=col_dkl, markeredgecolor=edge_col, label=r"$D^\mathrm{c}_{\mathrm{KL}}$ (Observed cargo, 95% CI)"),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=ref_lbl),
    ]

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.08, 6.6), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim,
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 6.0)
    ax.set_ylabel("KL Divergence [nats]")
    #ax.legend(handles=handles, loc="lower left", framealpha=0.88, markerscale=0.85, handlelength=1.4)

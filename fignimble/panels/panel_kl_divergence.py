from pathlib import Path
import numpy as np
import pandas as pd
from style import COLOR_CARGO, COLOR_POLAR, COLOR_NEMATIC, COLOR_RESIDUAL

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
    ROOT / "figure" / "per_point_v_dot_u" / "gvm_moments_and_potential_summary.csv",
    ROOT / "figure" / "gvm_moments_and_potential_summary.csv",
]


def source_data(x_mode="xi", xscale="log", xlim=None):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, x_mode="xi", xscale="log", xlim=None):
    """Draw 3-term KL divergence decomposition (D_KL_total, D_KL_1, D_KL_2, Delta_D_ge3) vs 2R_c / xi."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(0.5, 0.5, "Missing:\ngvm_moments_and_potential_summary.csv",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, _, xlabel, ref_lbl = get_x_arrays(df, x_mode=x_mode)

    series = [
        ("D_KL_total", "D_KL_total_ci_low", "D_KL_total_ci_high", COLOR_CARGO, "o", "-", r"$D_{\mathrm{KL}}^{\mathrm{c, total}}$"),
        ("D_KL_1_polar", "D_KL_1_ci_low", "D_KL_1_ci_high", COLOR_POLAR, "s", "--", r"$D_{\mathrm{KL}}^{\mathrm{c, (1)}}$ (polar)"),
        ("D_KL_2_nematic", "D_KL_2_ci_low", "D_KL_2_ci_high", COLOR_NEMATIC, "^", "-.", r"$D_{\mathrm{KL}}^{\mathrm{c, (2)}}$ (nematic)"),
        ("Delta_D_ge3_residual", "Delta_D_ge3_ci_low", "Delta_D_ge3_ci_high", COLOR_RESIDUAL, "D", ":", r"$\Delta D_{\mathrm{KL}}^{\mathrm{c, (\geq 3)}}$ (residual)"),
    ]

    x_lock = 2.0 * 45.0 * np.pi / 512.0
    x_bulk = 2.0 * 45.0 * np.pi / 128.0
    #ax.axvline(x_lock, color="#888888", linestyle=":", alpha=0.7, zorder=1, label=r"$x_{\mathrm{lock}} \approx 0.55$")
    ax.axvline(1.0, color="#888888", linestyle="-.", alpha=0.7, zorder=1, label=ref_lbl)

    for col_val, col_lo, col_hi, color, marker, ls, label in series:
        y = df[col_val].to_numpy(dtype=float)
        y_lo = df[col_lo].to_numpy(dtype=float)
        y_hi = df[col_hi].to_numpy(dtype=float)
        yerr = [np.clip(y - y_lo, 0.0, None), np.clip(y_hi - y, 0.0, None)]
        ax.errorbar(x, y, yerr=yerr, marker=marker, linestyle=ls, markersize=3.5,
                    color=color, ecolor=color, capsize=2.2, label=label, zorder=4)

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 6.4), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim,
    )
    ax.set_ylim(0, 0.35)
    ax.set_ylabel("KL Divergence [nats]")
    #ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", framealpha=0.88, markerscale=0.85, handlelength=1.4, facecolor="white")

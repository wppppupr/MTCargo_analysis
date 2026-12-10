"""Single-axis angular moments (m1 = <cos theta>, m2 = <cos 2theta>) vs 2R_c / xi."""

from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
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


def source_data(x_mode="xi", xscale="log", xlim=None, yscale="linear", ylim=None, show_guides=False):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, x_mode="xi", xscale="log", xlim=None, yscale="linear", ylim=None, show_guides=False):
    """Draw single-axis 1st and 2nd moments (m1 = <cos theta>, m2 = <cos 2theta>) with direct labels."""
    if yscale not in ("linear", "log"):
        raise ValueError(f"Unknown yscale: {yscale!r} (expected 'linear' or 'log')")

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

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, _, xlabel, _ = get_x_arrays(df, x_mode=x_mode)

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
    if yscale == "linear":
        ax.axhline(0.0, color="#666666", linestyle="--", alpha=0.7, zorder=1)
    ax.axvline(1, color="#888888", linestyle=":", alpha=0.7, zorder=1)
    #ax.axvline(x_bulk, color="#888888", linestyle="-.", alpha=0.7, zorder=1)

    if yscale == "log":
        m1_lo_p = np.clip(m1_lo, 1e-3, m1)
        m2_lo_p = np.clip(m2_lo, 1e-3, m2)
    else:
        m1_lo_p = m1_lo
        m2_lo_p = m2_lo

    m1_err = [np.clip(m1 - m1_lo_p, 0.0, None), np.clip(m1_hi - m1, 0.0, None)]
    m2_err = [np.clip(m2 - m2_lo_p, 0.0, None), np.clip(m2_hi - m2, 0.0, None)]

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
    legend_ncol = 1

    if show_guides:
        y_bot = float(ylim[0]) if ylim is not None else (1e-2 if yscale == "log" else -0.22)
        y_top = float(ylim[1]) if ylim is not None else (0.70 if yscale == "log" else 0.50)

        if x_mode == "xi_perp":
            xg1 = np.linspace(0.65, 2.65, 80)
            yg1 = 1.0 * np.exp(-xg1)
            xg2 = np.linspace(0.15, 1.05, 80)
            yg2 = 0.095 * np.exp(-2.0 * xg2)
        else:
            xg1 = np.linspace(float(x[0]), min(float(x[-1]), float(x[0]) + 2.0), 80)
            yg1 = (2.0 * float(m1[0]) * np.exp(float(x[0]))) * np.exp(-xg1)
            xg2 = np.linspace(float(x[0]), min(float(x[-1]), float(x[0]) + 1.0), 80)
            yg2 = (0.35 * float(m2[0]) * np.exp(2.0 * float(x[0]))) * np.exp(-2.0 * xg2)

        v1 = (yg1 >= y_bot * 1.02) & (yg1 <= y_top * 0.95)
        v2 = (yg2 >= y_bot * 1.02) & (yg2 <= y_top * 0.95)

        if np.any(v1):
            ax.plot(xg1[v1], yg1[v1], color=c1, linestyle="-.", alpha=0.8, zorder=2)
        if np.any(v2):
            ax.plot(xg2[v2], yg2[v2], color=c2, linestyle="-.", alpha=0.8, zorder=2)

        if x_mode == "xi_perp":
            g1_lbl = r"$\propto e^{-2R_c/\xi_\perp}$"
            g2_lbl = r"$\propto e^{-2(2R_c/\xi_\perp)}$"
        elif x_mode == "x_eff":
            g1_lbl = r"$\propto e^{-x_{\mathrm{eff}}}$"
            g2_lbl = r"$\propto e^{-2x_{\mathrm{eff}}}$"
        else:
            g1_lbl = r"$\propto e^{-2R_c/\xi}$"
            g2_lbl = r"$\propto e^{-2(2R_c/\xi)}$"

        handles.extend([
            Line2D([0], [0], color=c1, linestyle="-.", alpha=0.8, label=g1_lbl),
            Line2D([0], [0], color=c2, linestyle="-.", alpha=0.8, label=g2_lbl),
        ])
        legend_ncol = 2

    ax.legend(
        handles=handles,
        loc="upper right",
        ncol=legend_ncol,
        frameon=False,
        markerscale=0.85,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.75,
        labelspacing=0.25,
        borderpad=0.1,
    )

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 6.4), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim,
    )
    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (1e-2, 0.70)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (-0.22, 0.50)))
    ax.set_ylabel("Moments")

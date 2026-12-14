"""Effective potential well depth Delta U_eff vs dimensionless diameter 2R_c / xi."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

try:
    from style import (
        COLOR_CARGO,
        COLOR_NEMATIC,
        COLOR_POLAR,
        COLOR_TOTAL,
        get_bead_style,
    )
except ImportError:  # pragma: no cover
    from fignimble.style import (
        COLOR_CARGO,
        COLOR_NEMATIC,
        COLOR_POLAR,
        COLOR_TOTAL,
        get_bead_style,
    )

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


ROOT = Path(__file__).resolve().parents[2]
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/per_point_delta_U_vs_rc_xi.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "per_point_delta_U_vs_rc_xi.csv",
]
DECOMP_CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_depth_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_depth_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/effective_potential_depth_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "effective_potential_depth_summary.csv",
]


def _resolve_csv(candidates):
    return next((p for p in candidates if p.exists()), None)


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(yscale="linear", show_fit=False, x_mode="xi", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    csv_path = _resolve_csv(CSV_CANDIDATES)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, yscale="linear", show_fit=False, x_mode="xi", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    """Draw empirical Delta U_tilde_eff vs 2R_c / xi (or 2R_c / xi_perp) with optional exponential decay fit."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv(CSV_CANDIDATES)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\nper_point_delta_U_vs_rc_xi.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"
    line_col = "#aaaaaa" if dark else "#444444"
    bg_col = "black" if dark else "white"

    x, xerr_arr, xlabel, ref_lbl = get_x_arrays(df, x_mode=x_mode)
    if x_mode == "xi_perp":
        txt_x = 9.8
        fit_span = (0.11, 9.0)
    elif x_mode == "x_eff":
        txt_x = 0.96
        fit_span = (0.11, 0.90)
    else:
        txt_x = 6.70
        fit_span = (0.10, 6.0)
    if xlim is not None:
        txt_x = min(txt_x, float(xlim[1]) * 0.96)
    y = df["delta_U_eff"].to_numpy(dtype=float)
    lo = df["delta_U_ci_low"].to_numpy(dtype=float)
    hi = df["delta_U_ci_high"].to_numpy(dtype=float)

    if yscale == "log":
        y_bot, y_top = 0.05, 4.0
        lo_plot = np.clip(lo, 1e-3, y)
        hi_plot = np.maximum(hi, y)
    else:
        y_bot, y_top = -0.15, 2.65
        lo_plot = np.minimum(lo, y)
        hi_plot = np.maximum(hi, y)

    yerr_low = np.maximum(y - lo_plot, 0.0)
    yerr_high = np.maximum(hi_plot - y, 0.0)

    if dark:
        align_bg, align_fg = "#4c1d24", "#f4a6b0"
        noise_bg, noise_fg = "#1e2f44", "#9ec0e6"
        span_alpha = 0.45
    else:
        align_bg, align_fg = "#fcedea", "#8c2d38"
        noise_bg, noise_fg = "#e9eff6", "#3b526b"
        span_alpha = 0.55

    ax.axhspan(1.0, y_top, facecolor=align_bg, edgecolor="none", alpha=span_alpha, zorder=0)
    ax.axhspan(y_bot, 1.0, facecolor=noise_bg, edgecolor="none", alpha=span_alpha, zorder=0)

    if yscale == "linear":
        ax.axhline(0.0, color="#888888", linestyle="-", zorder=1)
    ax.axhline(1.0, color=COLOR_CARGO, linestyle=":", alpha=0.8, zorder=1)
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)

    y_lbl_hi, y_lbl_lo = (1.12, 0.89) if yscale == "log" else (1.07, 0.93)
    ax.text(txt_x, y_lbl_hi, "Alignment-\ndominated", ha="right", va="bottom", color=align_fg, zorder=2)
    ax.text(txt_x, y_lbl_lo, "Noise-\ndominated", ha="right", va="top", color=noise_fg, zorder=2)

    fit_lam = None
    if show_fit and len(x) >= 3:
        try:
            from scipy.optimize import curve_fit

            def _exp_decay(xv, u0, lam):
                return u0 * np.exp(-xv / lam)

            popt, _ = curve_fit(_exp_decay, x, y, p0=[float(np.max(y)), 1.0], maxfev=5000)
            xf = np.geomspace(fit_span[0], fit_span[1], 200)
            yf = _exp_decay(xf, *popt)
            ax.plot(xf, yf, "--", color=line_col, alpha=0.75, zorder=2)
            fit_lam = float(popt[1])
        except Exception:
            fit_lam = None

    if fit_lam is None:
        ax.plot(x, y, "-", color=line_col, alpha=0.65, zorder=2)

    label_offsets = {
        "beads06um": (8, 6, "left", "bottom"),
        "beads1um": (-8, -10, "right", "top"),
        "beads3um": (8, 8, "left", "bottom"),
        "beads7um": (-7, -10, "right", "top"),
        "beads5um": (8, 10, "left", "bottom"),
        "beads20um": (0, 12, "center", "bottom"),
    }

    for i, row in df.iterrows():
        bead = str(row["bead_name"])
        d_um = float(row["diameter_um"])
        color, marker = get_bead_style(d_um=d_um, bead_name=bead)
        x_i = float(x[i])
        y_i = float(y[i])
        xerr_i = float(xerr_arr[i]) if (xerr_arr is not None and pd.notna(xerr_arr[i])) else None

        ax.errorbar(
            x_i,
            y_i,
            xerr=xerr_i,
            yerr=[[yerr_low[i]], [yerr_high[i]]],
            fmt=marker,
            color=color,
            ecolor=color,
            markersize=4.6,
            markeredgecolor=edge_col,
            capsize=2.5,
            zorder=4,
        )

        dx, dy, ha, va = label_offsets.get(bead, (6, 6, "left", "bottom"))
        ax.annotate(
            rf"{_fmt_diam(d_um)} $\mu$m",
            xy=(x_i, y_i),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            color=color,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    handles = [
        Line2D(
            [0], [0],
            color=line_col if fit_lam is None else "none",
            linestyle="-" if fit_lam is None else "none",
            marker="o", markersize=4.5,
            markerfacecolor="#7f7f7f", markeredgecolor=edge_col,
            label=r"$\Delta\tilde{U}_{\mathrm{eff}}$ (95% CI)",
        ),
    ]
    if fit_lam is not None:
        handles.append(
            Line2D(
                [0], [0], color=line_col, linestyle="--", alpha=0.75,
                label=rf"Exp fit ($\lambda = {fit_lam:.2f}$)",
            )
        )
    handles.extend([
        Line2D(
            [0], [0], color=COLOR_CARGO, linestyle=":", alpha=0.8,
            label=r"$\Delta\tilde{U}_{\mathrm{eff}} = 1\,(\zeta_r D^\mathrm{eff}_r)$",
        ),
        Line2D(
            [0], [0], color=ref_col, linestyle="-.", alpha=0.7,
            label=ref_lbl,
        ),
    ])

    if yscale == "log":
        ax.set_yscale("log")
    ax.set_ylim(y_bot, y_top)
    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 7.2), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim, axis_labels=axis_labels,
    )
    if axis_labels:
        ax.set_ylabel(r"Effective Potential Depth $\Delta\tilde{U}_{\mathrm{eff}}$")
    if show_legend:
        ax.legend(
            handles=handles,
            loc="upper right",
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.4,
            facecolor=bg_col,
        )


def draw_decomposition(fig, show_legend=True, axis_labels=True):
    """Draw empirical barrier vs GvM barrier and polar/nematic decomposition."""
    ax = fig.add_subplot(111)
    csv_path = _resolve_csv(DECOMP_CSV_CANDIDATES)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\neffective_potential_depth_summary.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    dark = is_dark()
    total_col = "#F8FAFC" if dark else COLOR_TOTAL
    ref_col = "#bbbbbb" if dark else "#555555"
    bg_col = "black" if dark else "white"

    x = 2.0 * df["rc_over_xi"].to_numpy(dtype=float)
    series = [
        ("du_emp_bar", "du_emp_bar_ci_lo", "du_emp_bar_ci_hi", "o", COLOR_CARGO, "-", "Empirical barrier"),
        ("du_gvm_bar", "du_gvm_bar_ci_lo", "du_gvm_bar_ci_hi", "s", total_col, "--", "GvM total barrier"),
        ("du_gvm_polar", "du_gvm_polar_ci_lo", "du_gvm_polar_ci_hi", "^", COLOR_POLAR, "-.", r"Polar ($\kappa_1$)"),
        ("du_gvm_nematic", "du_gvm_nematic_ci_lo", "du_gvm_nematic_ci_hi", "D", COLOR_NEMATIC, ":", r"Nematic ($\kappa_2$)"),
    ]

    ax.axhline(0.0, color="#888888", linestyle="-", zorder=1)
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)

    for col, lo_col, hi_col, marker, color, ls, label in series:
        y = df[col].to_numpy(dtype=float)
        lo = df[lo_col].to_numpy(dtype=float)
        hi = df[hi_col].to_numpy(dtype=float)
        yerr = [np.maximum(y - lo, 0.0), np.maximum(hi - y, 0.0)]
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt=f"{marker}{ls}",
            color=color,
            ecolor=color,
            markersize=3.5,
            capsize=2.2,
            label=label,
            zorder=4,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.09, 6.6)
    if axis_labels:
        ax.set_xlabel(r"Dimensionless Cargo Diameter $2R_c / \xi$")
        ax.set_ylabel(r"Effective Potential Depth $\Delta\tilde{U}_{\mathrm{eff}}$")
    if show_legend:
        ax.legend(
            loc="upper right",
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.4,
            facecolor=bg_col,
        )

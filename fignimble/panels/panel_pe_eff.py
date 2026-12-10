"""Effective 1-step Peclet number Pe_eff = v_eff * dt / sigma vs dimensionless cargo diameter."""

import importlib.util as _importlib_util
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

try:
    from style import get_bead_style
except ImportError:  # pragma: no cover
    from fignimble.style import get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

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
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_summary.csv"),
    Path("/Volumes/data-1/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/pe_eff_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "pe_eff_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(x_mode="xi_perp", xscale="log", xlim=None, yscale="linear", ylim=None):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, x_mode="xi_perp", xscale="log", xlim=None, yscale="linear", ylim=None):
    """Draw 1-step effective Peclet number Pe_eff = v_eff * dt / sigma vs scaled diameter."""
    if yscale not in ("linear", "log"):
        raise ValueError(f"Unknown yscale: {yscale!r} (expected 'linear' or 'log')")

    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\npe_eff_summary.csv\nRun analysis/calc_pe_eff.py",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, xerr_arr, xlabel, ref_lbl = get_x_arrays(df, x_mode=x_mode)
    y = df["pe_eff"].to_numpy(dtype=float)

    dark = is_dark()
    edge_col = "white" if dark else "#222222"
    ref_col = "#bbbbbb" if dark else "#555555"
    line_col = "#aaaaaa" if dark else "#444444"

    if yscale == "linear":
        ax.axhline(0.0, color="#888888", linestyle="--", alpha=0.6, zorder=1)
    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)
    ax.plot(x, y, "-", color=line_col, alpha=0.65, zorder=2)

    if xscale == "linear":
        if yscale == "log":
            annot_off = {
                "beads06um": (4, 18, "left", "bottom"),
                "beads1um":  (2, -32, "left", "top"),
                "beads3um":  (12, 10, "left", "bottom"),
                "beads7um":  (10, 6, "left", "bottom"),
                "beads5um":  (10, 8, "left", "bottom"),
                "beads20um": (8, 12, "left", "bottom"),
            }
        else:
            annot_off = {
                "beads06um": (6, 16, "left", "bottom"),
                "beads1um":  (2, -32, "left", "top"),
                "beads3um":  (12, 10, "left", "bottom"),
                "beads7um":  (10, 6, "left", "bottom"),
                "beads5um":  (10, 8, "left", "bottom"),
                "beads20um": (0, 17, "center", "bottom"),
            }
    elif yscale == "log":
        annot_off = {
            "beads06um": (7, 14, "left", "bottom"),
            "beads1um":  (7, -10, "left", "top"),
            "beads3um":  (4, 10, "left", "bottom"),
            "beads7um":  (-7, -10, "right", "top"),
            "beads5um":  (7, 8, "left", "bottom"),
            "beads20um": (0, 22, "center", "bottom"),
        }
    else:
        annot_off = {
            "beads06um": (7, 14, "left", "bottom"),
            "beads1um":  (-6, -12, "right", "top"),
            "beads3um":  (6, 12, "left", "bottom"),
            "beads7um":  (7, 6, "left", "bottom"),
            "beads5um":  (7, 8, "left", "bottom"),
            "beads20um": (0, 17, "center", "bottom"),
        }

    has_yerr = "pe_eff_ci_low" in df.columns and "pe_eff_ci_high" in df.columns
    for i, r in df.iterrows():
        bname = str(r["bead_name"])
        color, marker = get_bead_style(d_um=r["diameter_um"], bead_name=bname)
        xv = float(x[i])
        yv = float(y[i])
        xerr_i = float(xerr_arr[i]) if (xerr_arr is not None and pd.notna(xerr_arr[i])) else None
        yerr_i = None
        if has_yerr:
            lo_raw = float(r["pe_eff_ci_low"])
            lo = max(1e-3, lo_raw) if yscale == "log" else lo_raw
            hi = float(r["pe_eff_ci_high"])
            yerr_i = [[max(0.0, yv - lo)], [max(0.0, hi - yv)]]

        ax.errorbar(
            xv, yv, yerr=yerr_i, xerr=xerr_i,
            fmt=marker, color=color, ecolor=color,
            markersize=4.6, markeredgecolor=edge_col, capsize=2.5, zorder=4,
        )
        dx, dy, ha_s, va_s = annot_off.get(bname, (6, 6, "left", "bottom"))
        ax.annotate(
            rf"{_fmt_diam(r['diameter_um'])} $\mu$m",
            xy=(xv, yv),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha_s,
            va=va_s,
            color=color,
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=0, shrinkB=3),
            zorder=5,
        )

    handles = [
        Line2D([0], [0], color=line_col, linestyle="-", marker="o", markersize=4.5,
               markerfacecolor="#7f7f7f", markeredgecolor=edge_col,
               label=r"$\mathrm{Pe}_{\mathrm{eff}} = v_{\mathrm{eff}}\Delta t / \sigma$ (95% CI)"),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=ref_lbl),
    ]
    _ = handles

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 7.2), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim,
    )
    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (2e-2, 1.8)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(*(tuple(ylim) if ylim is not None else (-0.38, 1.38)))
    ax.set_ylabel(r"Effective Péclet Number $\mathrm{Pe}_{\mathrm{eff}} = v_{\mathrm{eff}}\Delta t / \sigma_{\perp}$")

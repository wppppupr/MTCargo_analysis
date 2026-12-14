from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from style import get_bead_style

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
    ROOT / "figure" / "data_processing_inequality_summary.csv",
    ROOT / "data_processing_inequality_summary.csv",
]


def _fmt_diam(d_um: float) -> str:
    v = float(d_um)
    if abs(v - 5.0) < 0.05:
        return "5.0"
    if abs(v - 20.0) < 0.5:
        return "20"
    return f"{v:.2f}"


def source_data(yscale="linear", x_mode="xi", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)


def draw(fig, yscale="linear", x_mode="xi", xscale="log", xlim=None, show_legend=False, axis_labels=True):
    """Draw model-free information transfer efficiency eta = D_KL / D_MT vs 2R_c / xi (or xi_perp)."""
    ax = fig.add_subplot(111)
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        ax.text(
            0.5, 0.5,
            "Missing:\ndata_processing_inequality_summary.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        return

    df = sort_df_by_x_mode(pd.read_csv(csv_path), x_mode=x_mode)
    x, xerr_arr, xlabel, ref_lbl = get_x_arrays(df, x_mode=x_mode)
    y = df["info_efficiency_D_KL_over_D_MT"].to_numpy(dtype=float)

    edge_col = "white" if is_dark() else "#222222"
    ref_col = "#bbbbbb" if is_dark() else "#555555"
    line_col = "#aaaaaa" if is_dark() else "#444444"

    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)
    ax.plot(x, y, "-", color=line_col, alpha=0.65, zorder=2)

    if yscale == "log":
        annot_off = {
            "beads06um": (6, -14, "left", "top"),
            "beads1um":  (8, 8, "left", "bottom"),
            "beads3um":  (8, 8, "left", "bottom"),
            "beads7um":  (-7, -10, "right", "top"),
            "beads5um":  (7, 10, "left", "bottom"),
            "beads20um": (0, -10, "center", "top"),
        }
        ax.set_yscale("log")
        ax.set_ylim(1.5e-3, 0.35)
    else:
        annot_off = {
            "beads06um": (2, 10, "left", "top"),
            "beads1um":  (4, 4, "left", "bottom"),
            "beads3um":  (8, 10, "left", "bottom"),
            "beads7um":  (-7, -3, "right", "top"),
            "beads5um":  (7, 12, "left", "bottom"),
            "beads20um": (3, 10, "left", "top"),
        }
        ax.set_ylim(0.0, 0.20)

    has_yerr = "eta_info_ci_low" in df.columns and "eta_info_ci_high" in df.columns

    for i, r in df.iterrows():
        bname = str(r["bead_name"]) if "bead_name" in df.columns else None
        color, marker = get_bead_style(d_um=r["diameter_um"], bead_name=bname)
        xv = float(x[i])
        yv = float(r["info_efficiency_D_KL_over_D_MT"])
        xerr_i = float(xerr_arr[i]) if xerr_arr is not None else None
        yerr_i = None
        if has_yerr:
            lo = max(1e-4 if yscale == "log" else 0.0, float(r["eta_info_ci_low"]))
            hi = float(r["eta_info_ci_high"])
            yerr_i = [[max(0.0, yv - lo)], [max(0.0, hi - yv)]]

        ax.errorbar(
            xv, yv, yerr=yerr_i, xerr=xerr_i,
            fmt=marker, color=color, ecolor=color,
            markersize=4.6, markeredgecolor=edge_col, capsize=2.5, zorder=4,
        )
        dx, dy, ha_s, va_s = annot_off.get(bname, (5, 4, "left", "center"))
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
               markerfacecolor="#7f7f7f", markeredgecolor=edge_col, label=r"$\eta = D^\mathrm{c}_{\mathrm{KL}} / D^\mathrm{MT}_{\mathrm{KL}}$ (95% CI)"),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=ref_lbl),
    ]

    set_log_x_axis(
        ax, x_mode, xlabel, xlim_xi=(0.09, 7.2), xlim_xi_perp=(0.095, 10.5),
        xscale=xscale, xlim=xlim, axis_labels=axis_labels,
    )
    if axis_labels:
        ax.set_ylabel(r"Information Transfer Efficiency $\eta$")
    if show_legend:
        ax.legend(
            handles=handles,
            loc="upper center",
            framealpha=0.88,
            markerscale=0.85,
            handlelength=1.4,
        )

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

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ROOT / "data_processing_inequality_summary.csv",
]


def source_data():
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig):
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

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    x = df["rc_over_xi"].to_numpy(dtype=float)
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

    xerr_val = df["rc_over_xi_sem"].to_numpy(dtype=float) if "rc_over_xi_sem" in df.columns else None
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

    for _, r in df.iterrows():
        bname = str(r["bead_name"]) if "bead_name" in df.columns else None
        _, marker = get_bead_style(d_um=r["diameter_um"], bead_name=bname)
        ax.plot(
            r["rc_over_xi"], r["D_MT_total"],
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=bg_col, markeredgecolor=col_dmt, zorder=4,
        )
        ax.plot(
            r["rc_over_xi"], r["D_KL_obs"],
            marker=marker, linestyle="none", markersize=4.8,
            markerfacecolor=col_dkl, markeredgecolor=edge_col, zorder=5,
        )

    handles = [
        Patch(facecolor="#ffcccc", alpha=0.35, edgecolor="none", label=r"Forbidden ($D^\mathrm{c}_{\mathrm{KL}} > D^\mathrm{MT}_{\mathrm{KL}}$)"),
        Line2D([0], [0], color=col_dmt, linestyle="--", marker="o", markersize=4.5,
               markerfacecolor=bg_col, markeredgecolor=col_dmt, label=r"$D^\mathrm{MT}_{\mathrm{KL}}$ (Virtual MT footprint)"),
        Line2D([0], [0], color=col_dkl, linestyle="-", marker="o", markersize=4.5,
               markerfacecolor=col_dkl, markeredgecolor=edge_col, label=r"$D^\mathrm{c}_{\mathrm{KL}}$ (Observed cargo, 95% CI)"),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=r"$R_c / \xi = 1$"),
    ]

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.04, 3.3)
    ax.set_ylim(1e-3, 6.0)
    ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
    ax.set_ylabel("KL Divergence [nats]")
    #ax.legend(handles=handles, loc="lower left", framealpha=0.88, markerscale=0.85, handlelength=1.4)

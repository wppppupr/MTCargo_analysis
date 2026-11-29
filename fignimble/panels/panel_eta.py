from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from style import COLOR_CARGO, get_bead_style

try:
    from fignimble import is_dark
except ImportError:
    def is_dark():
        return False

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_CANDIDATES = [
    ROOT / "figure" / "per_point_v_dot_u" / "data_processing_inequality_summary.csv",
    ROOT / "figure" / "data_processing_inequality_summary.csv",
    ROOT / "data_processing_inequality_summary.csv",
    Path("/mnt/NAS-Ebanaru/sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
    Path("/Volumes/data/Sasaki/MTsingleBeads/figure/per_point_v_dot_u/data_processing_inequality_summary.csv"),
]


def source_data(yscale="linear"):
    csv_path = next((p for p in CSV_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return pd.DataFrame()
    return pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)


def draw(fig, yscale="linear"):
    """Draw model-free information transfer efficiency eta = D_KL / D_MT vs Rc / xi."""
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

    df = pd.read_csv(csv_path).sort_values("rc_over_xi").reset_index(drop=True)
    x = df["rc_over_xi"].to_numpy(dtype=float)
    y = df["info_efficiency_D_KL_over_D_MT"].to_numpy(dtype=float)

    col_eta = COLOR_CARGO
    edge_col = "white" if is_dark() else "black"
    ref_col = "#bbbbbb" if is_dark() else "#555555"

    ax.axvline(1.0, color=ref_col, linestyle="-.", alpha=0.7, zorder=1)

    xerr_val = df["rc_over_xi_sem"].to_numpy(dtype=float) if "rc_over_xi_sem" in df.columns else None
    yerr_eta = None
    if "eta_info_ci_low" in df.columns and "eta_info_ci_high" in df.columns:
        y_lo = np.clip(df["eta_info_ci_low"].to_numpy(dtype=float), 1e-4 if yscale == "log" else 0.0, None)
        y_hi = df["eta_info_ci_high"].to_numpy(dtype=float)
        yerr_eta = [np.maximum(0.0, y - y_lo), np.maximum(0.0, y_hi - y)]

    ax.plot(x, y, linestyle="-", color=col_eta, zorder=3)
    ax.errorbar(x, y, yerr=yerr_eta, xerr=xerr_val, fmt="none", ecolor=col_eta, capsize=2.5, zorder=3)

    for _, r in df.iterrows():
        bname = str(r["bead_name"]) if "bead_name" in df.columns else None
        _, marker = get_bead_style(d_um=r["diameter_um"], bead_name=bname)
        ax.plot(
            r["rc_over_xi"], r["info_efficiency_D_KL_over_D_MT"],
            marker=marker, linestyle="none", markersize=4.6,
            markerfacecolor=col_eta, markeredgecolor=edge_col, zorder=4,
        )

    if yscale == "log":
        ax.set_yscale("log")
        ax.set_ylim(2e-3, 0.35)
    else:
        ax.set_ylim(0.0, 0.20)

    handles = [
        Line2D([0], [0], color=col_eta, linestyle="-", marker="o", markersize=4.5,
               markerfacecolor=col_eta, markeredgecolor=edge_col, label=r"$\eta = D_{\mathrm{KL}} / D_{\mathrm{MT}}$ (95% CI)"),
        Line2D([0], [0], color=ref_col, linestyle="-.", alpha=0.7, label=r"$R_c / \xi = 1$"),
    ]

    ax.set_xscale("log")
    ax.set_xlim(0.045, 3.3)
    ax.set_xlabel(r"Dimensionless Cargo Radius $R_c / \xi$")
    ax.set_ylabel(r"Information Transfer Efficiency $\eta = D_{\mathrm{KL}} / D_{\mathrm{MT}}$")
    ax.legend(handles=handles, loc="upper center", framealpha=0.88, markerscale=0.85, handlelength=1.4)
